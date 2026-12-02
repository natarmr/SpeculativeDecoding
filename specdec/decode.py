"""Autoregressive baseline and Algorithm 1 (speculative decoding).

Cache invariant used throughout: a model's KV cache always contains every
decoder token *except the last one* in ``dec_ids``.  Each step feeds that last
token (plus guesses, for the target) and the resulting cache is truncated to
``len(dec_ids_after_step) - 1``.  Truncating (rather than re-running) is what
makes rollbacks cheap.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch

from .analysis import alpha_from_probs
from .sampling import accept_guess, residual_distribution, sample, standardize


# ---------------------------------------------------------------------------
# KV cache helpers (support both HF DynamicCache and legacy tuple-of-tuples)
# ---------------------------------------------------------------------------
def cache_length(cache) -> int:
    if cache is None:
        return 0
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    if isinstance(cache, dict) and "history" in cache:
        # PromptCopyDraft state: one history entry per consumed token.
        return len(cache["history"])
    if isinstance(cache, (tuple, list)) and len(cache) > 0:
        return int(cache[0][0].shape[-2])
    raise TypeError(f"Unsupported cache type: {type(cache)}")


def truncate_cache(cache, length: int):
    """Crop a cache to `length` tokens; return the (possibly new) cache."""
    if cache is None:
        return None
    if hasattr(cache, "crop"):
        current = cache_length(cache)
        if length > current:
            raise ValueError(f"Cannot grow cache from {current} to {length}")
        if length < current:
            # transformers >= 4.5x: a negative argument removes that many
            # tokens from the end (a positive argument is the legacy form and
            # is rejected by current versions).
            cache.crop(length - current)
        return cache
    if isinstance(cache, dict) and "history" in cache:
        out = dict(cache)
        out["history"] = list(cache["history"])[:length]
        return out
    if isinstance(cache, (tuple, list)) and len(cache) > 0:
        return tuple(
            (k[..., :length, :], v[..., :length, :]) for k, v in cache
        )
    raise TypeError(f"Unsupported cache type: {type(cache)}")


def clone_cache(cache):
    return copy.deepcopy(cache)


# ---------------------------------------------------------------------------
# Model wrappers
# ---------------------------------------------------------------------------
class BaseWrapper:
    """Uniform interface for decoder-only and encoder-decoder HF models."""

    is_encoder_decoder = False

    def __init__(self, model, tokenizer=None, temperature: float = 1.0,
                 top_k: int | None = None, device=None):
        self.model = model
        self.tokenizer = tokenizer
        self.temperature = temperature
        self.top_k = top_k
        self.device = device or torch.device("cpu")
        self.model.eval()

    def encode(self, input_ids, attention_mask=None):
        raise NotImplementedError

    def step(self, token_id: int, cache, enc=None):
        """One token forward; returns (1-D logits, new cache)."""
        raise NotImplementedError

    def step_sequence(self, token_ids: list[int], cache, enc=None):
        """One forward over several tokens; returns (list of 1-D logits, new cache)."""
        raise NotImplementedError


class CausalWrapper(BaseWrapper):
    """Decoder-only (GPT-style) model."""

    def encode(self, input_ids, attention_mask=None):
        return None

    def _forward(self, token_ids, cache):
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         return_dict=True)
        return out.logits[0], out.past_key_values

    def step(self, token_id, cache, enc=None):
        logits, new_cache = self._forward([token_id], cache)
        return logits[-1], new_cache

    def step_sequence(self, token_ids, cache, enc=None):
        logits, new_cache = self._forward(token_ids, cache)
        return [logits[i] for i in range(len(token_ids))], new_cache


class Seq2SeqWrapper(BaseWrapper):
    """Encoder-decoder (T5-style) model.  The encoder is run exactly once."""

    is_encoder_decoder = True

    def encode(self, input_ids, attention_mask=None):
        ids = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        mask = None
        if attention_mask is not None:
            mask = torch.as_tensor(attention_mask, dtype=torch.long, device=self.device)
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
        out = self.model.encoder(input_ids=ids, attention_mask=mask, return_dict=True)
        return {"hidden": out.last_hidden_state, "mask": mask}

    def _forward(self, token_ids, cache, enc):
        if enc is None:
            raise ValueError("Seq2SeqWrapper needs encoder outputs")
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        kwargs = dict(
            input_ids=ids,
            past_key_values=cache,
            encoder_hidden_states=enc["hidden"],
            encoder_attention_mask=enc["mask"],
            use_cache=True,
            return_dict=True,
        )
        out = self.model.decoder(**kwargs)
        # transformers 5.x: the bare decoder no longer applies the LM head.
        logits = self.model.lm_head(out.last_hidden_state)
        return logits[0], out.past_key_values

    def step(self, token_id, cache, enc=None):
        logits, new_cache = self._forward([token_id], cache, enc)
        return logits[-1], new_cache

    def step_sequence(self, token_ids, cache, enc=None):
        logits, new_cache = self._forward(token_ids, cache, enc)
        return [logits[i] for i in range(len(token_ids))], new_cache


def build_wrapper(model, tokenizer=None, *, temperature=1.0, top_k=None, device=None):
    if getattr(model.config, "is_encoder_decoder", False):
        return Seq2SeqWrapper(model, tokenizer, temperature, top_k, device)
    return CausalWrapper(model, tokenizer, temperature, top_k, device)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
@dataclass
class DecodeStats:
    steps: int = 0
    accepted: int = 0
    alpha_sum: float = 0.0
    alpha_count: int = 0
    target_tokens: int = 0
    draft_tokens: int = 0

    @property
    def alpha(self) -> float:
        return self.alpha_sum / self.alpha_count if self.alpha_count else float("nan")

    @property
    def accepted_per_step(self) -> float:
        return self.accepted / self.steps if self.steps else 0.0


def _finish(new_tokens, dec_ids, prompt_len, eos_id, max_new_tokens):
    """Apply EOS and max-length truncation; return (tokens, done)."""
    done = False
    if eos_id is not None:
        for j, tok in enumerate(new_tokens):
            if tok == eos_id:
                new_tokens = new_tokens[: j + 1]
                done = True
                break
    remaining = max_new_tokens - (len(dec_ids) - prompt_len)
    if len(new_tokens) > remaining:
        new_tokens = new_tokens[:max(remaining, 0)]
        done = True
    return new_tokens, done


def autoregressive_generate(wrapper: BaseWrapper, enc, dec_ids: list[int],
                            max_new_tokens: int, rng: torch.Generator,
                            eos_id: int | None = None):
    """Plain autoregressive baseline using the same wrapper and sampling code."""
    dec_ids = list(dec_ids)
    prompt_len = len(dec_ids)
    cache = None
    stats = DecodeStats()
    while len(dec_ids) - prompt_len < max_new_tokens:
        logits, cache = wrapper.step(dec_ids[-1], cache, enc)
        p = standardize(logits, wrapper.temperature, wrapper.top_k)
        tok = sample(p, rng)
        tokens, done = _finish([tok], dec_ids, prompt_len, eos_id, max_new_tokens)
        dec_ids.extend(tokens)
        stats.steps += 1
        stats.target_tokens += 1
        if done or not tokens:
            break
    return dec_ids, stats


def speculative_decode(wrapper: BaseWrapper, draft: BaseWrapper, enc, enc_draft,
                       dec_ids: list[int], gamma: int, max_new_tokens: int,
                       rng: torch.Generator, eos_id: int | None = None):
    """Algorithm 1: one target pass verifies gamma draft guesses.

    ``enc`` / ``enc_draft`` are encoder outputs (None for decoder-only models).
    """
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    dec_ids = list(dec_ids)
    prompt_len = len(dec_ids)
    target_cache = None
    draft_cache = None
    stats = DecodeStats()

    while len(dec_ids) - prompt_len < max_new_tokens:
        L = len(dec_ids)

        # 1. Draw gamma guesses from the draft, autoregressively.
        guesses: list[int] = []
        qs: list[torch.Tensor] = []
        dcache = draft_cache
        for i in range(gamma):
            tok = dec_ids[-1] if i == 0 else guesses[-1]
            logits, dcache = draft.step(tok, dcache, enc_draft)
            q = standardize(logits, draft.temperature, draft.top_k)
            x = sample(q, rng)
            guesses.append(x)
            qs.append(q)

        # 2. ONE target forward over [last prefix token] + guesses -> gamma+1 dists.
        feed = [dec_ids[-1]] + guesses
        logits_seq, tcache = wrapper.step_sequence(feed, target_cache, enc)
        ps = [standardize(row, wrapper.temperature, wrapper.top_k) for row in logits_seq]

        # 3. Determine n, the number of leading accepted guesses.
        n = 0
        for i in range(gamma):
            stats.alpha_sum += alpha_from_probs(ps[i], qs[i])
            stats.alpha_count += 1
            if accept_guess(ps[i], qs[i], guesses[i], rng):
                n += 1
            else:
                break

        # 4. Correction token from the residual (or from p when all accepted).
        if n < gamma:
            correction = sample(residual_distribution(ps[n], qs[n]), rng)
        else:
            correction = sample(ps[gamma], rng)

        # 5. Roll back both caches to the accepted prefix.
        tcache = truncate_cache(tcache, L + n)
        if n < gamma:
            dcache = truncate_cache(dcache, L + n)
        elif gamma > 0:
            # All guesses accepted: the draft cache has only seen x_1..x_{gamma-1}.
            # It must also consume x_gamma before the next step.
            _, dcache = draft.step(guesses[-1], dcache, enc_draft)

        new_tokens = guesses[:n] + [correction]
        new_tokens, done = _finish(new_tokens, dec_ids, prompt_len, eos_id,
                                   max_new_tokens)
        if not new_tokens:
            break
        dec_ids.extend(new_tokens)
        target_cache, draft_cache = tcache, dcache
        stats.steps += 1
        stats.accepted += n
        stats.target_tokens += 1
        stats.draft_tokens += gamma
        if done:
            break

    return dec_ids, stats
