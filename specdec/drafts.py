"""Approximation (draft) models, including the prompt-copying draft of §3.6."""

from __future__ import annotations

from collections import Counter, defaultdict

import torch


class NeuralDraft:
    """Thin alias for a smaller HF model wrapped with :class:`BaseWrapper`.

    Any wrapper exposing ``encode`` / ``step`` can be passed directly to
    ``speculative_decode``; this class only exists for discoverability.
    """

    def __init__(self, wrapper):
        self.wrapper = wrapper

    def encode(self, input_ids, attention_mask=None):
        return self.wrapper.encode(input_ids, attention_mask)

    def step(self, token_id, cache, enc=None):
        return self.wrapper.step(token_id, cache, enc)

    @property
    def temperature(self):
        return self.wrapper.temperature

    @property
    def top_k(self):
        return self.wrapper.top_k


class PromptCopyDraft:
    """Negligible-cost draft that copies tokens from the prompt (§3.6).

    At each position it finds the longest suffix of the generated history that
    occurs in the source prompt and puts all probability mass on the token that
    follows that occurrence.  If no match is found it falls back to a uniform
    distribution (or a caller-supplied unigram).  Because any q is valid, this
    parameter-free draft still gives exact target sampling.

    ``step`` returns log-probabilities so the shared ``standardize`` function
    in decode.py can be reused unchanged.
    """

    def __init__(self, vocab_size: int, fallback: torch.Tensor | None = None,
                 pad_id: int = 0):
        self.vocab_size = int(vocab_size)
        self.pad_id = pad_id
        self.temperature = 1.0
        self.top_k = None
        if fallback is None:
            self.fallback = torch.full((self.vocab_size,), 1.0 / self.vocab_size)
        else:
            self.fallback = fallback / fallback.sum().clamp_min(1e-12)

    def encode(self, input_ids, attention_mask=None):
        ids = torch.as_tensor(input_ids)
        if ids.dim() > 1:
            ids = ids[0]
        return [int(x) for x in ids.tolist()]

    def step(self, token_id: int, state, enc=None):
        state = dict(state) if state is not None else {"history": []}
        if token_id != self.pad_id:
            state["history"].append(int(token_id))
        source = enc or []
        history = state["history"]
        copied = None
        for k in range(len(history), 0, -1):
            pat = history[-k:]
            for j in range(len(source) - k + 1):
                if source[j:j + k] == pat and j + k < len(source):
                    copied = int(source[j + k])
                    break
            if copied is not None:
                break
        probs = torch.zeros(self.vocab_size)
        if copied is not None:
            probs[copied] = 1.0
        else:
            probs = self.fallback.clone()
        # Return logits whose softmax is exactly `probs`.
        return torch.log(probs.clamp_min(1e-12)), state


class NgramDraft:
    """Negligible-cost unigram/bigram draft (§3.6, §4.2).

    Counts are built once from the prompt tokens; the bigram distribution is
    conditioned on the most recent token and smoothed toward the unigram.
    Any resulting q is valid for speculative sampling.

    ``step`` returns log-probabilities for compatibility with ``standardize``.
    """

    def __init__(self, vocab_size: int, order: int = 2, epsilon: float = 1e-6):
        if order not in (1, 2):
            raise ValueError("only unigram (1) and bigram (2) are implemented")
        self.vocab_size = int(vocab_size)
        self.order = order
        self.epsilon = epsilon
        self.temperature = 1.0
        self.top_k = None

    def observe(self, token_id: int, enc) -> None:
        """Online adaptation: add a generated token to the counts."""
        token_id = int(token_id)
        enc["unigram_counts"][token_id] += 1
        hist = enc["history"]
        if hist:
            enc["bigram_counts"][hist[-1]][token_id] += 1
        hist.append(token_id)

    def encode(self, input_ids, attention_mask=None):
        ids = torch.as_tensor(input_ids)
        if ids.dim() > 1:
            ids = ids[0]
        tokens = [int(x) for x in ids.tolist()]
        # Sparse counts: a dense VxV matrix would use ~4 GB for T5's vocab.
        uni_counts = Counter(tokens)
        bi = defaultdict(Counter)
        for prev, nxt in zip(tokens, tokens[1:]):
            bi[prev][nxt] += 1
        return {"unigram_counts": uni_counts, "bigram_counts": bi, "history": list(tokens)}

    def step(self, token_id, state, enc=None):
        if enc is None:
            raise ValueError("NgramDraft needs encode() output")
        state = dict(state) if state is not None else {}
        state["history"] = list(state.get("history", [])) + [int(token_id)]
        probs = torch.full((self.vocab_size,), self.epsilon)
        if self.order == 1:
            for tok, count in enc["unigram_counts"].items():
                probs[tok] += count
        else:
            counts = enc["bigram_counts"].get(int(token_id))
            if counts:
                for tok, count in counts.items():
                    probs[tok] += count
        probs = probs / probs.sum()
        return torch.log(probs.clamp_min(1e-12)), state
