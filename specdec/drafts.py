"""Approximation (draft) models, including the prompt-copying draft of §3.6."""

from __future__ import annotations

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
