"""§3.6 / §4.2: unigram and bigram drafts."""

import pytest
import torch

from specdec.drafts import NgramDraft
from specdec.decode import speculative_decode


class ToyTarget:
    def __init__(self, vocab=12):
        self.vocab = vocab
        self.temperature = 1.0
        self.top_k = None
        p = torch.tensor([0.05] * vocab)
        p[3] = 0.55
        self.probs = p / p.sum()

    def encode(self, input_ids, attention_mask=None):
        return None

    def step(self, token_id, cache, enc=None):
        return torch.log(self.probs.clamp_min(1e-12)), cache

    def step_sequence(self, token_ids, cache, enc=None):
        return [torch.log(self.probs.clamp_min(1e-12)) for _ in token_ids], cache


@pytest.mark.parametrize("order", [1, 2])
def test_ngram_distribution_is_normalized(order):
    draft = NgramDraft(vocab_size=12, order=order)
    enc = draft.encode(list(range(3, 11)))
    logits, _ = draft.step(4, None, enc)
    p = torch.softmax(logits, -1)
    assert torch.isfinite(p).all()
    assert torch.allclose(p.sum(), torch.tensor(1.0), atol=1e-6)


@pytest.mark.parametrize("order", [1, 2])
def test_ngram_speculative_sampling_is_exact(order):
    vocab = 12
    target = ToyTarget(vocab)
    draft = NgramDraft(vocab_size=vocab, order=order)
    enc = draft.encode(list(range(3, 11)))
    rng = torch.Generator().manual_seed(99 + order)
    counts = torch.zeros(vocab)
    n = 3000
    for _ in range(n):
        seq, _ = speculative_decode(target, draft, enc, enc, [1], 3, 4, rng)
        counts[seq[1]] += 1
    assert torch.allclose(counts / n, target.probs, atol=0.04)
