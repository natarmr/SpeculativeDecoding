"""§3.6 prompt-copying draft: exactness and basic behavior."""

import torch

from specdec.drafts import PromptCopyDraft
from specdec.decode import speculative_decode


class ToyTarget:
    """Toy target with a peaked distribution, for exactness checks."""

    def __init__(self, vocab=12):
        self.vocab = vocab
        self.temperature = 1.0
        self.top_k = None
        base = torch.tensor([0.05] * vocab)
        base[3] = 0.55
        self.probs = base / base.sum()

    def encode(self, input_ids, attention_mask=None):
        return None

    def step(self, token_id, cache, enc=None):
        return torch.log(self.probs.clamp_min(1e-12)), cache

    def step_sequence(self, token_ids, cache, enc=None):
        return [torch.log(self.probs.clamp_min(1e-12)) for _ in token_ids], cache


def test_prompt_copy_draft_repeats_source():
    draft = PromptCopyDraft(vocab_size=12)
    src = [1, 2, 3, 4, 5]
    state = None
    # After consuming 1,2,3 the longest matching suffix predicts token 4.
    for t in (1, 2, 3):
        logits, state = draft.step(t, state, src)
    assert torch.argmax(torch.softmax(logits, -1)).item() == 4


def test_prompt_copy_draft_fallback_is_uniform():
    draft = PromptCopyDraft(vocab_size=12)
    logits, _ = draft.step(7, None, [1, 2, 3])
    p = torch.softmax(logits, -1)
    assert torch.allclose(p, torch.full((12,), 1 / 12), atol=1e-6)


def test_prompt_copy_draft_is_exact():
    """Even a pathological q gives exactly p (Appendix A.1)."""
    vocab = 12
    target = ToyTarget(vocab)
    draft = PromptCopyDraft(vocab_size=vocab, fallback=torch.ones(vocab) / vocab)
    src = list(range(3, 11))
    rng = torch.Generator().manual_seed(1234)
    counts = torch.zeros(vocab)
    n = 3000
    for _ in range(n):
        seq, stats = speculative_decode(target, draft, None, src, [1], 3, 4, rng)
        counts[seq[1]] += 1
    empirical = counts / n
    assert torch.allclose(empirical, target.probs, atol=0.04), (
        f"prompt-copy speculative sampling diverged: {empirical} vs {target.probs}"
    )
