"""§2.3 / Algorithm 1 on toy Markov models: exactness for several gammas."""

import itertools

import pytest
import torch
from scipy.stats import chisquare

from specdec.analysis import expected_tokens
from specdec.decode import autoregressive_generate, speculative_decode


class ToyWrapper:
    """A first-order Markov model exposed through the wrapper interface.

    ``transitions[i]`` is the distribution of the next token given current
    token ``i``.  Log-probabilities are returned so the shared ``standardize``
    recovers the same distribution.  The cache is unused (state is the token).
    """

    def __init__(self, transitions, temperature=1.0):
        self.transitions = transitions.float()
        self.temperature = temperature
        self.top_k = None
        self.vocab = transitions.shape[0]

    def encode(self, input_ids, attention_mask=None):
        return None

    def step(self, token_id, cache, enc=None):
        p = self.transitions[token_id]
        return torch.log(p.clamp_min(1e-12)), cache

    def step_sequence(self, token_ids, cache, enc=None):
        return [torch.log(self.transitions[t].clamp_min(1e-12)) for t in token_ids], cache


def _target_probs(P, start, length, vocab):
    """Exact probability of every length-`length` token sequence."""
    out = {}
    for seq in itertools.product(range(vocab), repeat=length):
        prev = start
        prob = 1.0
        for tok in seq:
            prob *= float(P[prev, tok])
            prev = tok
        out[seq] = prob
    return out


@pytest.mark.parametrize("gamma", [0, 1, 3, 5])
def test_algorithm1_sequence_distribution(gamma):
    vocab, length, n = 3, 4, 30_000
    # Both rows are bounded away from zero so every exact sequence has
    # expected count > 5 (needed for a valid chi-square test).
    P = torch.tensor([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]])
    Q = torch.tensor([[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])
    target, draft = ToyWrapper(P), ToyWrapper(Q)
    rng = torch.Generator().manual_seed(1000 + gamma)
    counts = {}
    for _ in range(n):
        seq, _ = speculative_decode(target, draft, None, None, [0], gamma, length, rng)
        key = tuple(seq[1:])
        counts[key] = counts.get(key, 0) + 1
    exact = _target_probs(P, 0, length, vocab)
    keys = list(exact)
    obs = torch.tensor([counts.get(k, 0) for k in keys], dtype=torch.float)
    exp = torch.tensor([n * exact[k] for k in keys], dtype=torch.float)
    assert bool((exp > 5).all()), "chi-square assumption violated"
    res = chisquare(obs.numpy(), exp.numpy())
    assert res.pvalue > 0.01, f"gamma={gamma}: chi2={res.statistic}, p={res.pvalue}"


@pytest.mark.parametrize("gamma", [1, 3, 5])
def test_greedy_matches_baseline(gamma):
    P = torch.tensor([[0.1, 0.7, 0.2], [0.6, 0.1, 0.3], [0.2, 0.3, 0.5]])
    Q = torch.tensor([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    target = ToyWrapper(P, temperature=0.0)
    draft = ToyWrapper(Q, temperature=0.0)
    rng = torch.Generator().manual_seed(42)
    base, _ = autoregressive_generate(target, None, [0], 12, rng)
    spec, stats = speculative_decode(target, draft, None, None, [0], gamma, 12, rng)
    assert spec == base, f"gamma={gamma}: first divergence at {next((i for i,(a,b) in enumerate(zip(spec,base)) if a!=b), None)}"


@pytest.mark.parametrize("gamma", [1, 3, 5])
def test_identical_models_give_gamma_plus_one(gamma):
    P = torch.tensor([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]])
    target = ToyWrapper(P)
    draft = ToyWrapper(P)
    rng = torch.Generator().manual_seed(2024)
    seq, stats = speculative_decode(target, draft, None, None, [0], gamma, 12, rng)
    assert stats.alpha == pytest.approx(1.0, abs=1e-5)
    assert len(seq) - 1 == 12
    assert stats.steps == pytest.approx(12 / (gamma + 1), abs=1e-9)
    assert expected_tokens(1.0, gamma) == gamma + 1
