"""§2.2 / §2.3: standardized sampling and exactness of speculative sampling."""

import math

import pytest
import torch
from scipy.stats import chisquare

from specdec.sampling import (
    accept_guess,
    residual_distribution,
    sample,
    speculative_sample_batch,
    standardize,
)


def _chi2(samples, p, seed_label):
    n = samples.numel()
    counts = torch.bincount(samples, minlength=p.numel()).float()
    expected = n * p
    mask = expected > 5
    obs = counts[mask].numpy()
    exp = expected[mask].numpy().astype(float)
    stat = chisquare(obs, exp)
    assert stat.pvalue > 0.01, f"{seed_label}: chi2={stat.statistic}, p={stat.pvalue}"


def test_standardize_temperature_zero_is_argmax():
    logits = torch.tensor([[1.0, 5.0, 5.0 - 1e-8, 2.0]])
    out = standardize(logits, temperature=0)
    assert torch.equal(out, torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
    assert torch.allclose(out.sum(-1), torch.ones(1))


def test_standardize_top_k():
    logits = torch.tensor([[1.0, 5.0, 4.0, 2.0]])
    out = standardize(logits, temperature=1.0, top_k=2)
    assert out[0, 0].item() == 0.0 and out[0, 3].item() == 0.0
    assert torch.allclose(out.sum(-1), torch.ones(1))


def test_speculative_sampling_matches_p():
    p = torch.tensor([0.10, 0.20, 0.30, 0.40])
    q = torch.tensor([0.40, 0.30, 0.20, 0.10])
    rng = torch.Generator().manual_seed(20241129)
    samples = speculative_sample_batch(p, q, 120_000, rng)
    _chi2(samples, p, "random p,q")


def test_p_equals_q_all_accepted():
    p = torch.tensor([0.2, 0.3, 0.5])
    rng = torch.Generator().manual_seed(7)
    x, accepted = [], []
    for _ in range(5000):
        u = torch.rand((), generator=rng)
        tok = int((p.cumsum(0) < u).sum().item())
        x.append(tok)
        accepted.append(accept_guess(p, p, tok, rng))
    assert all(accepted)
    _chi2(torch.tensor(x), p, "p == q")


def test_disjoint_support():
    p = torch.tensor([0.0, 0.5, 0.5, 0.0])
    q = torch.tensor([0.5, 0.5, 0.0, 0.0])
    rng = torch.Generator().manual_seed(99)
    samples = speculative_sample_batch(p, q, 60_000, rng)
    assert int((samples == 0).sum()) == 0
    assert int((samples == 3).sum()) == 0
    _chi2(samples, p, "disjoint support")


def test_zero_probability_entries_never_sampled():
    p = torch.tensor([0.0, 0.1, 0.9])
    q = torch.tensor([0.3, 0.3, 0.4])
    rng = torch.Generator().manual_seed(1234)
    samples = speculative_sample_batch(p, q, 50_000, rng)
    assert int((samples == 0).sum()) == 0
    _chi2(samples, p, "zero entry")


def test_residual_distribution_normalizes():
    p = torch.tensor([0.1, 0.6, 0.3])
    q = torch.tensor([0.4, 0.2, 0.4])
    r = residual_distribution(p, q)
    assert torch.allclose(r.sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(r, torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)
