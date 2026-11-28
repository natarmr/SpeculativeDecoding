"""Standardized sampling and speculative accept/reject.

Paper references: §2.2 (standardized sampling), §2.3 / Algorithm 1
(speculative sampling), Appendix A.1 (correctness proof).
"""

from __future__ import annotations

import torch


def standardize(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None) -> torch.Tensor:
    """Turn logits into a probability distribution (§2.2).

    temperature == 0 is argmax sampling: all non-maximal entries are zeroed
    and the result is normalized.  top_k (when given) zeroes everything
    outside the k largest logits before softmax.
    """
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    logits = logits.float()
    if temperature == 0:
        idx = torch.argmax(logits, dim=-1, keepdim=True)
        return torch.zeros_like(logits).scatter_(-1, idx, 1.0)
    scaled = logits / temperature
    if top_k is not None and top_k > 0 and top_k < scaled.shape[-1]:
        kth = torch.topk(scaled, top_k, dim=-1).values[..., -1:]
        scaled = scaled.masked_fill(scaled < kth, float("-inf"))
    return torch.softmax(scaled, dim=-1)


def sample(probs: torch.Tensor, rng: torch.Generator) -> int:
    """Sample one index from a 1-D probability vector.

    A CPU generator is used so results are reproducible regardless of the
    device the probs live on.  Inverse-CDF sampling avoids the device/generator
    coupling of torch.multinomial.
    """
    u = torch.rand((), generator=rng, dtype=torch.float64).item()
    cdf = probs.detach().to(torch.float64).cumsum(-1)
    return int(min(int((cdf < u).sum().item()), probs.numel() - 1))


def accept_guess(p: torch.Tensor, q: torch.Tensor, x: int, rng: torch.Generator) -> bool:
    """Accept a guess x ~ q with probability min(1, p(x)/q(x)) (§2.3)."""
    qx = float(q[x].detach().item())
    if qx <= 0.0:
        return True  # x could not have been drawn from q; treat as accepted
    px = float(p[x].detach().item())
    ratio = px / qx
    if ratio >= 1.0:
        return True
    return bool(torch.rand((), generator=rng).item() < ratio)


def residual_distribution(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """norm(max(0, p - q)) from §2.3.

    If p == q the residual has no mass (that branch is unreachable because
    every guess is accepted); return p itself so the function is total and
    never produces NaNs.
    """
    r = torch.clamp(p - q, min=0.0)
    s = r.sum()
    if not bool(torch.isfinite(s)) or float(s.item()) <= 1e-12:
        return p / p.sum().clamp_min(1e-12)
    return r / s


def speculative_sample(p: torch.Tensor, q: torch.Tensor, rng: torch.Generator) -> tuple[int, bool]:
    """One step of speculative sampling.  Returns (token, accepted)."""
    x = sample(q, rng)
    if accept_guess(p, q, x, rng):
        return x, True
    return sample(residual_distribution(p, q), rng), False


def speculative_sample_batch(p: torch.Tensor, q: torch.Tensor, n: int, rng: torch.Generator) -> torch.Tensor:
    """Vectorized version of :func:`speculative_sample` for distribution tests."""
    x = torch.multinomial(q, n, replacement=True, generator=rng)
    qx = q[x].clamp_min(1e-12)
    u = torch.rand(n, generator=rng)
    accepted = u < torch.clamp(p[x] / qx, max=1.0)
    y = torch.multinomial(residual_distribution(p, q), n, replacement=True, generator=rng)
    return torch.where(accepted, x, y)
