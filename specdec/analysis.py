"""Analytic quantities from §3 of the paper.

Eq. (1), Theorem 3.8 (walltime), Theorem 3.11 (operations), Theorem 3.5 /
Corollary 3.6 (acceptance rate alpha), and Table 1.
"""

from __future__ import annotations

import math

import torch


def alpha_from_probs(p: torch.Tensor, q: torch.Tensor) -> float:
    """beta = sum_x min(p, q); alpha = E[beta] (Theorem 3.5 / Corollary 3.6)."""
    return float(torch.minimum(p, q).sum().detach().item())


def expected_tokens(alpha: float, gamma: int) -> float:
    """Eq. (1): E[# generated tokens] = (1 - alpha^(gamma+1)) / (1 - alpha)."""
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    if abs(alpha - 1.0) < 1e-12:
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def walltime_factor(alpha: float, gamma: int, c: float = 0.0) -> float:
    """Theorem 3.8: expected walltime improvement factor."""
    return expected_tokens(alpha, gamma) / (1.0 + gamma * c)


def operations_factor(alpha: float, gamma: int, c_hat: float = 0.0) -> float:
    """Theorem 3.11: expected factor of increase in total operations."""
    denom = 1.0 - alpha ** (gamma + 1)
    if denom <= 0:  # alpha == 1 limit
        return (gamma * c_hat + gamma + 1) / (gamma + 1)
    return (1.0 - alpha) * (gamma * c_hat + gamma + 1) / denom


def optimal_gamma(alpha: float, c: float, max_gamma: int = 64) -> int:
    """Integer gamma maximizing Theorem 3.8 (§3.5)."""
    return max(range(1, max_gamma + 1), key=lambda g: walltime_factor(alpha, g, c))


def table1_rows() -> list[tuple[float, int, float, float]]:
    """The six rows of Table 1 (c = c_hat = 0): (alpha, gamma, ops, speed)."""
    grid = [(0.6, 2), (0.7, 3), (0.8, 2), (0.8, 5), (0.9, 2), (0.9, 10)]
    return [
        (a, g, operations_factor(a, g, 0.0), walltime_factor(a, g, 0.0))
        for a, g in grid
    ]


def table1_expected() -> list[tuple[float, int, float, float]]:
    """The values printed in Table 1 of the paper (rounded to 2 decimals)."""
    return [
        (0.6, 2, 1.53, 1.96),
        (0.7, 3, 1.58, 2.53),
        (0.8, 2, 1.23, 2.44),
        (0.8, 5, 1.63, 3.69),
        (0.9, 2, 1.11, 2.71),
        (0.9, 10, 1.60, 6.86),
    ]


def oracle_walltime_factor(alpha: float, c: float = 0.0) -> float:
    """§3.5 upper bound with an oracle gamma: E[tokens] = 1/(1-alpha).

    The paper notes this can be ~60% higher than the best fixed-gamma factor
    for typical alpha and c when compute is unbounded.  ``c`` is accepted for
    symmetry with :func:`walltime_factor`; the oracle bound in the paper is
    stated for c=0.
    """
    if abs(alpha - 1.0) < 1e-12:
        return float("inf")
    return 1.0 / ((1.0 - alpha) * (1.0 + c))


def adaptive_gamma(alpha_hat: float, c: float, max_gamma: int = 16) -> int:
    """Choose gamma per step from a running estimate of beta.

    §3.5 suggests varying gamma during inference.  We use the current estimate
    of alpha as a plug-in to the integer maximizer of Theorem 3.8.
    """
    a = min(max(float(alpha_hat), 0.0), 1.0 - 1e-9)
    return optimal_gamma(a, c, max_gamma)
