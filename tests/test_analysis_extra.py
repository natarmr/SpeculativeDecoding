"""§3.5: oracle gamma upper bound and adaptive gamma."""

import pytest

from specdec.analysis import (
    adaptive_gamma,
    optimal_gamma,
    oracle_walltime_factor,
    walltime_factor,
)


def test_oracle_upper_bound_exceeds_fixed():
    a, c = 0.75, 0.0
    oracle = oracle_walltime_factor(a, c)
    best_fixed = max(walltime_factor(a, g, c) for g in range(1, 65))
    assert oracle > best_fixed
    # Paper: up to ~60% higher for typical alpha/c.
    assert oracle / best_fixed < 1.8


def test_adaptive_gamma_matches_optimal():
    for a in (0.5, 0.7, 0.9):
        assert adaptive_gamma(a, 0.02, 16) == optimal_gamma(a, 0.02, 16)


def test_oracle_diverges_at_alpha_one():
    assert oracle_walltime_factor(1.0) == float("inf")
