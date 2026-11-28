"""§3: alpha, Eq. (1), Theorems 3.8 / 3.11, Table 1, optimal gamma."""

import pytest
import torch

from specdec.analysis import (
    alpha_from_probs,
    expected_tokens,
    operations_factor,
    optimal_gamma,
    table1_expected,
    table1_rows,
    walltime_factor,
)


def test_alpha_equals_sum_min():
    p = torch.tensor([0.1, 0.2, 0.7])
    q = torch.tensor([0.3, 0.2, 0.5])
    assert alpha_from_probs(p, q) == pytest.approx(0.1 + 0.2 + 0.5, abs=1e-6)
    assert alpha_from_probs(p, p) == pytest.approx(1.0, abs=1e-6)
    disjoint_p = torch.tensor([0.5, 0.5, 0.0])
    disjoint_q = torch.tensor([0.0, 0.0, 1.0])
    assert alpha_from_probs(disjoint_p, disjoint_q) == pytest.approx(0.0, abs=1e-6)


def test_expected_tokens_eq1():
    assert expected_tokens(0.75, 7) == pytest.approx((1 - 0.75 ** 8) / (1 - 0.75))
    assert expected_tokens(1.0, 5) == pytest.approx(6.0)
    assert expected_tokens(0.0, 3) == pytest.approx(1.0)


def test_table1_all_rows():
    for (a, g, ops, speed), (a_e, g_e, ops_e, speed_e) in zip(table1_rows(), table1_expected()):
        assert (a, g) == (a_e, g_e)
        assert round(ops, 2) == pytest.approx(ops_e, abs=0.005)
        assert round(speed, 2) == pytest.approx(speed_e, abs=0.005)


def test_walltime_factor_theorem_38():
    a, g, c = 0.62, 7, 0.02
    assert walltime_factor(a, g, c) == pytest.approx(
        expected_tokens(a, g) / (1 + g * c)
    )
    assert walltime_factor(0.75, 7, 0.02) == pytest.approx(3.2, abs=0.05)


def test_operations_factor_theorem_311():
    a, g, chat = 0.75, 7, 0.01
    assert operations_factor(a, g, chat) == pytest.approx(
        (1 - a) * (g * chat + g + 1) / (1 - a ** (g + 1))
    )
    assert operations_factor(1.0, 3, 0.5) == pytest.approx(5.5 / 4.0)  # limit


def test_optimal_gamma_increases_with_alpha():
    assert optimal_gamma(0.6, 0.02) <= optimal_gamma(0.9, 0.02)
    for a in (0.5, 0.75, 0.9):
        g = optimal_gamma(a, 0.02)
        assert walltime_factor(a, g, 0.02) >= walltime_factor(a, max(g - 1, 1), 0.02)
