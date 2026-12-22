# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""PGA (20): budget (2), bounds (3), and the three properties of Proposition 1."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esgsc.alloc import allocate, budget_real, three_level, uniform  # noqa: E402


def prior(seed=0, h=32, w=40):
    return np.random.default_rng(seed).uniform(0, 1, size=(h, w)) ** 3


@pytest.mark.parametrize("cbar", [16, 32, 96, 192])
@pytest.mark.parametrize("snr", [-12, -6, 0, 12])
def test_budget_and_bounds(cbar, snr):
    c = allocate(prior(), snr, cbar, kappa=16)
    assert np.issubdtype(c.dtype, np.integer)
    assert int(c.sum()) == cbar * c.size
    assert c.min() >= 8 and c.max() <= 320


def test_order_follows_prior():
    a = prior(1)
    c = allocate(a, -6, 96, kappa=16)
    order = np.argsort(a.ravel())
    assert np.all(np.diff(c.ravel()[order]) >= -1)      # monotone up to the integer rounding


def test_lower_snr_concentrates_more():
    a = prior(2)
    top = np.argsort(-a.ravel())[:100]
    low, high = allocate(a, -12, 96, 16).ravel(), allocate(a, 12, 96, 16).ravel()
    assert low[top].sum() >= high[top].sum()


def test_kappa_zero_is_uniform():
    a = prior(3)
    assert np.array_equal(allocate(a, -6, 96, kappa=0), uniform(*a.shape, 96))


def test_three_level_budget():
    c = three_level(prior(4), 96, tau=0.5)
    assert int(c.sum()) == 96 * c.size and c.min() >= 8 and c.max() <= 320


def test_infeasible_budget_rejected():
    with pytest.raises(ValueError):
        budget_real((32, 40), 400)
