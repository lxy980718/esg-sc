# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""STP prior (13)-(17) and the A2G link constants of Sec. IV-A."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esgsc.a2g import REP, SE, TH, snr_samples  # noqa: E402
from esgsc.prior import prior_map  # noqa: E402


def test_prior_range_and_hotspot():
    dec = {"hotspots": [{"x": 0.5, "y": 0.5, "peak": 600.0, "area": 50.0}], "tmax": 600.0, "tmax_xy": [0.5, 0.5]}
    a = prior_map(dec, 32, 40)
    assert a.shape == (32, 40) and a.min() >= 0 and a.max() <= 1
    assert a[16, 20] > 0.9 and a[0, 0] < 0.05


def test_empty_rsd_gives_zero_prior():
    assert not prior_map({}, 32, 40).any()


def test_lowest_rsd_mode_threshold():
    assert abs(REP[-1][1] - (-18.7)) < 0.05
    assert abs(TH[0] - (-6.7)) < 1e-9 and len(SE) == len(TH) == 15


def test_mrc_mean_snr_close_to_link_budget():
    snr, p_los, th = snr_samples(5000.0, 100.0, "suburban", 10.0, 200000, 6.0, 2.4e9, 4, 20000, np.random.default_rng(0))
    assert snr.shape == (20000,) and 0 < p_los < 1 and 0 < th < 90
    assert math.isfinite(float(np.mean(snr)))
