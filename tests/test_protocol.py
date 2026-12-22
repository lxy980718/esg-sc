# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Evaluation protocol of Sec. IV-A: noise seeds, conditioning SNR, prior shifts, thermal ROI."""
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esgsc.protocol import condition_snr, fading_seed, noise_seed, shift_prior, thermal_roi  # noqa: E402


def test_noise_seed_rule():
    assert noise_seed("Fire/00319", -12, 96) == zlib.crc32(b"Fire/00319|-12|96.0")
    assert noise_seed("Fire/00319", -12, 96, 1) == zlib.crc32(b"Fire/00319|-12|96.0|noise=1")
    assert fading_seed("Fire/00319", -12, 96, "rician") != noise_seed("Fire/00319", -12, 96)


def test_condition_snr():
    assert condition_snr("official", -12) == 1.0
    assert condition_snr("official", 20) == 13.0
    assert condition_snr("swinjscc_ft", -12, -3) == -15.0
    assert condition_snr("student", -6, 3) == -3.0
    assert condition_snr("deepjscc", -6) is None


def test_shift_prior_zero_fill():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    s = shift_prior(a, 1, 0)
    assert np.all(s[:, 0] == 0) and np.array_equal(s[:, 1:], a[:, :-1])
    s = shift_prior(a, 0, -1)
    assert np.all(s[-1] == 0) and np.array_equal(s[:-1], a[1:])


def test_thermal_roi_threshold():
    t = np.array([[199.9, 200.0], [np.nan, 450.0]])
    roi, finite = thermal_roi(t)
    assert roi.tolist() == [[False, True], [False, True]]
    assert finite.sum() == 3
