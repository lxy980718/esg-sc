# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Shared Thermal Prior (STP, Sec. III-B): the prior generator Psi rasterizes the decoded RSD on the latent patch grid.

The map is a deterministic function of the decoded RSD only, so the UAV and the GCS obtain exactly the same map once the
RSD packet is received, and no side information is needed to share the allocation built on it.
"""
import math

import numpy as np

G_NOM = 0.12        # nominal ground sampling distance g_nom (m/px) in (15)
PATCH = 16          # latent patch size of the codec (four 2x downsamplings)


def prior_map(dec, h, w):
    """Thermal prior a of (17) on the (h, w) latent grid, e.g. (32, 40) for a 640x512 frame.

    dec: decoded RSD (esgsc.rsd.rsd.encode_rsd). Patch centers are p_i = (s_i + 0.5, r_i + 0.5).
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy += 0.5
    xx += 0.5
    a = np.zeros((h, w), np.float32)
    # 1) hotspot terms (13)-(15): one Gaussian term per listed hotspot
    for hs in dec.get("hotspots", []):
        r = math.sqrt(max(hs["area"], 0.1) / math.pi) / (G_NOM * PATCH)
        sig = max(r, 0.75) + 1.0                                         # spread (15)
        amp = float(np.clip((hs["peak"] - 150.0) / 450.0, 0.3, 1.0))      # amplitude (14)
        d2 = (xx - hs["x"] * w) ** 2 + (yy - hs["y"] * h) ** 2
        a = np.maximum(a, amp * np.exp(-d2 / (2 * sig ** 2)))           # (13), combined by the max of (17)
    # 2) hottest-point term: spread 1.5 patches, active from the smoldering threshold of 80 C
    if "tmax_xy" in dec and dec.get("tmax", 0.0) >= 80.0:
        amp = float(np.clip((dec["tmax"] - 50.0) / 450.0, 0.2, 1.0))
        d2 = (xx - dec["tmax_xy"][0] * w) ** 2 + (yy - dec["tmax_xy"][1] * h) ** 2
        a = np.maximum(a, amp * np.exp(-d2 / (2 * 1.5 ** 2)))
    # 2) coarse-grid term (16): share above 200 C (saturating at 5%) and cell maximum temperature
    if "grid_tmax" in dec:
        g = len(dec["grid_tmax"])
        for i in range(g):
            for j in range(g):
                v = 0.5 * min(1.0, dec["grid_frac"][i][j] / 5.0) + 0.3 * float(np.clip((dec["grid_tmax"][i][j] - 50.0) / 250.0, 0.0, 1.0))
                r0, r1 = (i * h) // g, ((i + 1) * h) // g
                c0, c1 = (j * w) // g, ((j + 1) * w) // g
                a[r0:r1, c0:c1] = np.maximum(a[r0:r1, c0:c1], v)
    # 3) prior combination (17)
    return np.clip(a, 0.0, 1.0)


def synthetic_prior(h, w, rng):
    """Random prior for training crops without radiometric data (DIV2K, raw RGB): 0-4 blobs plus a coarse region."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    a = np.zeros((h, w), np.float32)
    for _ in range(rng.integers(0, 5)):
        sig = rng.uniform(0.8, 3.5)
        amp = rng.uniform(0.3, 1.0)
        a = np.maximum(a, amp * np.exp(-((xx - rng.uniform(0, w)) ** 2 + (yy - rng.uniform(0, h)) ** 2) / (2 * sig ** 2)))
    if rng.random() < 0.3:   # coarse region, as from the grid term
        r0, c0 = rng.integers(0, h), rng.integers(0, w)
        r1, c1 = r0 + rng.integers(2, h // 2 + 2), c0 + rng.integers(2, w // 2 + 2)
        a[r0:r1, c0:c1] = np.maximum(a[r0:r1, c0:c1], rng.uniform(0.2, 0.6))
    return np.clip(a, 0.0, 1.0)
