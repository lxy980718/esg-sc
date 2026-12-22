# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Hotspot detection on the radiometric temperature field with the parameters of WildFireVQA (61 deg field of view
across the image width, 200 C, equivalent radius >= 0.75 m), and the normalization of multiple-choice answers."""
import math

import numpy as np
from scipy import ndimage

DFOV_DEG = 61.0
T_FIRE = 200.0


def gsd_m(agl_m, width=640, dfov_deg=DFOV_DEG):
    # the benchmark applies the 61 deg (diagonal) FoV across the image width
    return 2.0 * agl_m * math.tan(math.radians(dfov_deg) / 2.0) / width


def hotspots(t, agl_m, thr=T_FIRE, r_min_m=0.75, min_pixels=5, connectivity=8):
    g = gsd_m(agl_m, width=t.shape[1])
    st = np.ones((3, 3), bool) if connectivity == 8 else None
    lab, n = ndimage.label(t >= thr, structure=st)
    out = []
    if n == 0:
        return out, g
    idx = np.arange(1, n + 1)
    cnt = ndimage.sum_labels(np.ones_like(t), lab, idx)
    tmax = ndimage.maximum(t, lab, idx)
    tmean = ndimage.mean(t, lab, idx)
    com = ndimage.center_of_mass(np.ones_like(t), lab, idx)   # (row, col)
    for i in range(n):
        area = cnt[i] * g * g
        r_eq = math.sqrt(area / math.pi)
        if cnt[i] >= min_pixels and r_eq >= r_min_m:
            out.append({"pixel_count": int(cnt[i]), "area_m2": area, "equiv_radius_m": r_eq,
                        "temp_max_c": float(tmax[i]), "temp_mean_c": float(tmean[i]),
                        "centroid_xy": (float(com[i][1]), float(com[i][0]))})
    return out, g


def norm_ans(s):
    return " ".join(str(s).strip().lower().split())
