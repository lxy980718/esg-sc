# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Expected visual accuracy over the A2G link versus the UAV-GCS distance (Fig. 4) and the 55% ranges of Table I.

Settings of Sec. IV-A: suburban environment, h = 100 m, 2.4 GHz, P_t = 10 dBm, B = 200 kHz, noise figure 6 dB, N_r = 4
MRC, block fading per frame, 20,000 channel realizations per distance (one generator, seed 0, distances in increasing
order), k = 61,440 channel uses (CBR 1/16), 20 distances from 0.5 to 16.6 km evenly spaced in log distance. The last one
lies beyond the 16 km axis of Fig. 4 and is needed to draw the curves up to 16 km and to interpolate the ranges of ESG-SC
and its teacher.
RSD packet: the most spectrally efficient mode (NR MCS or a repetition of the most robust one) whose success
probability over the realizations is at least 1 - delta = 0.99; in a realization the RSD reaches the GCS if the SNR
reaches its threshold.
Schemes (visual questions with the gated RSD context; the teacher is used for its range in Table I only):
  Digital          one RGB MCS per distance, chosen to maximize the expected accuracy; accuracy from the measured WebP
                   profile (configs/webp_accuracy_profile.json) at eta * k bits, plus 311.3 RSD bits when the RSD arrives
  Capacity bound   per realization k log2(1 + gamma) source bits and the best WebP accuracy at or below this size
  analog schemes   per realization, the AWGN accuracy curve at CBR 1/16 (awgn_means.json of summarize_curves.py)
                   interpolated at the realization SNR: the gated visual accuracy if the RSD arrives, else the
                   RGB-only one; ESG-SC and its teacher need the RSD for the shared prior and the power factor, so
                   without it they answer without the image. Below min(lowest evaluated SNR, -21 dB) an analog image
                   is treated as lost (accuracy with the RSD only, or without the image).
The range is the distance at which the expected accuracy first falls below 55%, interpolated in log distance.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from esgsc.a2g import REP, SE, TH, snr_samples  # noqa: E402
from esgsc.stats import write_json  # noqa: E402

RD = 311.3                     # mean RSD bits per frame added to the joint RGB-RSD lookup
LOST_DB = -21.0
K = 61440.0
NR = [(float(s), float(t)) for s, t in zip(SE, TH)]
ANALOG = ["deepjscc", "swinjscc", "swinjscc_ft", "esg_sc_teacher", "esg_sc"]
ESG_SET = {"esg_sc", "esg_sc_teacher"}


class Acc:
    """Measured WebP accuracy versus bits per frame (log-rate interpolation, saturating above the last budget)."""

    def __init__(self, path, group="visual"):
        with open(path) as f:
            table = json.load(f)["table"]
        self.t = {}
        for x in table:
            if x["budget_kbit"] == "full":
                self.t.setdefault(("full", x["cond"]), x[group])
                continue
            self.t.setdefault(x["cond"], []).append((1000 * x["mean_kbit"], x[group]))
        for c in list(self.t):
            if isinstance(c, str):
                self.t[c] = sorted(self.t[c])

    def __call__(self, cond, bits):
        pts = self.t[cond]
        if bits < pts[0][0]:
            return None   # image not decodable at this size
        xs, ys = np.log([p[0] for p in pts]), [p[1] for p in pts]
        return float(np.interp(math.log(bits), xs, ys))

    def const(self, cond):
        return self.t[("full", cond)]


def implicit(tab, cbar, group, snr, ok_d, none, rsd_only, esg):
    """Expected accuracy of an analog scheme over the realizations snr (dB) with RSD state ok_d."""
    def prof(key):
        pts = sorted((float(k.split("|")[0]), v[key]) for k, v in tab.items() if float(k.split("|")[1]) == cbar and key in v)
        return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    sg, ag = prof(f"gated_{group}")
    si, ai = prof(f"img_{group}")
    vg = np.where(snr < min(sg[0], LOST_DB), 100 * rsd_only, np.interp(snr, sg, ag))
    vi = np.where(snr < min(si[0], LOST_DB), 100 * none, np.interp(snr, si, ai))
    v = np.where(ok_d, vg, 100 * none) if esg else np.where(ok_d, vg, vi)
    return float(v.mean())


def best_upto(acc, cond, cap, grid):
    """Best profile accuracy over the measured budgets not above cap (None if no budget fits)."""
    vals = [acc(cond, b) for b in grid if b <= cap]
    vals = [v for v in vals if v is not None]
    at_cap = acc(cond, cap) if cap > 0 else None
    if at_cap is not None:
        vals.append(at_cap)
    return max(vals) if vals else None


def crossing(d, a, thr):
    idx = np.where(np.asarray(a) < thr)[0]
    if len(idx) == 0:
        return None
    i = int(idx[0])
    if i == 0:
        return 0.0
    x = math.log(d[i - 1]) + (thr - a[i - 1]) * (math.log(d[i]) - math.log(d[i - 1])) / (a[i] - a[i - 1])
    return float(math.exp(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--means", default="results/paper_results/awgn_means.json")
    ap.add_argument("--profile", default=str(ROOT / "configs" / "webp_accuracy_profile.json"))
    ap.add_argument("--out", default="results/paper_results")
    ap.add_argument("--threshold", type=float, default=55.0)
    a = ap.parse_args()
    with open(a.means) as f:
        tabs = json.load(f)["schemes"]
    group = "visual"
    acc = Acc(a.profile, group)
    none, rsd_only = acc.const("none"), acc.const("rsd_only")
    grid_rgb = [p[0] for p in acc.t["rgb"]]
    grid_joint = [p[0] for p in acc.t["proposed"]]
    rng = np.random.default_rng(0)
    dist = [float(d) for d in np.geomspace(0.5, 20, 21)[:20]]        # grid 0.5 * 40^(i / 20) km, i = 0, ..., 19
    curves = {s: [] for s in ["digital", "capacity_bound"] + ANALOG}
    for d_km in dist:
        snr, _, _ = snr_samples(d_km * 1000, 100.0, "suburban", 10.0, 200000, 6.0, 2.4e9, 4, 20000, rng)
        opts = sorted(NR + REP, key=lambda x: -x[0])
        elig = [(se, th) for se, th in opts if np.mean(snr >= th) >= .99]
        se_d, th_d = elig[0] if elig else opts[-1]
        ok_d = snr >= th_d
        # Digital: one RGB MCS per distance
        fixed = float(np.mean(np.where(ok_d, rsd_only, none))) * 100
        for se, th in NR:
            bits = se * K
            vb, vi = acc("proposed", bits + RD), acc("rgb", bits)
            if vb is None:
                continue
            ok_r = snr >= th
            v = np.where(ok_r & ok_d, vb, np.where(ok_r, vi, np.where(ok_d, rsd_only, none))).mean() * 100
            fixed = max(fixed, float(v))
        curves["digital"].append(fixed)
        # Capacity bound: WebP at the instantaneous Shannon capacity
        v_cap = np.empty(len(snr))
        for n, s in enumerate(snr):
            cap = K * math.log2(1 + 10 ** (s / 10))
            if ok_d[n]:
                b = best_upto(acc, "proposed", cap + RD, grid_joint)
                v_cap[n] = max(b if b is not None else rsd_only, rsd_only)
            else:
                i = best_upto(acc, "rgb", cap, grid_rgb)
                v_cap[n] = max(i if i is not None else none, none)
        curves["capacity_bound"].append(100 * float(v_cap.mean()))
        for s in ANALOG:
            curves[s].append(implicit(tabs[s], 96.0, group, snr, ok_d, none, rsd_only, s in ESG_SET))
    order = ["digital", "capacity_bound", "deepjscc", "swinjscc", "swinjscc_ft", "esg_sc_teacher", "esg_sc"]
    write_json(os.path.join(a.out, "link_curves.json"), {
        "description": "Expected accuracy (%) of the 22 visual questions with the gated RSD context over the A2G link "
                       "versus the UAV-GCS distance, 20,000 channel realizations per distance (Fig. 4; the last distance "
                       "lies beyond the 16 km axis and is needed to draw the curves up to 16 km and to interpolate the "
                       "ranges of ESG-SC and its teacher). ranges_km: largest distance with 55% expected visual accuracy, "
                       "interpolated in log distance (Table I; the curve of esg_sc_teacher is used for its range only).",
        "distance_km": dist,
        "schemes": {s: curves[s] for s in order},
        "ranges_km": {s: crossing(dist, curves[s], a.threshold) for s in order},
        "channel_uses_per_frame": K, "rsd_bits_mean": RD, "realizations_per_distance": 20000})
    print("WROTE", os.path.join(a.out, "link_curves.json"))


if __name__ == "__main__":
    main()
