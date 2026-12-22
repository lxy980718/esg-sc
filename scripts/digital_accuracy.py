# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Per-frame accuracy of Digital on the AWGN channel (Fig. 3(a), (b), Table I).

Digital codes the RGB frame with WebP at the highest-rate 5G NR MCS that the SNR supports (Sec. IV-A): at SNR gamma and
average rate cbar it has eta_m * k source bits, k = cbar * N / 2. Its accuracy is read from the per-frame MLLM answers
to WebP images measured at 2, 4, ..., 256 kbit per frame and at full quality (the companion RSD pipeline,
scripts of that paper), interpolated linearly in log rate between the two neighbouring budgets. The gated accuracy adds
the RSD bits of the frame to the image bits and uses the answers with the RSD context for the gated questions. Below
2 kbit no image can be coded and the answers come from the MLLM without the image (none) or with the RSD only.

Record format (--webp_records DIR: every *.jsonl file, read in sorted order, a later row replacing an earlier one):
  {"frame": "Fire/00081", "budget": "2.0" | ... | "256.0" | "full", "cond": <label>, "rows": [{"q": "PD1", "c": 0 or 1}, ...]}
  labels: rgb             WebP image only
          rgb_rsd         WebP image and the rendered RSD context
          rgb_template    WebP image only, with the prompt template of the RSD context (answers of the ungated questions)
          none            no image (budget "full" only)
          rsd_only        RSD context only (budget "full" only)
"""
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

from esgsc.a2g import SE, TH
from esgsc.stats import is_visual

BUDGETS = [2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0]       # kbit per frame
CONDS = ("rgb", "rgb_rsd", "rgb_template", "none", "rsd_only")


def load_records(directory):
    """{(frame, budget): {cond: {q: c}}}."""
    rows = defaultdict(dict)
    files = sorted(glob.glob(os.path.join(directory, "*.jsonl")))
    if not files:
        raise FileNotFoundError(f"no WebP records in {directory}")
    for path in files:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r["cond"] in CONDS:
                    rows[(r["frame"], str(r["budget"]))][r["cond"]] = {x["q"]: x["c"] for x in r["rows"]}
    return rows


def digital_frame(rows, fr, bits, gate, group):
    """(RGB-only accuracy, gated accuracy) of frame fr with `bits` source bits, over the questions selected by group."""
    def acc(d, qs):
        return np.mean([d[q] for q in qs]) if d else None

    def at(b):
        cs = rows.get((fr, b), {})
        img = cs.get("rgb")
        wo = cs.get("rgb_template") or (cs.get("rgb") if b == "full" else None)
        both = cs.get("rgb_rsd")
        gated = {q: (both[q] if q in gate else wo[q]) for q in both} if (both and wo) else None
        qs = [q for q in (img or {}) if group(q)]
        return acc(img, qs), acc(gated, qs)
    kb = bits / 1000
    base = rows.get((fr, "full"), {})
    qs = [q for q in base.get("rgb", {}) if group(q)]
    if kb < BUDGETS[0]:                      # no image: answer priors / RSD only
        n, r = base.get("none"), base.get("rsd_only")
        return acc(n, qs), acc(r, qs)
    if kb >= BUDGETS[-1]:
        return at(str(BUDGETS[-1]))
    i = max(j for j, b in enumerate(BUDGETS) if b <= kb)
    lo, hi = at(str(BUDGETS[i])), at(str(BUDGETS[i + 1]))
    w = (math.log(kb) - math.log(BUDGETS[i])) / (math.log(BUDGETS[i + 1]) - math.log(BUDGETS[i]))
    return tuple(None if (a is None or b is None) else (1 - w) * a + w * b for a, b in zip(lo, hi))


def digital_frames(records, gates, fold_of, rd, points):
    """(snr, cbar) -> {frame: record} with img_visual and gated_all in percent (psnr is not defined here)."""
    out = {}
    for s, cb in points:
        k = cb * 1280 / 2                     # complex channel uses of a 640x512 frame (N = 1280 patches)
        ok = [se for se, th in zip(SE, TH) if s >= th]
        bits = k * max(ok) if ok else 0.0
        fr_out = {}
        for fr in fold_of:
            g = gates[fold_of[fr]]
            img, _ = digital_frame(records, fr, bits, g, is_visual)
            _, joint = digital_frame(records, fr, bits + rd[fr] if bits else 0.0, g, lambda q: True)
            fr_out[fr] = {"fold": fold_of[fr], "img_visual": None if img is None else 100 * img,
                          "gated_all": None if joint is None else 100 * joint, "psnr": None, "psnr_fire": None}
        out[(s, float(cb))] = fr_out
    return out
