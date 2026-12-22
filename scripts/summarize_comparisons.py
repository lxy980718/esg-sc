# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Paired comparisons with SwinJSCC-FT and the prior-region PSNR (Fig. 3(b), (c), Table III seeds and folds).

Writes to --out:
  prior_psnr.json          Fig. 3(c): prior-region PSNR per scheme and ESG-SC minus SwinJSCC-FT
  robustness_table.json    Table III, training seeds and held-out folds (summarize_robustness.py adds the fading rows)
  awgn_curves.json         adds the cross-CBR comparison of Sec. IV-B-1 (run summarize_curves.py first)
All intervals come from one generator (seed 20261013) shared by the paired comparisons in the order below. The comparisons
that the paper does not report (per category at -12 dB, the other SNRs, all 34 questions, cbar 64) are computed only to
advance this generator, so that the reported intervals equal the released ones, and they are not written.
Tags: esg_sc_seedA, esg_sc_seedB, esg_sc_teacher_seedA, swinjscc_ft, deepjscc, swinjscc (Qwen2.5-VL-7B, AWGN,
rows with both prompts; frame order as written by scripts/evaluate.py with four shards).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from esgsc import stats as ST  # noqa: E402

CATS = ["PD", "CL", "DS", "LD", "FP"]


def load(results_dir, tag):
    out = {}
    for r in ST.read_rows(results_dir, tag):
        if len(r.get("rows", [])) != 34 or not ST.unperturbed(r):
            continue
        out[(r["frame"], int(r["snr"]), int(float(r["cbar"])), r["cond"])] = r
    return out


def acc(r, sel):
    rows = [x for x in r["rows"] if sel(x["q"])]
    return 100.0 * np.mean([x["c"] for x in rows])


def prior_psnr(r):
    if r.get("prior_roi_pixels", 1) == 0:
        return None
    return r.get("psnr_prior", r.get("psnr_fire"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--out", default="results/paper_results")
    a = ap.parse_args()
    boot = ST.SharedBoot()

    def paired(A, B, a_key, b_key, metric):
        d, fo = [], []
        for k, x in A.items():
            if k[1:] != a_key:
                continue
            y = B.get((k[0],) + b_key)
            if y is None:
                continue
            v = metric(x, y)
            if v is None:
                continue
            d.append(v)
            fo.append(x["fold"])
        return boot(d, fo)

    S = load(a.results_dir, "esg_sc_seedA")
    SB = load(a.results_dir, "esg_sc_seedB")
    T = load(a.results_dir, "esg_sc_teacher_seedA")
    F = load(a.results_dir, "swinjscc_ft")
    D = load(a.results_dir, "deepjscc")
    O = load(a.results_dir, "swinjscc")
    vis = ST.is_visual

    # per-category visual accuracy over SwinJSCC-FT at -12 dB (advances the shared generator, not written)
    for pre in CATS + [None]:
        sel = vis if pre is None else (lambda q, pre=pre: vis(q) and q.startswith(pre))
        paired(S, F, (-12, 96, "jscc"), (-12, 96, "jscc"), lambda x, y, sel=sel: acc(x, sel) - acc(y, sel))

    # Fig. 3(c): prior-region PSNR over the frames with a prior-defined region in the ESG-SC rows
    by_scheme = {}
    for name, R in (("esg_sc", S), ("esg_sc_teacher", T), ("swinjscc_ft", F), ("deepjscc", D), ("swinjscc", O)):
        pts = {}
        for snr in (-15, -12, -9, -6, -3, 0, 3):
            v = []
            for k, x in S.items():
                if k[1:] != (snr, 96, "jscc") or x.get("prior_roi_pixels", 0) == 0:
                    continue
                y = R.get(k)
                if y is not None and prior_psnr(y) is not None:
                    v.append(prior_psnr(y))
            if len(v) >= 500:
                pts[str(snr)] = [float(np.mean(v)), len(v)]
        by_scheme[name] = pts
    vs_ft = {str(snr): paired(S, F, (snr, 96, "jscc"), (snr, 96, "jscc"),
                              lambda x, y: (prior_psnr(x) - prior_psnr(y))
                              if x.get("prior_roi_pixels", 0) > 0 and prior_psnr(y) is not None else None)
             for snr in (-15, -12, -9, -6, -3, 0, 3)}
    ST.write_json(os.path.join(a.out, "prior_psnr.json"), {
        "description": "PSNR (dB) of the prior-defined regions (a_i >= 0.5) at CBR 1/16 (Fig. 3(c)). by_scheme: SNR -> "
                       "[mean over the frames with a nonempty prior-defined region, frames]; esg_sc_minus_swinjscc_ft: "
                       "SNR -> [paired mean difference, 95% interval low, high, frames] at the SNR quoted in Sec. IV-B-1.",
        "by_scheme": {k: by_scheme[k] for k in ("deepjscc", "swinjscc", "swinjscc_ft", "esg_sc_teacher", "esg_sc")},
        "esg_sc_minus_swinjscc_ft": {"-12": vs_ft["-12"]}})

    # Table III: training seeds and held-out burn units
    seeds_folds = {}
    for snr in (-12, -6, 0):
        row = {}
        for nm, A in (("seedA", S), ("seedB", SB)):
            row[f"{nm}_visual"] = paired(A, F, (snr, 96, "jscc"), (snr, 96, "jscc"), lambda x, y: acc(x, vis) - acc(y, vis))
            row[f"{nm}_all"] = paired(A, F, (snr, 96, "jscc_rsdg"), (snr, 96, "jscc_rsdg"),
                                      lambda x, y: acc(x, lambda q: True) - acc(y, lambda q: True))
        for fold in (1, 2):
            Af = {k: v for k, v in S.items() if v["fold"] == fold}
            row[f"fold{fold}_visual"] = paired(Af, F, (snr, 96, "jscc"), (snr, 96, "jscc"),
                                               lambda x, y: acc(x, vis) - acc(y, vis))
        seeds_folds[str(snr)] = row
    path = os.path.join(a.out, "robustness_table.json")
    table = {}
    if os.path.exists(path):
        with open(path) as f:
            table = json.load(f)
    keep = ("seedA_visual", "seedB_visual", "fold1_visual", "fold2_visual")
    table.update(seeds_folds={"-12": {k: seeds_folds["-12"][k] for k in keep}})
    table.setdefault("description", "Visual accuracy gain (pp) of ESG-SC over SwinJSCC-FT at -12 dB, CBR 1/16, Qwen2.5-VL-7B "
                     "(Table III). seeds_folds: SNR -> setting -> [paired mean difference, 95% interval low, high, frames]. "
                     "fading: per-symbol fading with 4-branch MRC, channel -> SNR -> estimate and 95% interval.")
    ST.write_json(path, {k: table[k] for k in ("description", "seeds_folds", "fading") if k in table})

    # Sec. IV-B-1: ESG-SC at CBR 1/16 against SwinJSCC-FT at CBR 1/8, -6 dB
    cross = {str(c): paired(S, F, (-6, c, "jscc"), (-6, 192, "jscc"), lambda x, y: acc(x, vis) - acc(y, vis)) for c in (64, 96)}
    curves_path = os.path.join(a.out, "awgn_curves.json")
    with open(curves_path) as f:
        curves = json.load(f)
    curves["esg_sc_minus_swinjscc_ft_cbr_1_8"] = {
        "description": "Visual accuracy (pp) of ESG-SC at cbar 96 (CBR 1/16) minus SwinJSCC-FT at cbar 192 (CBR 1/8), -6 dB: "
                       "[paired mean difference, 95% interval low, high, frames].",
        "by_cbar": {"96": cross["96"]}}
    ST.write_json(curves_path, curves)
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
