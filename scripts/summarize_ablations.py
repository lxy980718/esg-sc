# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Ablation results of Sec. IV-C and the numbers of Fig. 5.

Writes to --out:
  stp_gain.json               Fig. 6(a): ESG-SC minus w/o STP, seeds A and B averaged within each frame
                              (one generator, seed 20261013, shared by the six statistics in the order below)
  pga_gain.json               Fig. 6(b): kappa = 16 minus kappa = 0 (uniform) with the same ESG-SC codec
                              (fresh generator per statistic)
  distillation_ablation.json  Table II: mean whole-frame and prior-region PSNR over the 316 frames of fold 1
  qualitative_examples.json   Fig. 5: thermal-ROI PSNR of frames 00319 and 00178 at -6 dB
Tags (CBR 1/16):
  esg_sc_seedA, esg_sc_seedB, wo_stp_seedA, wo_stp_seedB   -12, -6, 0 dB, Qwen2.5-VL-7B (Fig. 6(a))
  esg_sc_original_k16, esg_sc_original_k0                  --no_mllm, --kappa 16 / 0, -12, -6, 0, 6 dB (Fig. 6(b))
  no_distillation, ad_stage1, esg_sc_original, esg_sc_teacher_original   fold 1, -12, -6, 0, 6 dB (Table II)
  digital_webp, deepjscc, swinjscc, swinjscc_ft, esg_sc_original           -6 dB (Fig. 5)
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from esgsc import stats as ST  # noqa: E402

POINTS = ["-12|96", "-6|96", "0|96", "6|96"]


def awgn_jscc(results_dir, tag):
    """{(frame, snr): row} of the unperturbed RGB-only rows at CBR 1/16."""
    out = {}
    for r in ST.read_rows(results_dir, tag):
        if r["cond"] == "jscc" and ST.unperturbed(r) and float(r["cbar"]) == 96.0:
            out[(r["frame"], r["snr"])] = r
    return out


def stp_gain(results_dir):
    boot = ST.SharedBoot()
    D = {s: (awgn_jscc(results_dir, f"esg_sc_seed{s}"), awgn_jscc(results_dir, f"wo_stp_seed{s}")) for s in "AB"}
    res = {}
    for metric, valid in (("psnr_thermal_roi", lambda r: r.get("thermal_roi_valid", False)),
                          ("psnr_prior", lambda r: r.get("prior_roi_pixels", 0) > 0)):
        for snr in (-12, -6, 0):
            frames = sorted(set(k[0] for k in D["A"][0] if k[1] == snr))
            d, fo = [], []
            for fr in frames:
                vals = []
                for s in "AB":
                    full, wo = D[s]
                    x, y = full[(fr, snr)], wo[(fr, snr)]
                    if valid(x) and x.get(metric) is not None and y.get(metric) is not None:
                        vals.append(x[metric] - y[metric])
                if len(vals) == 2:
                    d.append(np.mean(vals))
                    fo.append(D["A"][0][(fr, snr)]["fold"])
            res[f"{metric}|{snr}"] = boot(d, fo)
    return res


def pga_gain(results_dir):
    k16 = ST.primary(ST.read_rows(results_dir, "esg_sc_original_k16"))
    k0 = ST.primary(ST.read_rows(results_dir, "esg_sc_original_k0"))
    folds = ST.folds_of(k16 + k0)
    snrs = sorted({r["snr"] for r in k16})
    out = {}
    for name, key in (("thermal_roi", "psnr_thermal_roi"), ("prior_regions", "psnr_prior")):
        vals = [ST.paired_stat(ST.table(k16, ST.field(key), snr=s, cbar=96.0), ST.table(k0, ST.field(key), snr=s, cbar=96.0),
                               folds) for s in snrs]
        out[name] = {"x": snrs, "y": [v["estimate"] for v in vals], "ci": [v["ci95"] for v in vals]}
    return out


def fold1_psnr(results_dir, tag):
    """Mean whole-frame PSNR and prior-region PSNR over the fold-1 frames at each point of Table II."""
    slots = {}
    for r in ST.read_rows(results_dir, tag):
        if r["fold"] == 1 and ST.unperturbed(r):
            slots.setdefault((r["frame"], r["snr"], float(r["cbar"])), r)
    acc = {}
    for (fr, s, cb), r in slots.items():
        key = f"{s}|{cb:g}"
        if key not in POINTS:
            continue
        acc.setdefault(key, {"psnr": [], "psnr_fire": []})
        acc[key]["psnr"].append(r["psnr"])
        if r.get("psnr_fire") is not None:
            acc[key]["psnr_fire"].append(r["psnr_fire"])
    return {k: {"psnr": float(np.mean(acc[k]["psnr"])), "psnr_fire": float(np.mean(acc[k]["psnr_fire"])),
                "n": len(acc[k]["psnr"])} for k in POINTS if k in acc}


def examples(results_dir):
    frames = ["Fire/00178", "Fire/00319"]
    rows = []
    for fr in frames:
        for tag, name in (("digital_webp", "digital"), ("deepjscc", "deepjscc"), ("swinjscc", "swinjscc"),
                          ("swinjscc_ft", "swinjscc_ft"), ("esg_sc_original", "esg_sc")):
            hit = [r for r in ST.primary(ST.read_rows(results_dir, tag))
                   if r["frame"] == fr and r["snr"] == -6 and float(r["cbar"]) == 96.0 and ST.unperturbed(r)]
            r = hit[0]
            rows.append({"frame": fr, "scheme": name, "snr": -6, "thermal_roi_psnr": r["psnr_thermal_roi"]})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--out", default="results/paper_results")
    a = ap.parse_args()
    ST.write_json(os.path.join(a.out, "stp_gain.json"), {
        "description": "PSNR gain (dB) of STP, ESG-SC minus w/o STP, averaged over seeds A and B within each frame, CBR "
                       "1/16 (Fig. 6(a)). Keys metric|SNR -> [mean, 95% interval low, high, frames]; psnr_thermal_roi: "
                       "thermal ROI, psnr_prior: prior-defined regions.",
        "gains": stp_gain(a.results_dir)})
    ST.write_json(os.path.join(a.out, "pga_gain.json"), {
        "description": "PSNR gain (dB) of PGA, kappa = 16 minus the uniform allocation (kappa = 0) with the same ESG-SC "
                       "codec, CBR 1/16 (Fig. 6(b)). x: SNR (dB), y: paired mean gain, ci: 95% interval.",
        **pga_gain(a.results_dir)})
    ST.write_json(os.path.join(a.out, "distillation_ablation.json"), {
        "description": "Fold 1 (316 frames), CBR 1/16: whole-frame PSNR (psnr) and prior-region PSNR (psnr_fire) in dB of "
                       "the lightweight encoder variants and the ESG-SC teacher (Table II). Keys SNR|cbar.",
        "variants": {"no_distillation": fold1_psnr(a.results_dir, "no_distillation"),
                     "ad_stage1": fold1_psnr(a.results_dir, "ad_stage1"),
                     "ad_stage2_esg_sc": fold1_psnr(a.results_dir, "esg_sc_original"),
                     "esg_sc_teacher": fold1_psnr(a.results_dir, "esg_sc_teacher_original")}})
    ST.write_json(os.path.join(a.out, "qualitative_examples.json"), {
        "description": "Fig. 5: thermal-ROI PSNR (dB) of the reconstructions of fire frames 00319 and 00178 at -6 dB, "
                       "CBR 1/16 (models of the earlier training run, Sec. IV-A).",
        "rows": examples(a.results_dir)})
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
