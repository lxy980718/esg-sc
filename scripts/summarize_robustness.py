# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Robustness results of Sec. IV-D and the reference numbers of Sec. I.

Writes to --out:
  snr_offset.json         Fig. 7(a): RGB-only visual accuracy when both ends condition on an SNR offset of -3, 0, +3 dB
  prior_shift.json        Fig. 7(b): thermal-ROI PSNR gain of ESG-SC with a shared prior shift over the uniform
                          allocation without shift (one and two patches average the horizontal and vertical shifts)
  robustness_table.json   adds the fading rows of Table III (run summarize_comparisons.py first)
  reference_numbers.json  uncompressed visual accuracy and accuracy without the image
Estimator: fold-stratified frame bootstrap with a fresh generator per statistic (esgsc.stats.stat).
Tags (models of the earlier training run, CBR 1/16):
  esg_sc_original_offsets   ESG-SC, --snr_offsets=-3,0,3 at -12, -6, 0 dB (Qwen2.5-VL-7B)
  swinjscc_ft_offsets         SwinJSCC-FT, --snr_offsets=-3,0,3 at -12, -6, 0 dB (Qwen2.5-VL-7B)
  esg_sc_original_shifts    ESG-SC, --prior_shifts 0:0,1:0,0:1,2:0,0:2 at -12, -6 dB
  esg_sc_original_uniform   ESG-SC with --alloc uniform at -12, -6 dB
  esg_sc_original_fading    ESG-SC, --channels rician,rayleigh --n_r 4 at -12 dB (Qwen2.5-VL-7B)
  swinjscc_ft_fading          SwinJSCC-FT, the same fading cases
  uncompressed                --codec none (Qwen2.5-VL-7B)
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


def mean_only(s):
    """Frame mean without the interval, for the values that the paper gives without one."""
    return {k: s[k] for k in ("estimate", "n_frames")}


def rows_of(results_dir, tag):
    return ST.primary(ST.read_rows(results_dir, tag))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--out", default="results/paper_results")
    ap.add_argument("--no_image", default=str(ROOT / "configs" / "no_image_accuracy.json"))
    a = ap.parse_args()
    awgn = dict(channel="awgn", noise_seed_index=0)

    # Fig. 7(a): conditioning-SNR offset
    st = rows_of(a.results_dir, "esg_sc_original_offsets")
    ft = rows_of(a.results_dir, "swinjscc_ft_offsets")
    folds = ST.folds_of(st)
    accuracy, gap = {}, {}
    for snr in (-12, -6, 0):
        for o in (-3, 0, 3):
            m = dict(awgn, snr=snr, snr_offset_db=o, prior_dx_patches=0, prior_dy_patches=0)
            std, ftd = ST.table(st, ST.visual_acc, **m), ST.table(ft, ST.visual_acc, **m)
            key = f"{snr}|{o}"
            accuracy[key] = {"esg_sc": mean_only(ST.stat(std, folds)), "swinjscc_ft": mean_only(ST.stat(ftd, folds))}
            gap[key] = mean_only(ST.paired_stat(std, ftd, folds))
    ST.write_json(os.path.join(a.out, "snr_offset.json"), {
        "description": "Visual accuracy (%) with the RGB image only when both ends condition on an SNR offset (Fig. 7(a)), "
                       "CBR 1/16. Keys SNR|offset -> scheme -> frame mean; gap: paired mean difference (pp) of ESG-SC minus "
                       "SwinJSCC-FT.",
        "accuracy": accuracy, "gap": gap})

    # Fig. 7(b): shared prior shift against the uniform allocation without shift
    shift_rows = rows_of(a.results_dir, "esg_sc_original_shifts")
    uni_rows = rows_of(a.results_dir, "esg_sc_original_uniform")
    sf = ST.folds_of(uni_rows)
    gain = {}
    for snr in (-12, -6):
        uni0 = ST.table(uni_rows, ST.field("psnr_thermal_roi"), snr=snr, prior_dx_patches=0, prior_dy_patches=0, **awgn)
        shifted = lambda dx, dy: ST.table(shift_rows, ST.field("psnr_thermal_roi"), snr=snr,  # noqa: E731
                                          prior_dx_patches=dx, prior_dy_patches=dy, snr_offset_db=0, **awgn)
        blk = {}
        for name, pairs in (("0", [(0, 0)]), ("1", [(1, 0), (0, 1)]), ("2", [(2, 0), (0, 2)])):
            tabs = [shifted(dx, dy) for dx, dy in pairs]
            g = {f: np.mean([t[f] for t in tabs]) - uni0[f] for f in uni0
                 if uni0[f] is not None and all(t.get(f) is not None for t in tabs)}
            blk[name] = ST.stat(g, sf)
        gain[str(snr)] = blk
    ST.write_json(os.path.join(a.out, "prior_shift.json"), {
        "description": "Thermal-ROI PSNR gain (dB) of ESG-SC with a shared prior shift of 0, 1 or 2 latent patches over "
                       "the uniform allocation without shift, paired per frame, CBR 1/16 (Fig. 7(b)). Keys SNR -> shift.",
        "gain": gain})

    # Table III: per-symbol Rician and Rayleigh fading with 4-branch MRC
    sfad = rows_of(a.results_dir, "esg_sc_original_fading")
    ffad = rows_of(a.results_dir, "swinjscc_ft_fading")
    ff = ST.folds_of(sfad)
    fading = {ch: {str(snr): ST.paired_stat(ST.table(sfad, ST.visual_acc, channel=ch, snr=snr),
                                            ST.table(ffad, ST.visual_acc, channel=ch, snr=snr), ff)
                   for snr in (-12,)} for ch in ("rician", "rayleigh")}
    path = os.path.join(a.out, "robustness_table.json")
    table = {}
    if os.path.exists(path):
        with open(path) as f:
            table = json.load(f)
    table["fading"] = fading
    table.setdefault("description", "Visual accuracy gain (pp) of ESG-SC over SwinJSCC-FT at -12 dB, CBR 1/16, Qwen2.5-VL-7B "
                     "(Table III). seeds_folds: SNR -> setting -> [paired mean difference, 95% interval low, high, frames]. "
                     "fading: per-symbol fading with 4-branch MRC, channel -> SNR -> estimate and 95% interval.")
    ST.write_json(path, {k: table[k] for k in ("description", "seeds_folds", "fading") if k in table})

    # reference numbers
    ref = rows_of(a.results_dir, "uncompressed")
    rf = ST.folds_of(ref)
    with open(a.no_image) as f:
        no_image = json.load(f)
    ST.write_json(os.path.join(a.out, "reference_numbers.json"), {
        "description": "Reference numbers, Qwen2.5-VL-7B. uncompressed_visual_accuracy: visual accuracy (%) with the "
                       "uncompressed RGB frame (footnote of Sec. I); no_image_accuracy: accuracy (fraction) of the visual "
                       "and of all 34 questions without the image, i.e. with the question only (none) or with the RSD "
                       "context only (rsd_only), measured by the companion RSD pipeline (footnote of Sec. I and the "
                       "Digital results where no image arrives).",
        "uncompressed_visual_accuracy": mean_only(ST.stat({r["frame"]: ST.visual_acc(r) for r in ref}, rf)),
        "no_image_accuracy": no_image})
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
