# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Accuracy curves of Fig. 3(a), (b) and the accuracy columns of Table I from the rows of scripts/evaluate.py.

Writes to --out:
  awgn_curves.json     img_visual with 95% bands at the points of Fig. 3(a), (b), and gated_all at -12 dB (Table I, Qwen2.5-VL-7B)
  awgn_means.json      per-point frame means of img_visual, gated_visual, img_all and gated_all (input of link_eval.py)
  qwen3_accuracy.json  Table I, Qwen3-VL-8B columns at -12 dB, CBR 1/16
The bootstrap runs over all evaluated points and metrics, since the baseline bands share one generator, and paper_points
keeps the values that the paper uses.
Per frame: img_visual = accuracy (11) of the 22 visual questions with the RGB image only (prompt 'jscc');
gated_all = accuracy of all 34 questions, where the gated questions (configs/question_gates.json, per held-out fold)
take the answer with the RSD context (prompt 'jscc_rsdg') and the others the RGB-only answer.

Tags (one evaluation tag per scheme, run/ scripts):
  esg_sc_seedA, esg_sc_teacher_seedA      ESG-SC and ESG-SC teacher of seed A (bands with a fresh generator
                                              per point)
  swinjscc_ft, deepjscc, swinjscc             baselines (one generator shared over the schemes, points and metrics)
  esg_sc_original, esg_sc_teacher_original  models of the earlier training run; they come first in the shared
                                              generator stream of the baseline bands, so pass them to reproduce the
                                              released baseline intervals bit for bit (their curves are not used)
  digital                                     no rows: the per-frame Digital accuracy comes from the measured WebP
                                              records (scripts/digital_accuracy.py, --webp_records)
  <tag>_qwen3                                 the same schemes with Qwen3-VL-8B (Table I)
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from esgsc import stats as ST  # noqa: E402
import digital_accuracy as DA  # noqa: E402

SNRS = [-18, -15, -12, -9, -6, -3, 0, 3, 6, 9]       # Fig. 3(a), CBR 1/16
CBARS = [16, 32, 64, 96, 192]                          # Fig. 3(b), -6 dB: CBR 1/96 to 1/8
Q25, Q3 = "Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen3-VL-8B-Instruct"
RELEASE = {"esg_sc_seedA": "esg_sc", "esg_sc_teacher_seedA": "esg_sc_teacher", "swinjscc_ft": "swinjscc_ft",
           "deepjscc": "deepjscc", "swinjscc": "swinjscc"}


def eval_rows(results_dir, tag):
    """{(frame, snr, cbar): {cond: row}} of the unperturbed AWGN rows; a later row of the same key replaces an earlier one."""
    out = defaultdict(dict)
    for r in ST.read_rows(results_dir, tag):
        if ST.unperturbed(r):
            out[(r["frame"], int(r["snr"]), float(r["cbar"]))][r["cond"]] = r
    return out


def neural_frames(rows, gates):
    """(snr, cbar) -> {frame: per-frame record} for the shared-generator bands of the baselines."""
    out = defaultdict(dict)
    for (fr, s, cb), cs in rows.items():
        any_r = next(iter(cs.values()))
        rec = {"fold": any_r["fold"], "psnr": any_r["psnr"], "psnr_fire": any_r.get("psnr_fire"),
               "img_visual": None, "gated_all": None}
        if "jscc" in cs and "jscc_rsdg" in cs:
            img = {x["q"]: x["c"] for x in cs["jscc"]["rows"]}
            both = {x["q"]: x["c"] for x in cs["jscc_rsdg"]["rows"]}
            g = gates[any_r["fold"]]
            gated = {q: (both[q] if q in g else img[q]) for q in img}
            rec["img_visual"] = 100 * np.mean([c for q, c in img.items() if ST.is_visual(q)])
            rec["gated_all"] = 100 * np.mean(list(gated.values()))
        out[(s, cb)][fr] = rec
    return out


def frame_scores(rows, gates):
    """'snr|cbar' -> {frame: frame_metrics} over the frames with both prompts and all 34 answers."""
    out = {}
    for (fr, snr, cbar), slot in rows.items():
        if "jscc" not in slot or "jscc_rsdg" not in slot:
            continue
        img = {q["q"]: int(q["c"]) for q in slot["jscc"]["rows"]}
        both = {q["q"]: int(q["c"]) for q in slot["jscc_rsdg"]["rows"]}
        if len(img) != 34 or len(both) != 34:
            raise ValueError(f"{fr} {snr} {cbar}: incomplete answers")
        fold = slot["jscc"]["fold"]
        out.setdefault(f"{snr}|{cbar:g}", {})[fr] = ST.frame_metrics(img, both, fold, gates[fold])
    return out


def table_of_means(scores):
    return {p: {k: float(np.mean([v[k] for v in fr.values() if v.get(k) is not None]))
                for k in ("img_visual", "gated_all", "gated_visual", "img_all")} for p, fr in scores.items()}


def paper_points(curve, scheme):
    """Values of one curve that the paper uses: img_visual with its band at the points of Fig. 3(a), (b) and the gated_all
    mean of Table I. The lowest rate of the official SwinJSCC is cbar 32 (CBR 1/48)."""
    out = {}
    for p in [f"{s}|96" for s in SNRS] + [f"-6|{c}" for c in CBARS if c != 96]:
        if p not in curve or (scheme == "swinjscc" and p == "-6|16"):
            continue
        out[p] = {"img_visual": curve[p]["img_visual"]}
        if p == "-12|96":
            out[p]["gated_all"] = {k: curve[p]["gated_all"][k] for k in ("mean", "n")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--out", default="results/paper_results")
    ap.add_argument("--gates", default=str(ROOT / "configs" / "question_gates.json"))
    ap.add_argument("--webp_records", required=True, help="per-frame WebP records with Qwen2.5-VL-7B (digital_accuracy.py)")
    ap.add_argument("--webp_records_qwen3", default=None, help="the same records with Qwen3-VL-8B (Table I)")
    ap.add_argument("--rsd_bits_tag", default="esg_sc_original", help="tag whose rows give the RSD bits of each frame")
    ap.add_argument("--stream_tags", default="esg_sc_original,esg_sc_teacher_original",
                    help="tags that precede the baselines in the shared bootstrap stream ('' to skip)")
    a = ap.parse_args()
    g25 = ST.load_gates(a.gates, Q25)

    # 1) baselines and Digital: one generator over schemes, points and metrics, in this order (Fig. 3(a), (b))
    points = [(s, 96.0) for s in SNRS] + [(-6, float(c)) for c in CBARS if c != 96]
    neural = [t for t in a.stream_tags.split(",") if t] + ["swinjscc_ft", "deepjscc", "swinjscc"]
    per = {t: neural_frames(eval_rows(a.results_dir, t), g25) for t in neural}
    from esgsc.paths import fold_frames
    fold_of = {e["key"]: f for f in (1, 2) for e in fold_frames(f)[1]}         # held-out frames, fold 1 first
    rd = {r["frame"]: r["rsd_bits"] for r in ST.read_rows(a.results_dir, a.rsd_bits_tag)}
    per["digital"] = DA.digital_frames(DA.load_records(a.webp_records), g25, fold_of, rd, points)
    band = ST.Band()
    curves = {}
    for t, data in per.items():
        curves[t] = {}
        for p in points:
            if p not in data:
                continue
            row = {}
            for m in ("img_visual", "gated_all", "psnr"):
                b = band(data[p], m)
                if b is not None:
                    row[m] = b
            curves[t][f"{p[0]}|{p[1]:g}"] = row

    # 2) ESG-SC and its teacher of seed A: fresh generator per point (Figs. 3 and 4)
    scores = {t: frame_scores(eval_rows(a.results_dir, t), g25) for t in ("esg_sc_seedA", "esg_sc_teacher_seedA")}
    schemes = {t: paper_points(curves[t], t) for t in ("digital", "deepjscc", "swinjscc", "swinjscc_ft")}
    for t, name in (("esg_sc_teacher_seedA", "esg_sc_teacher"), ("esg_sc_seedA", "esg_sc")):
        schemes[name] = paper_points({p: {m: ST.band_of(fr, m) for m in ("img_visual", "gated_all")}
                                      for p, fr in scores[t].items()}, name)
    ST.write_json(os.path.join(a.out, "awgn_curves.json"), {
        "description": "Frame-mean accuracy (%) of Qwen2.5-VL-7B on the AWGN channel, keys \"SNR|cbar\" (cbar 96 = CBR "
                       "1/16). img_visual: visual accuracy, i.e. the 22 visual questions with the RGB image only, at the "
                       "points of Fig. 3(a), (b) with the 95% fold-stratified frame-bootstrap interval lo, hi. "
                       "gated_all: all 34 questions with the gated RSD context at the point of Table I. n: frames.",
        "schemes": schemes})

    # 3) per-point means for the link evaluation (Fig. 4)
    means = {RELEASE[t]: table_of_means(frame_scores(eval_rows(a.results_dir, t), g25)) for t in RELEASE}
    ST.write_json(os.path.join(a.out, "awgn_means.json"), {
        "description": "Frame means (%) per 'SNR|cbar' of img_visual, gated_all, gated_visual and img_all, Qwen2.5-VL-7B.",
        "schemes": means})

    # 4) Qwen3-VL-8B at -12 dB (Table I)
    if a.webp_records_qwen3:
        g3 = ST.load_gates(a.gates, Q3)
        q3 = {}
        for t, name in (("swinjscc_ft", "swinjscc_ft"), ("deepjscc", "deepjscc"), ("swinjscc", "swinjscc"),
                        ("esg_sc_teacher_seedA", "esg_sc_teacher"), ("esg_sc_seedA", "esg_sc")):
            tab = table_of_means(frame_scores(eval_rows(a.results_dir, t + "_qwen3"), g3))["-12|96"]
            q3[name] = {"gated_all": tab["gated_all"], "img_visual": tab["img_visual"]}
        dig = DA.digital_frames(DA.load_records(a.webp_records_qwen3), g3, fold_of, rd, [(-12, 96.0)])[(-12, 96.0)]
        q3["digital"] = {m: float(np.mean([v[m] for v in dig.values() if v[m] is not None])) for m in ("gated_all", "img_visual")}
        ST.write_json(os.path.join(a.out, "qwen3_accuracy.json"), {
            "description": "Qwen3-VL-8B at -12 dB, CBR 1/16 (Table I): gated_all = accuracy (%) of all 34 questions with "
                           "the gated RSD context, img_visual = accuracy (%) of the 22 visual questions with the RGB "
                           "image only.",
            "schemes": q3})
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
