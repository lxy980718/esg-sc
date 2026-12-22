# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""FLAME 3 Sycan Marsh CV subset <-> WildFireVQA questions (Sec. IV-A).

The Kaggle subset numbers frames 00001..00622 under Fire/ and 00001..00116 under No Fire/; WildFireVQA numbers
them per burn unit (Sycan 2A Fire, Sycan 2D Fire, Sycan 2D No Fire). Frames are matched through the radiometric
summary WildFireVQA stores with every question (min/max/mean/std of the Celsius TIFF), so the mapping does not
rely on file numbering.
"""
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from esgsc.paths import flame3_dir, wfvqa_dir

WF_UNITS = ("Sycan_2A_FIRE", "Sycan_2D_FIRE", "Sycan_2D_NoFIRE")
THERMAL_Q = ("PD1", "PD7", "CL1", "CMR4", "DS1", "DS3", "DS7", "DS8", "LD1")   # temperature-related questions


def read_tiff(path):
    import tifffile
    t = tifffile.imread(path)
    t = np.asarray(t)
    if t.ndim == 3:   # single band stored with a trailing/leading singleton axis
        t = t.squeeze()
    return t.astype(np.float32)


def _num(path):
    m = re.search(r"(\d+)\D*$", os.path.splitext(os.path.basename(path))[0])
    return int(m.group(1)) if m else None


def scan_flame3(root=None):
    """Return {(label, num): {kind: path}} for label in {Fire, No Fire}; kinds: tiff, rgb, rgb_raw, thermal_jpg."""
    root = root or flame3_dir()
    out = defaultdict(dict)
    for label in ("Fire", "No Fire"):
        base = os.path.join(root, label)
        for p in glob.glob(os.path.join(base, "**", "*"), recursive=True):
            if not os.path.isfile(p):
                continue
            rel = os.path.relpath(p, base).lower()
            ext = os.path.splitext(p)[1].lower()
            n = _num(p)
            if n is None:
                continue
            if ext in (".tif", ".tiff"):
                kind = "tiff"
            elif ext in (".jpg", ".jpeg") and rel.startswith("rgb") and "corrected" in rel:
                kind = "rgb"
            elif ext in (".jpg", ".jpeg") and rel.startswith("rgb"):
                kind = "rgb_raw"
            elif ext in (".jpg", ".jpeg") and rel.startswith("thermal"):
                kind = "thermal_jpg"
            else:
                kind = "other:" + rel
            out[(label, n)][kind] = p
    return out


def tiff_stats(t):
    flat = np.sort(t.ravel())
    n = flat.size
    k3 = max(1, int(round(0.03 * n)))
    return {
        "min": float(flat[0]), "max": float(flat[-1]),
        "mean": float(t.mean(dtype=np.float64)), "std": float(t.std(dtype=np.float64)),
        "top3pct_mean": float(flat[-k3:].mean(dtype=np.float64)),
        "top3px_mean": float(flat[-3:].mean(dtype=np.float64)),
        "pct_over_200": float(100.0 * (t >= 200).mean()), "pct_over_400": float(100.0 * (t >= 400).mean()),
        "shape": list(t.shape), "dtype": str(t.dtype),
    }


def load_wfvqa(units=WF_UNITS, root=None):
    """Return {(unit, image_id): {question_id: record}}."""
    root = root or wfvqa_dir()
    by = defaultdict(dict)
    for u in units:
        fs = glob.glob(os.path.join(root, f"*vqa_response_{u}_*.json"))
        assert len(fs) == 1, (u, fs)
        for x in json.load(open(fs[0])):
            if "question_id" in x:
                by[(u, x["image_id"])][x["question_id"]] = x
    return by


_SCALE = {"mean": 0.01, "std": 0.001, "top3_mean": 0.02, "pct_over_200": 0.001, "pct_over_400": 0.001}
_FLAME_FIELD = {"top3_mean": "top3pct_mean"}


def _dist(st, s):
    return sum(abs(st[_FLAME_FIELD.get(f, f)] - s[f]) / sc for f, sc in _SCALE.items() if f in s)


def match_frames(flame_stats, wf, tol_mm=2e-3, tol_mean=2e-2):
    """flame_stats: {(label, num): stats}; wf: load_wfvqa(). Returns ({flame_key: wf_key}, report).

    Candidates agree on min/max (and roughly mean); among them the full stored summary (std, top-3% mean,
    shares above 200/400 C) decides, with a one-to-one greedy assignment by increasing distance. Hovering
    sequences contain near-identical frames, so min/max/mean alone is not unique."""
    cand = defaultdict(list)
    for k, qs in wf.items():
        s = next(iter(qs.values()))["temp_summary"]
        cand[(round(s["min"], 2), round(s["max"], 2))].append((k, s))
    pairs, n_multi = [], 0
    has_cand = set()
    for fk, st in flame_stats.items():
        hits = {}
        for dmin in (-0.01, 0.0, 0.01):
            for dmax in (-0.01, 0.0, 0.01):
                for k, s in cand.get((round(st["min"] + dmin, 2), round(st["max"] + dmax, 2)), []):
                    if (abs(s["min"] - st["min"]) <= tol_mm and abs(s["max"] - st["max"]) <= tol_mm
                            and abs(s["mean"] - st["mean"]) <= tol_mean):
                        hits[k] = _dist(st, s)
        n_multi += len(hits) > 1
        if hits:
            has_cand.add(fk)
        pairs += [(d, fk, k) for k, d in hits.items()]
    mapping, used, dists = {}, set(), []
    for d, fk, k in sorted(pairs):
        if fk not in mapping and k not in used:
            mapping[fk] = k
            used.add(k)
            dists.append(d)
    unmatched = [fk for fk in flame_stats if fk not in mapping]
    report = {"n_flame": len(flame_stats), "n_wf": len(wf), "matched": len(mapping), "unmatched": len(unmatched),
              "frames_with_several_candidates": n_multi, "frames_without_candidate": len(flame_stats) - len(has_cand),
              "match_distance_max": float(max(dists)) if dists else None,
              "match_distance_p99": float(np.percentile(dists, 99)) if dists else None,
              "unmatched_examples": [list(x) for x in unmatched[:10]]}
    return mapping, report


def fold_split(index, fold):
    """Two folds by burn unit (Sycan 2A vs 2D). Unit 2A has no No-Fire frames, so the No-Fire frames (all from
    unit 2D) are split into time halves, one per fold. Returns (train, test)."""
    nofire = sorted([e for e in index if "NoFIRE" in e["unit"]], key=lambda e: e["image_id"])
    h = len(nofire) // 2
    a = [e for e in index if e["unit"] == "Sycan_2A_FIRE"]
    d = [e for e in index if e["unit"] == "Sycan_2D_FIRE"]
    if fold == 1:
        return a + nofire[:h], d + nofire[h:]
    if fold == 2:
        return d + nofire[h:], a + nofire[:h]
    raise ValueError(fold)
