# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Question groups, accuracy (11) per frame, row loading and the fold-stratified frame bootstrap of Sec. IV-A.

All intervals are 95% percentile intervals of 10,000 frame resamples drawn within each held-out fold; gains are paired
per frame. Several estimators of the same kind exist because each paper result was produced with one of them, and the
generator state is part of the interval:
  summarize / stat / paired_stat   fresh generator per call (seed 20261013), whole draws at once
                                   (Figs. 6(b), 7, Table III fading, reference numbers)
  Band                             one generator shared by consecutive calls, blocks of 500 draws (baseline curves of Fig. 3)
  band_of                          fresh generator per call, blocks of 500 draws (ESG-SC curves of Fig. 3)
  SharedBoot                       one generator shared by consecutive calls, one resample per draw
                                   (Fig. 3(c), Fig. 6(a), Table III seeds and folds)
"""
import glob
import json
import os

import numpy as np

SEED, DRAWS = 20261013, 10000
TH9 = {"PD1", "PD7", "CL1", "CMR4", "DS1", "DS3", "DS7", "DS8", "LD1"}     # 9 temperature questions


def is_visual(q):
    """The 22 visual questions: neither temperature nor cross-modal (CMR*) questions."""
    return q not in TH9 and not q.startswith("CMR")


def visual_acc(row):
    """Visual accuracy (11) of one RGB-only row in percent."""
    a = {q["q"]: q["c"] for q in row["rows"]}
    vis = sorted(q for q in a if is_visual(q))
    return 100.0 * float(np.mean([a[q] for q in vis]))


def frame_metrics(img, both, fold, gate):
    """Per-frame accuracies: img = {q: correct} with the RGB image only, both = with the RSD context. The learned
    question gate takes the RSD-context answer for the gated questions (Sec. IV-A)."""
    gated = {q: both[q] if q in gate else v for q, v in img.items()}
    vis = [q for q in img if is_visual(q)]
    mean = lambda a, qs: 100 * np.mean([a[q] for q in qs])  # noqa: E731
    return {"fold": fold, "img_visual": mean(img, vis), "gated_all": mean(gated, img), "gated_visual": mean(gated, vis),
            "img_all": mean(img, img)}


def load_gates(path, mllm):
    """{fold: set of gated question ids} from configs/question_gates.json."""
    with open(path) as f:
        g = json.load(f)[mllm]
    return {int(k): set(v) for k, v in g.items()}


def tag_files(results_dir, tag):
    return sorted(glob.glob(os.path.join(results_dir, "eval", f"{tag}_s*of*.jsonl")))


def read_rows(results_dir, tag):
    """Rows of one evaluation tag (scripts/evaluate.py) in shard and line order."""
    files = tag_files(results_dir, tag)
    if not files:
        raise FileNotFoundError(f"no rows for tag {tag} in {results_dir}/eval")
    out = []
    for path in files:
        with open(path) as f:
            out += [json.loads(line) for line in f if line.strip()]
    return out


def primary(rows):
    """The one row per frame and case that carries the RGB-only answers ('jscc') or, without MLLM, the PSNR ('psnr')."""
    return [r for r in rows if r["cond"] in ("jscc", "psnr")]


def unperturbed(r):
    return (r.get("snr_offset_db", 0) == 0 and r.get("prior_dx_patches", 0) == 0 and r.get("prior_dy_patches", 0) == 0
            and r.get("channel", "awgn") == "awgn" and r.get("noise_seed_index", 0) == 0)


def table(rows, value, **match):
    """{frame: value(row)} for the rows whose fields equal match."""
    out = {}
    for r in rows:
        if all(r.get(k) == v for k, v in match.items()):
            if r["frame"] in out:
                raise ValueError(f"Duplicate frame {r['frame']} for {match}")
            out[r["frame"]] = value(r)
    return out


def field(name):
    return lambda r: r.get(name)


def folds_of(rows):
    return {r["frame"]: r["fold"] for r in rows}


# ------------------------------------------------------------------ fresh generator per call
def strat_boot(values, folds, draws=DRAWS, seed=SEED):
    """Bootstrap distribution of the frame mean, resampling frames within each fold."""
    values, folds = np.asarray(values, float), np.asarray(folds)
    rng = np.random.default_rng(seed)
    total = np.zeros(draws)
    for f in sorted(set(folds.tolist())):
        idx = np.flatnonzero(folds == f)
        pick = rng.integers(0, len(idx), size=(draws, len(idx)))
        total += values[idx][pick].sum(axis=1)
    return total / len(values)


def summarize(values, folds, draws=DRAWS, seed=SEED):
    values = np.asarray(values, float)
    boot = strat_boot(values, folds, draws, seed)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"estimate": float(values.mean()), "ci95": [float(lo), float(hi)], "n_frames": int(len(values))}


def stat(values, folds):
    """values, folds: dicts keyed by frame; None and non-finite entries are dropped."""
    keys = [k for k, v in values.items() if v is not None and np.isfinite(v)]
    if not keys:
        return {"estimate": None, "ci95": None, "n_frames": 0}
    return summarize(np.array([values[k] for k in keys]), np.array([folds[k] for k in keys]))


def paired_stat(a, b, folds):
    keys = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    return stat({k: a[k] - b[k] for k in keys}, folds)


# ------------------------------------------------------------------ blocks of 500 draws
def _block_reps(x, folds, rng, draws=DRAWS, block=500):
    reps = np.zeros(draws)
    for f in np.unique(folds):
        v = x[folds == f]
        for s in range(0, draws, block):
            n = min(block, draws - s)
            reps[s:s + n] += v[rng.integers(0, len(v), size=(n, len(v)))].sum(axis=1) / len(x)
    return reps


class Band:
    """Mean and 95% band of a frame mean with one generator shared by consecutive calls."""

    def __init__(self, seed=SEED):
        self.rng = np.random.default_rng(seed)

    def __call__(self, frames, metric):
        vals = [(v["fold"], v[metric]) for v in frames.values() if v[metric] is not None]
        if not vals:
            return None
        folds = np.array([f for f, _ in vals])
        x = np.array([v for _, v in vals], float)
        lo, hi = np.quantile(_block_reps(x, folds, self.rng), [0.025, 0.975])
        return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(x))}


def band_of(frames, metric, seed=SEED):
    """Mean and 95% band of a frame mean with a fresh generator."""
    vals = [(v["fold"], v[metric]) for v in frames.values() if v.get(metric) is not None]
    folds = np.array([f for f, _ in vals])
    x = np.array([v for _, v in vals], float)
    lo, hi = np.quantile(_block_reps(x, folds, np.random.default_rng(seed)), [0.025, 0.975])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(x))}


# ------------------------------------------------------------------ one resample per draw
class SharedBoot:
    """[mean, 2.5th, 97.5th percentile, frames] of a frame mean; one generator shared by consecutive calls."""

    def __init__(self, seed=SEED):
        self.rng = np.random.default_rng(seed)

    def __call__(self, d, fo, draws=DRAWS):
        d, fo = np.asarray(d, float), np.asarray(fo)
        idx = [np.where(fo == f)[0] for f in np.unique(fo)]
        m = np.empty(draws)
        for b in range(draws):
            s = np.concatenate([i[self.rng.integers(0, len(i), len(i))] for i in idx])
            m[b] = d[s].mean()
        return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), int(len(d))]


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(json.dumps(obj, indent=1, allow_nan=False) + "\n")
