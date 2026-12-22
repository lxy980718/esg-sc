# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Precompute (i) the thermal prior map of every frame from its RSD on the 32x40 latent grid (Sec. III-B) and
(ii) 2000x1500 copies of the raw 4000x3000 RGB frames used for the training crops (Sec. IV-A).

    python scripts/prepare_data.py
"""
import argparse
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esgsc.paths import data_dir, flame3_dir, load_index  # noqa: E402
from esgsc.prior import prior_map  # noqa: E402
from esgsc.rsd import data as D  # noqa: E402
from esgsc.rsd import rsd as R  # noqa: E402

CFG = R.RSDConfig(layers=("global", "fractions", "hotspots", "grid"), max_loc=True, text_style=3)


def one(e):
    root = flame3_dir()
    t = D.read_tiff(os.path.join(root, e["tiff"]))
    dec, nb = R.encode_rsd(t, e["agl_m"], CFG)
    a = prior_map(dec, t.shape[0] // 16, t.shape[1] // 16)
    out = os.path.join(data_dir(), "raw_ds", e["key"].replace("/", "__") + ".jpg")
    raw = os.path.join(root, e["rgb"].replace("Corrected FOV", "Raw"))
    if not os.path.exists(out) and os.path.exists(raw):
        Image.open(raw).convert("RGB").resize((2000, 1500), Image.LANCZOS).save(out, quality=95)
    return e["key"], a, nb, os.path.exists(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(os.path.join(data_dir(), "raw_ds"), exist_ok=True)
    index = load_index()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, index, chunksize=8))
    np.savez_compressed(os.path.join(data_dir(), "priors.npz"), **{k: a for k, a, _, _ in res})
    A = np.stack([a for _, a, _, _ in res])
    print(f"[prep] frames {len(res)}  prior mean {A.mean():.3f}  frac(A>0.5) {(A > 0.5).mean():.3f}  "
          f"rsd bits mean {np.mean([b for _, _, b, _ in res]):.1f}  raw copies {sum(r for *_, r in res)}", flush=True)
