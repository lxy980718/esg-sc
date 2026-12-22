# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Match the frames of the FLAME 3 Sycan Marsh CV subset to the WildFireVQA frames through the radiometric summary that
WildFireVQA stores with every question, and write $ESG_DATA/index.json (one record per frame: file paths relative to
$FLAME3_DIR, burn unit, WildFireVQA image id, flight altitude). The 738 matched frames are used in Sec. IV.

    python scripts/build_index.py
"""
import argparse
import json
import os
import sys
from pathlib import Path
from multiprocessing import Pool

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esgsc.paths import data_dir, flame3_dir  # noqa: E402
from esgsc.rsd import data, rules  # noqa: E402


def _stats(path):
    return data.tiff_stats(data.read_tiff(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    fl = data.scan_flame3()
    keys = sorted(k for k, v in fl.items() if "tiff" in v)
    with Pool(a.workers) as p:
        st = dict(zip(keys, p.map(_stats, [fl[k]["tiff"] for k in keys])))
    wf = data.load_wfvqa()
    mapping, rep = data.match_frames(st, wf)
    print("[matching]", json.dumps(rep), flush=True)
    root = flame3_dir()
    index = []
    for fk, wk in sorted(mapping.items()):
        qs = wf[wk]
        t = data.read_tiff(fl[fk]["tiff"])
        agl = qs["PD1"]["hotspot_gt"]["agl_m"]
        hs, _ = rules.hotspots(t, agl, connectivity=8)
        index.append({"key": f"{fk[0]}/{fk[1]:05d}", "label": fk[0], "num": fk[1], "unit": wk[0], "image_id": wk[1],
                      "agl_m": agl, "n_hotspots": len(hs),
                      **{k: os.path.relpath(v, root) for k, v in fl[fk].items()},
                      "tmax": st[fk]["max"], "tmin": st[fk]["min"]})
    os.makedirs(data_dir(), exist_ok=True)
    out = os.path.join(data_dir(), "index.json")
    with open(out, "w") as f:
        json.dump(index, f, indent=1)
    print("WROTE", out, len(index), "frames", flush=True)


if __name__ == "__main__":
    main()
