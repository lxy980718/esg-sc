# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Complexity of Table IV (Sec. III-F and IV-E) at 640x512: parameters, FLOPs (torch flop counter, one
multiply-accumulate = 2 FLOPs) and latency (median of repeated batch-1 calls after warm-up) of the UAV encoders of
ESG-SC, the ESG-SC teacher, SwinJSCC and DeepJSCC and of the GCS decoders. The time of the allocation (20) is printed
as well, but the times of Table IV exclude STP and PGA.

Usage: complexity.py [--device cuda|cpu] [--threads N] [--out file.json]
The CPU column of Table IV runs with --device cpu; the official SwinJSCC blocks must have the device fix of
run/00_setup.sh applied to run without CUDA.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esgsc.alloc import allocate  # noqa: E402
from esgsc.deepjscc import DeepJSCC  # noqa: E402
from esgsc.model import PATCH, Student, Teacher, count_params  # noqa: E402
from esgsc.prior import synthetic_prior  # noqa: E402

H, W = 512, 640


def flops(fn):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        fn()
    return fc.get_total_flops()


def latency(fn, device, n=50, warm=10):
    ts = []
    with torch.no_grad():
        for i in range(warm + n):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            if device == "cuda":
                torch.cuda.synchronize()
            if i >= warm:
                ts.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no_latency", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = a.device
    L = (H // PATCH) * (W // PATCH)
    x = torch.rand(1, 3, H, W, device=dev)
    s = torch.tensor([0.0], device=dev)
    r = torch.tensor([96.0], device=dev)
    p = torch.rand(1, L, device=dev)
    c = torch.full((1, L), 96.0, device=dev)
    t = Teacher(pretrained=None).to(dev).eval()
    t.set_resolution(H, W)
    st = Student().to(dev).eval()
    st.set_resolution(H, W)
    dj = DeepJSCC(6).to(dev).eval()
    y = torch.randn(1, L, 320, device=dev)
    film = count_params(t.film_e)
    models = {
        "student_enc": (count_params(st), lambda: st.encode(x, s, r, p, c)),          # ESG-SC encoder
        "teacher_enc": (count_params(t.enc) + film, lambda: t.encode(x, s, r, p, c)),  # ESG-SC teacher encoder
        "swinjscc_enc": (count_params(t.enc), None),                                   # SwinJSCC(-FT) encoder
        "deepjscc_enc": (count_params(dj.enc), lambda: dj.enc(x)),
        "gcs_dec": (count_params(t.dec) + count_params(t.film_d), lambda: t.decode(y, s, r, p, c)),
        "deepjscc_dec": (count_params(dj.dec), lambda: dj.dec(torch.randn(1, 6, H // 4, W // 4, device=dev))),
    }
    out = {"H": H, "W": W, "device": dev, "threads": torch.get_num_threads()}
    if dev == "cuda":
        out["gpu"] = torch.cuda.get_device_name(0)
    for name, (n_par, fn) in models.items():
        row = {"params_M": n_par / 1e6}
        if fn is not None:
            row["gflops"] = flops(fn) / 1e9
            if not a.no_latency:
                row["ms"] = latency(fn, dev)
        out[name] = row
        print(name, json.dumps(row), flush=True)
    out["swinjscc_enc"]["gflops"] = out["teacher_enc"]["gflops"]      # the modulation (21) adds < 0.1 GFLOPs
    rng = np.random.default_rng(0)
    pm = synthetic_prior(H // PATCH, W // PATCH, rng)
    t0 = time.perf_counter()
    for _ in range(100):
        allocate(pm, 0.0, 96, 16)
    out["alloc_ms"] = 1000 * (time.perf_counter() - t0) / 100
    print("alloc_ms", out["alloc_ms"], flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
        print("WROTE", a.out)


if __name__ == "__main__":
    main()
