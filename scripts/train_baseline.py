# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Train the baseline implicit codecs of Sec. IV-A on the same data and SNR range as ESG-SC (one fold).

  --kind swinjscc_ft : SwinJSCC-FT, the official SwinJSCC-base (w/ SA&RA) fine-tuned with its own content-adaptive rate
                       mask and the MSE loss, one SNR in [-12, 15] dB and one rate per batch;
  --kind deepjscc    : DeepJSCC at a fixed CBR c / 96 (c = 6 gives CBR 1/16), MSE loss, a random SNR per sample and
                       no SNR input.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esgsc.data import TrainCrops  # noqa: E402
from esgsc.repro import (checkpoint_metadata, file_sha256, initialize_run_args, load_checkpoint,
                           loader_generator, restore_rng_state, seed_run, validate_resume,
                           weight_metadata)  # noqa: E402

CBARS = (16, 24, 32, 48, 64, 96, 128, 192)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["swinjscc_ft", "deepjscc"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--c", type=int, default=3, help="DeepJSCC output channels (CBR = c / 96)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", default="none", choices=["none", "bf16"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--init", default=None, help="explicit weight initialization in a fresh output directory")
    a = ap.parse_args()
    if a.kind == "deepjscc" and a.lr == 1e-4:
        a.lr = 1e-3
    initialize_run_args(a)
    if a.init:
        a.init_sha256 = file_sha256(a.init)
    if a.iters <= 0 or a.batch <= 0:
        raise ValueError("iters and batch must be positive")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed_run(a.seed)
    os.makedirs(a.out, exist_ok=True)
    ck = os.path.join(a.out, "last.pt")
    resume = load_checkpoint(ck) if os.path.exists(ck) else None
    start = validate_resume(resume, a) if resume is not None else 0
    if a.kind == "swinjscc_ft":
        from esgsc import swinjscc as J
        net = J.load()
        net.train()
    else:
        from esgsc.deepjscc import DeepJSCC
        net = DeepJSCC(a.c).cuda()
    if a.init:
        net.load_state_dict(load_checkpoint(a.init)["model"])
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, i / a.iters))))
    if resume is not None:
        s = resume
        net.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
    with open(os.path.join(a.out, "args.json.tmp"), "w") as fo:
        json.dump(vars(a), fo, indent=1)
    os.replace(os.path.join(a.out, "args.json.tmp"), os.path.join(a.out, "args.json"))
    if start >= a.iters:
        print("[baseline] checkpoint already completed the requested run", flush=True)
        return
    ds = TrainCrops(a.fold, (a.iters - start) * a.batch, seed=a.dataset_seed,
                    sample_offset=start * a.batch)
    generator = loader_generator(a.seed)
    if resume is not None:
        generator.set_state(resume["loader_rng_state"])
    dl = DataLoader(ds, a.batch, shuffle=False, num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=a.workers > 0, generator=generator)
    if resume is not None:
        restore_rng_state(resume["rng_state"])
    t0, log = time.time(), []
    for k, (x, _, _) in enumerate(dl):
        it = start + k
        rng = np.random.default_rng((a.seed, it))
        x = x.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp == "bf16"):
            if a.kind == "swinjscc_ft":
                snr = int(round(rng.uniform(-12, 15)))       # one SNR and rate per batch (official training style)
                rec, _, _, _, _ = net(x, snr, int(rng.choice(CBARS)))
            else:
                snr = torch.tensor(rng.uniform(-12, 15, size=x.shape[0]), dtype=torch.float32, device="cuda")
                rec = net(x, snr)
        rec = rec.float().clamp(0, 1)
        loss = ((rec - x) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        log.append(10 * math.log10(1 / max(loss.item(), 1e-12)))
        if (it + 1) % 50 == 0:
            print(f"[it {it + 1}/{a.iters}] psnr {np.mean(log):.2f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
            log = []
        if (it + 1) % 2000 == 0 or it + 1 == a.iters:
            s = {"model": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "it": it}
            s.update(checkpoint_metadata(a, it + 1, generator))
            torch.save(s, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            if it + 1 == a.iters:
                torch.save({"model": net.state_dict(), "it": it, **weight_metadata(a)},
                           os.path.join(a.out, "model_final.pt"))
        if it + 1 >= a.iters:
            break
    print("[baseline] done", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
