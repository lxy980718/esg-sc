# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Train the ESG-SC teacher for one fold (Sec. III-D and the teacher loss (24) of Sec. III-E).

The teacher is the official SwinJSCC-base codec with nested latent channels, the prior-guided allocation and the
modulation (21) (esgsc.model.Teacher). Its loss (24) is the prior-weighted MSE (22) plus lam_v times the perceptual
loss (23) of the frozen Qwen2.5-VL vision encoder. Training samples (Sec. III-D-1 and IV-A): SNR uniform in [-12, 15] dB,
one of eight average rates cbar from 16 to 192, and an allocation drawn from the mixture (20) with kappa ~ U(0, 24)
(probability 0.6), three-level ROI pattern (0.1), uniform (0.1) or random (0.2).

--no_thermal_prior trains the w/o STP variant of Fig. 6(a): zero prior, uniform allocation and lam_a = 0.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esgsc.alloc import allocate, three_level, uniform, random_allocation  # noqa: E402
from esgsc.data import TrainCrops  # noqa: E402
from esgsc.model import Teacher, count_params  # noqa: E402
from esgsc.repro import (checkpoint_metadata, file_sha256, initialize_run_args, load_checkpoint,
                           loader_generator, require_thermal_mode, restore_rng_state, seed_run,
                           validate_resume, weight_metadata)  # noqa: E402

CBARS = (16, 24, 32, 48, 64, 96, 128, 192)   # average channels per patch; CBR = cbar / 1536


def sample_alloc(a, snr, cbar, rng):
    """Allocation mixture of Sec. III-D-1, so that the latent learns a fixed channel order and follows the prior."""
    u = rng.random()
    if u < 0.6:
        return allocate(a, snr, cbar, kappa=rng.uniform(0, 24))
    if u < 0.7:
        return three_level(a, cbar, tau=rng.uniform(0.2, 0.8))
    if u < 0.8:
        return uniform(*a.shape, cbar)
    return random_allocation(a.shape, cbar, rng)


def conditions(a, rng, B, no_thermal_prior=False):
    """Per-sample SNR, average rate cbar and allocation c."""
    snr = rng.uniform(-12, 15, size=B)
    cbar = rng.choice(CBARS, size=B)
    if no_thermal_prior:
        c = np.stack([uniform(*a[i].shape, cbar[i]) for i in range(B)])
    else:
        c = np.stack([sample_alloc(a[i], snr[i], cbar[i], rng) for i in range(B)])
    return snr, cbar, c


def weighted_mse(rec, x, a, lam_a):
    """Prior-weighted MSE L_a of (22): pixel weights 1 + lam_a * a, the prior upsampled to pixels."""
    w = 1 + lam_a * F.interpolate(a[:, None], scale_factor=16, mode="nearest")
    return ((rec - x) ** 2 * w).sum() / (w.sum() * 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam_a", type=float, default=4.0)
    ap.add_argument("--lam_v", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--vis_sub", type=int, default=16, help="images of the batch used for the perceptual loss")
    ap.add_argument("--amp", default="none", choices=["none", "bf16"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=2000)
    ap.add_argument("--no_thermal_prior", action="store_true",
                    help="w/o STP: zero prior, uniform allocation and unweighted losses")
    ap.add_argument("--init", default=None, help="explicit teacher weight initialization in a fresh output directory")
    a = ap.parse_args()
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
    model = Teacher(pretrained=None).cuda() if a.init else Teacher().cuda()
    if a.init:
        initial = load_checkpoint(a.init)
        require_thermal_mode(initial, a.no_thermal_prior, "Teacher initialization")
        model.load_state_dict(initial["model"])
    film = [p for n, p in model.named_parameters() if n.startswith("film")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("film")]
    opt = torch.optim.AdamW([{"params": rest, "lr": a.lr}, {"params": film, "lr": 10 * a.lr}], weight_decay=0)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, i / a.iters))))
    if resume is not None:
        s = resume
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
    with open(os.path.join(a.out, "args.json.tmp"), "w") as fo:
        json.dump(vars(a), fo, indent=1)
    os.replace(os.path.join(a.out, "args.json.tmp"), os.path.join(a.out, "args.json"))
    if start >= a.iters:
        print("[teacher] checkpoint already completed the requested run", flush=True)
        return
    vis = None
    if a.lam_v > 0:
        from esgsc.vision import QwenVision, vision_loss
        vis = QwenVision()
    print(f"[teacher] fold {a.fold} params {count_params(model) / 1e6:.2f}M start {start}", flush=True)
    ds = TrainCrops(a.fold, (a.iters - start) * a.batch, seed=a.dataset_seed,
                    sample_offset=start * a.batch)
    print(f"[data] aligned {len(ds.aligned)} raw {len(ds.raw)} div2k {len(ds.div2k)} probs {ds.p.round(3).tolist()}", flush=True)
    generator = loader_generator(a.seed)
    if resume is not None:
        generator.set_state(resume["loader_rng_state"])
    dl = DataLoader(ds, a.batch, shuffle=False, num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=a.workers > 0, generator=generator)
    model.train()
    if resume is not None:
        restore_rng_state(resume["rng_state"])
    t0, log = time.time(), []
    for k, (x, pa, src) in enumerate(dl):
        it = start + k
        rng = np.random.default_rng((a.seed, it))
        if a.no_thermal_prior:
            pa = torch.zeros_like(pa)
        snr, cbar, c = conditions(pa.numpy(), rng, x.shape[0], a.no_thermal_prior)
        x, pa = x.cuda(non_blocking=True), pa.cuda(non_blocking=True)
        st = torch.tensor(snr, dtype=torch.float32, device="cuda")
        cb = torch.tensor(cbar, dtype=torch.float32, device="cuda")
        ct = torch.from_numpy(c).cuda().flatten(1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp == "bf16"):
            rec, _, _, _ = model(x, st, cb, pa.flatten(1), ct)
        rec = rec.float().clamp(0, 1)
        lm = weighted_mse(rec, x, pa, a.lam_a)                      # (22)
        loss = lm
        lv = torch.zeros(())
        if vis is not None:
            n = min(a.vis_sub, rec.shape[0])
            lv = vision_loss(vis, rec[:n], x[:n], pa[:n], a.lam_a)  # (23)
            loss = loss + a.lam_v * lv                              # (24)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            psnr = (10 * torch.log10(1 / ((rec - x) ** 2).mean(dim=(1, 2, 3)))).mean().item()
        log.append((lm.item(), lv.item(), psnr))
        if (it + 1) % 50 == 0:
            m = np.mean(log, axis=0)
            print(f"[it {it + 1}/{a.iters}] wmse {m[0]:.5f} vis {m[1]:.4f} psnr {m[2]:.2f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
            log = []
        if (it + 1) % a.save_every == 0 or it + 1 == a.iters:
            s = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "it": it}
            s.update(checkpoint_metadata(a, it + 1, generator))
            torch.save(s, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            if (it + 1) % 10000 == 0 or it + 1 == a.iters:
                torch.save({"model": model.state_dict(), "it": it, **weight_metadata(a)},
                           os.path.join(a.out, f"model_{it + 1}.pt"))
            if it + 1 == a.iters:
                torch.save({"model": model.state_dict(), "it": it, **weight_metadata(a)},
                           os.path.join(a.out, "model_final.pt"))
        if it + 1 >= a.iters:
            break
    print("[teacher] done", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
