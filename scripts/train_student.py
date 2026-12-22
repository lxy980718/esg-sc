# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Asymmetric distillation (AD, Sec. III-E) of the lightweight UAV encoder of ESG-SC for one fold.

Stage 1 (--stage 1): the ESG-SC teacher (encoder and GCS decoder) is frozen, and the student encoder learns latents
that the teacher decoder decodes well. The student loss (25) is
    L_S = lam_lat * L_lat + lam_out * L_out + L_a(x_s, x) + lam_v * L_v(x_s, x),
    L_lat (26): prior-weighted MSE between the student and teacher latents on the transmitted entries, normalized by the
                teacher latent power, so that only what the allocation sends is distilled;
    L_out     : prior-weighted MSE (22) between the images decoded from both latents through the same channel noise;
    L_a, L_v  : the prior-weighted MSE (22) and the perceptual loss (23) against the original image.
Stage 2 (--stage 2): a copy of the teacher decoder, used as the GCS decoder, is fine-tuned jointly with the student at a
lower learning rate. The frozen teacher still provides the targets of L_lat and L_out.

Variants: --no_distill trains the encoder from L_a + lam_v L_v through the frozen decoder alone (No distillation in
Table II). --plain removes the prior weighting from L_lat and L_out. --no_thermal_prior trains the w/o STP student and
needs a w/o STP teacher.
"""
import argparse
import copy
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from esgsc.data import TrainCrops  # noqa: E402
from esgsc.model import Student, Teacher, awgn, channel_mask, count_params  # noqa: E402
from train_teacher import conditions, weighted_mse  # noqa: E402
from esgsc.repro import (checkpoint_metadata, file_sha256, initialize_run_args, load_checkpoint,
                           loader_generator, require_thermal_mode, restore_rng_state, seed_run,
                           validate_resume, weight_metadata)  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2])
    ap.add_argument("--init", default=None, help="stage-1 checkpoint to start stage 2 from")
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--lr_dec", type=float, default=2e-5)
    ap.add_argument("--lam_lat", type=float, default=1.0)
    ap.add_argument("--lam_out", type=float, default=1.0)
    ap.add_argument("--lam_a", type=float, default=4.0)
    ap.add_argument("--lam_v", type=float, default=0.02)
    ap.add_argument("--no_distill", action="store_true", help="No distillation: train the encoder from the task loss only")
    ap.add_argument("--plain", action="store_true", help="no prior weighting in the distillation terms")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--vis_sub", type=int, default=16, help="images of the batch used for the perceptual loss")
    ap.add_argument("--amp", default="none", choices=["none", "bf16"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save_every", type=int, default=2000)
    ap.add_argument("--no_thermal_prior", action="store_true",
                    help="w/o STP: requires a w/o STP teacher, zero prior and uniform allocation")
    a = ap.parse_args()
    initialize_run_args(a)
    a.teacher_sha256 = file_sha256(a.teacher)
    if a.init:
        a.init_sha256 = file_sha256(a.init)
    if a.iters <= 0 or a.batch <= 0 or (a.stage == 2 and not a.init):
        raise ValueError("iters and batch must be positive, and stage 2 requires --init")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed_run(a.seed)
    os.makedirs(a.out, exist_ok=True)
    ck = os.path.join(a.out, "last.pt")
    resume = load_checkpoint(ck) if os.path.exists(ck) else None
    start = validate_resume(resume, a) if resume is not None else 0

    teacher_state = load_checkpoint(a.teacher)
    require_thermal_mode(teacher_state, a.no_thermal_prior, "Teacher")
    teacher = Teacher(pretrained=None).cuda()
    teacher.load_state_dict(teacher_state["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = Student().cuda()
    dec = teacher
    if a.init:
        s = load_checkpoint(a.init)
        require_thermal_mode(s, a.no_thermal_prior, "Student initialization")
        student.load_state_dict(s["student"])
    if a.stage == 2:
        dec = copy.deepcopy(teacher)
        for n, p in dec.named_parameters():
            p.requires_grad_(n.startswith("dec.") or n.startswith("film_d"))
        dec.train()
    groups = [{"params": list(student.parameters()), "lr": a.lr}]
    if a.stage == 2:
        groups.append({"params": [p for p in dec.parameters() if p.requires_grad], "lr": a.lr_dec})
    opt = torch.optim.AdamW(groups, weight_decay=0)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, i / a.iters))))
    if resume is not None:
        s = resume
        student.load_state_dict(s["student"])
        if a.stage == 2:
            dec.load_state_dict(s["decoder"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
    with open(os.path.join(a.out, "args.json.tmp"), "w") as fo:
        json.dump(vars(a), fo, indent=1)
    os.replace(os.path.join(a.out, "args.json.tmp"), os.path.join(a.out, "args.json"))
    if start >= a.iters:
        print("[student] checkpoint already completed the requested run", flush=True)
        return
    vis = None
    if a.lam_v > 0:
        from esgsc.vision import QwenVision, vision_loss
        vis = QwenVision()
    print(f"[student] fold {a.fold} stage {a.stage} params {count_params(student) / 1e6:.2f}M "
          f"(teacher encoder {count_params(teacher.enc) / 1e6:.2f}M) start {start}", flush=True)
    ds = TrainCrops(a.fold, (a.iters - start) * a.batch, seed=a.dataset_seed,
                    sample_offset=start * a.batch)
    generator = loader_generator(a.seed)
    if resume is not None:
        generator.set_state(resume["loader_rng_state"])
    dl = DataLoader(ds, a.batch, shuffle=False, num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=a.workers > 0, generator=generator)
    student.train()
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
        pf = pa.flatten(1)
        m = channel_mask(ct)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp == "bf16"):
            with torch.no_grad():
                y_t = teacher.encode(x, st, cb, pf, ct)
                noise = torch.randn_like(y_t)
                rx_t, _ = awgn(y_t, m, st, noise)
                x_t = teacher.decode(rx_t, st, cb, pf, ct).float().clamp(0, 1)
            y_s = student.encode(x, st, cb, pf, ct)
            rx_s, _ = awgn(y_s, m, st, noise)                  # same channel noise as the teacher path
            x_s = dec.decode(rx_s, st, cb, pf, ct)
        y_s, y_t, x_s = y_s.float(), y_t.float(), x_s.float().clamp(0, 1)
        wl = (1 + (0 if a.plain else a.lam_a) * pf)[:, :, None] * m
        l_lat = ((y_s - y_t) ** 2 * wl).sum() / ((y_t ** 2) * wl).sum().clamp_min(1e-8)    # (26)
        l_out = weighted_mse(x_s, x_t, pa, 0 if a.plain else a.lam_a)
        l_task = weighted_mse(x_s, x, pa, a.lam_a)                                          # (22)
        lv = torch.zeros(())
        if vis is not None:
            n = min(a.vis_sub, x_s.shape[0])
            lv = vision_loss(vis, x_s[:n], x[:n], pa[:n], a.lam_a)                          # (23)
        loss = l_task + a.lam_v * lv
        if not a.no_distill:
            loss = loss + a.lam_lat * l_lat + a.lam_out * l_out                             # (25)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            psnr = (10 * torch.log10(1 / ((x_s - x) ** 2).mean(dim=(1, 2, 3)))).mean().item()
            psnr_t = (10 * torch.log10(1 / ((x_t - x) ** 2).mean(dim=(1, 2, 3)))).mean().item()
        log.append((l_lat.item(), l_out.item(), l_task.item(), lv.item(), psnr, psnr_t))
        if (it + 1) % 50 == 0:
            mm = np.mean(log, axis=0)
            print(f"[it {it + 1}/{a.iters}] lat {mm[0]:.4f} out {mm[1]:.5f} task {mm[2]:.5f} vis {mm[3]:.4f} "
                  f"psnr {mm[4]:.2f} (teacher {mm[5]:.2f}) lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
            log = []
        if (it + 1) % a.save_every == 0 or it + 1 == a.iters:
            s = {"student": student.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "it": it}
            s.update(checkpoint_metadata(a, it + 1, generator))
            if a.stage == 2:
                s["decoder"] = dec.state_dict()
            torch.save(s, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            if (it + 1) % 10000 == 0 or it + 1 == a.iters:
                keep = {"student": student.state_dict(), "it": it, **weight_metadata(a)}
                if a.stage == 2:
                    keep["decoder"] = dec.state_dict()
                torch.save(keep, os.path.join(a.out, f"model_{it + 1}.pt"))
        if it + 1 >= a.iters:
            break
    print("[student] done", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
