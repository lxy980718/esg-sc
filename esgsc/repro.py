# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Checkpoint metadata and exact continuation of a training run (Python, NumPy and Torch RNG states, loader generator,
next iteration and global sample index). A resumed run must keep every training argument except out, workers and
save_every."""
import hashlib
import random

import numpy as np
import torch

from esgsc.alloc import ALLOCATION_VERSION

REPRO_VERSION = "global_sample_rng"
_RUNTIME_ARGS = {"out", "workers", "save_every"}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_checkpoint(path):
    # Only checkpoints written by the training scripts of this repository are loaded here.
    return torch.load(path, map_location="cpu", weights_only=False)


def thermal_mode(checkpoint):
    return bool(checkpoint.get("args", {}).get("no_thermal_prior", False))


def require_thermal_mode(checkpoint, no_thermal_prior, role):
    if thermal_mode(checkpoint) != bool(no_thermal_prior):
        raise ValueError(f"{role} checkpoint thermal mode does not match --no_thermal_prior")
    if no_thermal_prior and "no_thermal_prior" not in checkpoint.get("args", {}):
        raise ValueError(f"{role} checkpoint does not explicitly identify a w/o STP run")


def initialize_run_args(args):
    args.dataset_seed = args.seed * 1000003
    args.allocation_version = ALLOCATION_VERSION
    args.repro_version = REPRO_VERSION
    if getattr(args, "no_thermal_prior", False):
        args.lam_a = 0.0


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def loader_generator(seed):
    # Worker initialization must not consume the model/noise global Torch RNG.
    return torch.Generator().manual_seed(seed)


def capture_rng_state():
    np_state = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": (np_state[0], np_state[1].tolist(), np_state[2], np_state[3], np_state[4]),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng_state(state):
    random.setstate(state["python"])
    np_state = state["numpy"]
    np.random.set_state((np_state[0], np.asarray(np_state[1], dtype=np.uint32), *np_state[2:]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_states = state["torch_cuda"]
    if cuda_states:
        if not torch.cuda.is_available() or len(cuda_states) != torch.cuda.device_count():
            raise ValueError("Exact resume requires the same number of visible CUDA devices")
        torch.cuda.set_rng_state_all(cuda_states)


def checkpoint_metadata(args, next_iteration, generator):
    return {"args": dict(vars(args)), "repro_version": REPRO_VERSION,
            "allocation_version": ALLOCATION_VERSION, "next_iteration": int(next_iteration),
            "next_sample_index": int(next_iteration * args.batch),
            "rng_state": capture_rng_state(), "loader_rng_state": generator.get_state()}


def weight_metadata(args):
    return {"args": dict(vars(args)), "repro_version": REPRO_VERSION,
            "allocation_version": ALLOCATION_VERSION}


def validate_resume(checkpoint, args):
    required = {"args", "rng_state", "loader_rng_state", "next_iteration", "next_sample_index", "it"}
    if not required.issubset(checkpoint) or checkpoint.get("repro_version") != REPRO_VERSION:
        raise ValueError("This checkpoint cannot resume exactly. Use a new output directory and --init.")
    old = {k: v for k, v in checkpoint["args"].items() if k not in _RUNTIME_ARGS}
    new = {k: v for k, v in vars(args).items() if k not in _RUNTIME_ARGS}
    differences = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
    if differences:
        raise ValueError("Resume arguments differ from the saved run: " + ", ".join(differences))
    next_iteration = int(checkpoint["next_iteration"])
    if next_iteration != int(checkpoint["it"]) + 1 or checkpoint["next_sample_index"] != next_iteration * args.batch:
        raise ValueError("Checkpoint iteration and global sample index are inconsistent")
    return next_iteration
