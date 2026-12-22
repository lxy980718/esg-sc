# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Locations of the data, of the official SwinJSCC code and of its pretrained checkpoint (environment variables).

FLAME3_DIR     FLAME 3 Sycan Marsh CV subset (folders "Fire" and "No Fire")
WFVQA_DIR      WildFireVQA question files (*vqa_response_<unit>_*.json)
ESG_DATA       working data directory (index.json, priors.npz, raw_ds/), default ./data
ESG_DIV2K      DIV2K root (DIV2K_train_HR/*.png), default $ESG_DATA/DIV2K
SWINJSCC_DIR   clone of the official SwinJSCC repository, default ./third_party/SwinJSCC
SWINJSCC_CKPT  official SwinJSCC_w/_SAandRA checkpoint (HR images, AWGN, PSNR), default ./checkpoints/...
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shim")


def data_dir():
    return os.environ.get("ESG_DATA", os.path.join(ROOT, "data"))


def flame3_dir():
    return os.environ["FLAME3_DIR"]


def wfvqa_dir():
    return os.environ["WFVQA_DIR"]


def div2k_dir():
    return os.environ.get("ESG_DIV2K", os.path.join(data_dir(), "DIV2K"))


def swinjscc_dir():
    return os.environ.get("SWINJSCC_DIR", os.path.join(ROOT, "third_party", "SwinJSCC"))


def swinjscc_ckpt():
    return os.environ.get("SWINJSCC_CKPT", os.path.join(ROOT, "checkpoints",
                                                        "SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model"))


def add_swinjscc_to_path():
    """Make `net.*` of the official SwinJSCC code importable; the timm stand-in in shim/ comes first."""
    import sys
    for p in (swinjscc_dir(), SHIM):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_index():
    """Frame records built by scripts/build_index.py."""
    with open(os.path.join(data_dir(), "index.json")) as f:
        return json.load(f)


def fold_frames(fold):
    """(train, test) frame records of a fold: the frames of one burn unit are tested with the models trained on the
    other one (Sec. IV-A)."""
    from esgsc.rsd.data import fold_split
    return fold_split(load_index(), fold)
