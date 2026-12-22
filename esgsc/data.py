# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Training data (Sec. IV-A): 256x256 crops with a prior map on the 16x16 latent grid.

Sources (the burn unit of the evaluation fold is never used for training):
  'aligned' (probability 0.5): corrected-FOV RGB frames (640x512) of the training fold, prior from their RSD;
  'raw'     (0.25): raw RGB frames of the training fold (pre-downscaled by scripts/prepare_data.py), random prior;
  'div2k'   (0.25): DIV2K training images, random prior.
Every sample i draws from its own generator default_rng((seed, sample_offset + i)), so a resumed run continues the same
sequence of crops.
"""
import glob
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from esgsc.paths import data_dir, div2k_dir, flame3_dir, fold_frames
from esgsc.prior import synthetic_prior

CROP = 256
G = CROP // 16


def _to_tensor(img):
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.).permute(2, 0, 1).contiguous()


class TrainCrops(Dataset):
    def __init__(self, fold, n_items, probs=(0.5, 0.25, 0.25), seed=0, sample_offset=0):
        if n_items < 0 or int(n_items) != n_items or sample_offset < 0 or int(sample_offset) != sample_offset:
            raise ValueError("Sample count and global sample offset must be nonnegative integers")
        train, _ = fold_frames(fold)
        root = flame3_dir()
        pri = np.load(os.path.join(data_dir(), "priors.npz"))
        self.aligned = []
        for e in train:
            im = Image.open(os.path.join(root, e["rgb"])).convert("RGB")
            if im.size != (640, 512):
                im = im.resize((640, 512), Image.LANCZOS)
            self.aligned.append((np.asarray(im), pri[e["key"]]))
        raw_dir = os.path.join(data_dir(), "raw_ds")
        self.raw = [os.path.join(raw_dir, e["key"].replace("/", "__") + ".jpg") for e in train]
        self.raw = [p for p in self.raw if os.path.exists(p)]
        self.div2k = sorted(glob.glob(os.path.join(div2k_dir(), "DIV2K_train_HR", "*.png")))
        p = np.array(probs, float)
        if not self.raw:
            p[1] = 0
        if not self.div2k:
            p[2] = 0
        self.p = p / p.sum()
        self.n = n_items
        self.seed = seed
        self.sample_offset = int(sample_offset)

    def __len__(self):
        return self.n

    def _crop_scaled(self, path, rng, smin, smax):
        im = Image.open(path).convert("RGB")
        s = rng.uniform(smin, smax)
        w, h = im.size
        w2, h2 = max(CROP, int(w * s)), max(CROP, int(h * s))
        if (w2, h2) != (w, h):
            im = im.resize((w2, h2), Image.BICUBIC)
        x0, y0 = rng.integers(0, w2 - CROP + 1), rng.integers(0, h2 - CROP + 1)
        return np.asarray(im.crop((x0, y0, x0 + CROP, y0 + CROP)))

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.sample_offset + i))
        src = rng.choice(3, p=self.p)
        if src == 0:
            img, a = self.aligned[rng.integers(len(self.aligned))]
            r, c = 16 * rng.integers(0, (512 - CROP) // 16 + 1), 16 * rng.integers(0, (640 - CROP) // 16 + 1)
            img = img[r:r + CROP, c:c + CROP]
            a = a[r // 16:r // 16 + G, c // 16:c // 16 + G]
        elif src == 1:
            img = self._crop_scaled(self.raw[rng.integers(len(self.raw))], rng, 0.35, 0.7)
            a = synthetic_prior(G, G, rng)
        else:
            img = self._crop_scaled(self.div2k[rng.integers(len(self.div2k))], rng, 0.5, 1.0)
            a = synthetic_prior(G, G, rng)
        if rng.random() < 0.5:
            img, a = img[:, ::-1], a[:, ::-1]
        return _to_tensor(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)), int(src)
