# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Evaluation protocol shared by every codec (Sec. IV-A): noise seeds, the conditioning SNR, prior shifts and the
thermal ROI. No model imports."""
import hashlib
import json
import math
import zlib

import numpy as np

OFFICIAL_CLIP_DB = (1.0, 13.0)       # training SNR range of the official SwinJSCC model
THERMAL_ROI_C = 200.0                # thermal ROI: raw temperature >= 200 C


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def object_hash(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def array_hash(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256(canonical_json({'shape': list(a.shape), 'dtype': a.dtype.str}).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def condition_snr(codec, true_snr, offset=0):
    """SNR used by both ends for the allocation (20) and the conditioning (21) (Sec. IV-D-1 offsets it by -3, 0, +3 dB).

    The channel noise always uses the true SNR. Only the pretrained official SwinJSCC clips its conditioning SNR to its
    training range of 1 to 13 dB; the fine-tuned models condition on the true SNR. DeepJSCC has no SNR input.
    """
    if codec == 'deepjscc':
        if offset != 0:
            raise ValueError('DeepJSCC has no SNR conditioner; offset must be zero')
        return None
    s = float(true_snr) + float(offset)
    if not math.isfinite(s):
        raise ValueError('Non-finite SNR')
    if codec == 'official':
        return min(max(s, OFFICIAL_CLIP_DB[0]), OFFICIAL_CLIP_DB[1])
    return s


def noise_seed(frame, snr, cbar, index=0):
    """Seed of the channel noise of one frame and operating point: CRC32 of 'frame|snr|cbar'.

    The same standardized noise is used by every codec, conditioning offset and prior shift (paired comparisons).
    Index n > 0 gives further noise realizations.
    """
    if index < 0:
        raise ValueError('noise_seed index must be non-negative')
    token = f'{frame}|{snr}|{float(cbar)}'
    if index:
        token += f'|noise={index}'
    return zlib.crc32(token.encode())


def fading_seed(frame, snr, cbar, channel):
    """Seed of the per-symbol fading of Sec. IV-D-2, independent of the noise seed and equal for all codecs."""
    return zlib.crc32(f'{frame}|{snr}|{float(cbar)}|fading={channel}'.encode())


def shift_prior(a_map, dx, dy):
    """Shift the prior by whole latent patches (positive dx right, positive dy down) with zero filling (Sec. IV-D-1).

    The same shifted prior is used at the UAV and at the GCS, which models a misregistration between the two cameras.
    """
    a = np.asarray(a_map, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError('Prior must be two dimensional')
    if not isinstance(dx, int) or not isinstance(dy, int):
        raise ValueError('Prior shifts must be integer latent patches')
    h, w = a.shape
    out = np.zeros_like(a)
    if abs(dx) >= w or abs(dy) >= h:
        return out
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    out[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] = a[sy0:sy1, sx0:sx1]
    return out


def thermal_roi(temperature):
    """Thermal ROI of Sec. IV-A: pixels whose raw radiometric temperature reaches 200 C (independent of the prior)."""
    t = np.asarray(temperature)
    if t.ndim != 2:
        raise ValueError('Temperature must be a 2-D Celsius field')
    finite = np.isfinite(t)
    return finite & (t >= THERMAL_ROI_C), finite


def checkpoint_no_prior(payload):
    """True for a w/o STP checkpoint (zero thermal conditioning, uniform allocation, lam_a = 0)."""
    args = payload.get('args') or {}
    if not isinstance(args, dict):
        args = vars(args)
    flag = args.get('no_thermal_prior', False)
    if not isinstance(flag, bool):
        raise ValueError('checkpoint args.no_thermal_prior must be boolean')
    return flag
