# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Rate-controlled WebP coding of the RGB frame for the Digital baseline (Sec. IV-A), as in the companion RSD paper.

The decoded image is resized back to the frame size before it reaches the MLLM, so every scheme presents the same
number of visual tokens.
"""
import io

from PIL import Image

RES_LADDER = ((640, 512), (480, 384), (320, 256), (240, 192), (160, 128), (112, 90), (80, 64))


def encode(img, quality, fmt="WEBP"):
    buf = io.BytesIO()
    if fmt == "WEBP":
        img.save(buf, format="WEBP", quality=int(quality), method=4)
    else:
        img.save(buf, format="JPEG", quality=int(quality), optimize=True)
    return buf.getvalue()


def decode(b, size=(640, 512)):
    im = Image.open(io.BytesIO(b)).convert("RGB")
    return im if im.size == size else im.resize(size, Image.BICUBIC)


def fit_budget(img, max_bytes, res=None, fmt="WEBP", q_min=0):
    """Highest quality (binary search) that fits max_bytes at resolution res (w, h). Returns (bytes, q) or None."""
    if max_bytes <= 0:
        return None
    im = img if res is None or img.size == tuple(res) else img.resize(tuple(res), Image.LANCZOS)
    lo, hi, best = q_min, 100, None
    b = encode(im, lo, fmt)
    if len(b) > max_bytes:
        return None
    best = (b, lo)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        b = encode(im, mid, fmt)
        if len(b) <= max_bytes:
            best, lo = (b, mid), mid
        else:
            hi = mid - 1
    return best


def code_image(img, max_bytes, res_policy="auto", fmt="WEBP"):
    """res_policy: a fixed (w, h), or 'auto' = largest ladder resolution whose best fitting quality is >= 30, else the
    resolution with the highest fitting quality. Returns (coded bytes, (w, h), q) or None."""
    if res_policy == "auto":
        cands = []
        for r in RES_LADDER:
            f = fit_budget(img, max_bytes, r, fmt)
            if f is not None:
                cands.append((r, f))
                if f[1] >= 30:
                    break
        if not cands:
            return None
        good = [c for c in cands if c[1][1] >= 30]
        r, (b, q) = good[0] if good else max(cands, key=lambda c: c[1][1])
    else:
        f = fit_budget(img, max_bytes, res_policy, fmt)
        if f is None:
            return None
        r, (b, q) = tuple(res_policy), f
    return b, r, q
