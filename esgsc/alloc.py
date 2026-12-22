# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Prior-Guided Allocation (PGA, Sec. III-C): the allocator Pi assigns the 2k real latent entries to the N patches.

allocate      weighted reverse water-filling (20) of Proposition 1 with w_i = w0 + a_i, followed by the deterministic
              integer rounding of Sec. III-C-3 (bisection on the shift nu, floor, largest fractional parts first, ties
              by the raster index, saturated patches skipped), so that (2) and (3) hold exactly
uniform       uniform allocation with the same budget (the reference allocation of Fig. 6(b) and Fig. 7(b))
three_level   three-level ROI pattern in the style of ROI-guided JSCC (training mixture of Sec. III-D-1)
random_allocation  random pattern of the training mixture
All modes return integers in [c_min, C] that sum to 2k = cbar * N.
"""
import math
import numbers

import numpy as np

ALLOCATION_VERSION = "bounded_integer"


def budget_real(shape, cbar, c_min=8, c_max=320):
    """Return 2k of (2), rejecting infeasible, fractional, or odd real-entry budgets."""
    if len(shape) != 2 or any(not isinstance(v, numbers.Integral) or v <= 0 for v in shape):
        raise ValueError("The allocation grid must have two positive integer dimensions")
    if any(not isinstance(v, numbers.Integral) for v in (c_min, c_max)) or not 0 <= c_min <= c_max:
        raise ValueError("Allocation bounds must be integers with 0 <= c_min <= c_max")
    n = int(np.prod(shape))
    requested = float(cbar) * n
    if not math.isfinite(requested) or requested < c_min * n or requested > c_max * n:
        raise ValueError("Requested budget is outside the feasible allocation bounds")
    total = int(round(requested))
    if not math.isclose(requested, total, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("The real-entry budget must be an integer")
    if total % 2:
        raise ValueError("The real-entry budget must equal 2k for an integer complex-symbol budget")
    return total


def _prior(a):
    a = np.asarray(a, np.float64)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("The prior must be a finite nonempty two-dimensional array in [0, 1]")
    return a


def bounded_integer(scores, total, c_min=8, c_max=320):
    """Clip-and-shift projection onto (2)-(3) (60 bisection steps on the shift), then deterministic integer rounding
    (Sec. III-C-3): floor, add the remaining entries in descending order of the fractional parts, ties by raster index."""
    scores = np.asarray(scores, np.float64)
    if scores.ndim != 2 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Allocation scores must be finite and two-dimensional")
    if not isinstance(total, numbers.Integral):
        raise ValueError("The total must be an integer")
    if budget_real(scores.shape, int(total) / scores.size, c_min, c_max) != total:
        raise ValueError("Invalid allocation total")
    if total == c_min * scores.size:
        return np.full(scores.shape, c_min, np.int64)
    if total == c_max * scores.size:
        return np.full(scores.shape, c_max, np.int64)
    lo, hi = -float(c_max) - abs(scores).max(), float(c_max) + abs(scores).max()
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if np.clip(scores + mid, c_min, c_max).sum() < total:
            lo = mid
        else:
            hi = mid
    continuous = np.clip(scores + hi, c_min, c_max)
    ci = np.floor(continuous).astype(np.int64)
    flat = ci.ravel()
    rem = int(total) - int(flat.sum())
    fractions = (continuous - ci).ravel()
    if rem > 0:
        order = np.lexsort((np.arange(scores.size), -fractions))
        eligible = order[flat[order] < c_max]
        if rem > len(eligible):
            raise RuntimeError("Integer allocation repair exceeds the available capacity")
        flat[eligible[:rem]] += 1
    elif rem < 0:
        order = np.lexsort((np.arange(scores.size), fractions))
        eligible = order[flat[order] > c_min]
        if -rem > len(eligible):
            raise RuntimeError("Integer allocation repair exceeds the available capacity")
        flat[eligible[:-rem]] -= 1
    if int(flat.sum()) != total or np.any((flat < c_min) | (flat > c_max)):
        raise RuntimeError("The bounded integer allocation invariant failed")
    return ci


def spread(snr_db, kappa):
    """kappa / ln(1 + gamma) of (20), with gamma the linear SNR."""
    if not math.isfinite(float(snr_db)) or not math.isfinite(float(kappa)) or kappa < 0:
        raise ValueError("SNR and nonnegative kappa must be finite")
    try:
        denominator = math.log1p(10 ** (snr_db / 10.0))
    except OverflowError as exc:
        raise ValueError("SNR is outside the supported numerical range") from exc
    if denominator <= 0:
        raise ValueError("SNR is outside the supported numerical range")
    return kappa / denominator


def allocate(a, snr_db, cbar, kappa, c_min=8, c_max=320, eps=0.1):
    """Weighted reverse water-filling (20): c_i = [cbar + kappa / ln(1 + gamma) (ln w_i - mean ln w) + nu] clipped to
    [c_min, C], with w_i = w0 + a_i (eps = w0 = 0.1), followed by the integer rounding. kappa = 0 gives the uniform
    allocation."""
    a = _prior(a)
    total = budget_real(a.shape, cbar, c_min, c_max)
    if not math.isfinite(float(eps)) or eps <= 0:
        raise ValueError("eps must be positive and finite")
    width = spread(snr_db, kappa)
    lnw = np.log(eps + a)
    base = cbar + width * (lnw - lnw.mean()) if kappa > 0 else np.full(a.shape, float(cbar))
    return bounded_integer(base, total, c_min, c_max)


def uniform(h, w, cbar, c_min=8, c_max=320):
    """Uniform feasible allocation, with raster-order remainder placement."""
    total = budget_real((h, w), cbar, c_min, c_max)
    n = h * w
    c = np.full(n, total // n, np.int64)
    c[:total - int(c.sum())] += 1
    return c.reshape(h, w)


def three_level(a, cbar, tau=0.5, c_min=8, c_max=320, thr=(0.5, 0.15)):
    """Three-level target shares (1 + eta tau) cbar, cbar, (1 - tau) cbar on the ROI (a >= 0.5), its neighborhood
    (0.15 <= a < 0.5) and the background, projected onto the same bounded budget."""
    a = _prior(a)
    total = budget_real(a.shape, cbar, c_min, c_max)
    if not math.isfinite(float(tau)) or not 0 <= tau <= 1:
        raise ValueError("tau must be in [0, 1]")
    if len(thr) != 2 or not 0 <= thr[1] <= thr[0] <= 1:
        raise ValueError("Three-level thresholds must satisfy 0 <= low <= high <= 1")
    roi, rop = a >= thr[0], (a >= thr[1]) & (a < thr[0])
    roni = ~(roi | rop)
    if not roi.any():
        return uniform(*a.shape, cbar, c_min, c_max)
    eta = roni.sum() / roi.sum()
    target = np.where(roi, (1 + eta * tau) * cbar, np.where(rop, cbar, (1 - tau) * cbar))
    target = np.clip(np.round(target), c_min, c_max).astype(np.int64)
    # The total is repaired on the background patches first; a saturated background falls back to a projection over
    # every patch.
    flat = target.ravel()
    idx = np.flatnonzero(roni.ravel()) if roni.any() else np.arange(a.size)
    diff = total - int(flat.sum())
    while diff:
        eligible = idx[flat[idx] < c_max] if diff > 0 else idx[flat[idx] > c_min]
        if not eligible.size:
            break
        chosen = eligible[:min(abs(diff), eligible.size)]
        sign = 1 if diff > 0 else -1
        flat[chosen] += sign
        diff -= sign * chosen.size
    if not diff:
        return target
    return bounded_integer(target, total, c_min, c_max)


def random_allocation(shape, cbar, rng, c_min=8, c_max=320):
    """Training-only random shares with an exact feasible 2k-entry budget."""
    total = budget_real(shape, cbar, c_min, c_max)
    r = rng.uniform(0.25, 1.75, size=shape)
    target = np.clip(np.round(r * total / r.sum()), c_min, c_max)
    return bounded_integer(target, total, c_min, c_max)
