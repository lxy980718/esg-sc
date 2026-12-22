# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Radiometric semantic description (RSD) of the explicit branch (Sec. II-A): onboard extraction, quantization with
exact bit accounting, and the receiver-side text rendering Gamma(.) that feeds the decoded values to the MLLM.

Payload layers (as used by ESG-SC):
  global     scene min / max / mean temperature and the position of the hottest point
  fractions  share of pixels >= 50, 80, 200, 400 C (log-scale codes)
  hotspots   count + up to K hotspots (>= 200 C, equivalent radius >= 0.75 m), hottest first:
             position (x, y), peak temperature, area (m^2)
  grid       G x G cells: max temperature and share >= 200 C per cell
The uplink carries quantized numbers only; the text is produced at the receiver.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from . import rules

FRAC_THR = (50.0, 80.0, 200.0, 400.0)


# ---- quantizers -------------------------------------------------------------------------------------------
class UniformQ:
    def __init__(self, lo, hi, bits):
        self.lo, self.hi, self.bits, self.n = lo, hi, bits, 2 ** bits

    def __call__(self, x):
        i = int(np.clip(math.floor((x - self.lo) / (self.hi - self.lo) * self.n), 0, self.n - 1))
        return self.lo + (i + 0.5) * (self.hi - self.lo) / self.n


class LogFracQ:
    """Percent of pixels in [0, 100]: code 0 = exactly zero, otherwise log10 cells over [pmin, 100]."""

    def __init__(self, bits, pmin=1e-3):
        self.bits, self.n, self.l0, self.l1 = bits, 2 ** bits, math.log10(pmin), 2.0

    def __call__(self, p):
        if p <= 0:
            return 0.0
        m = self.n - 1
        i = int(np.clip(math.floor((math.log10(max(p, 10 ** self.l0)) - self.l0) / (self.l1 - self.l0) * m), 0, m - 1))
        return 10 ** (self.l0 + (i + 0.5) * (self.l1 - self.l0) / m)


class LogQ:
    def __init__(self, lo, hi, bits):
        self.q = UniformQ(math.log10(lo), math.log10(hi), bits)

    def __call__(self, x):
        return 10 ** self.q(math.log10(max(x, 1e-12)))


# ---- configuration ----------------------------------------------------------------------------------------
@dataclass
class RSDConfig:
    layers: tuple = ("global", "fractions", "hotspots")
    b_temp: int = 8
    t_lo: float = -40.0
    t_hi: float = 1000.0
    b_frac: int = 6
    b_pos: int = 5
    b_area: int = 6
    b_count: int = 5
    k_max: int = 8
    grid: int = 4
    max_loc: bool = False                                # position of the scene maximum
    text_style: int = 1                                  # receiver template (ESG-SC uses 3)
    temp_q: object = field(default=None, repr=False)   # optional temperature quantizer (default: uniform)

    def tq(self):
        return self.temp_q if self.temp_q is not None else UniformQ(self.t_lo, self.t_hi, self.b_temp)


# ---- onboard extraction -----------------------------------------------------------------------------------
def extract(t, agl_m):
    hs, g = rules.hotspots(t, agl_m)
    hs = sorted(hs, key=lambda h: -h["temp_max_c"])
    H, W = t.shape
    r, c = np.unravel_index(int(np.argmax(t)), t.shape)
    feats = {"tmin": float(t.min()), "tmax": float(t.max()), "tmean": float(t.mean()), "tstd": float(t.std()),
             "tmax_xy": ((c + 0.5) / W, (r + 0.5) / H),
             "frac": {thr: float(100.0 * (t >= thr).mean()) for thr in FRAC_THR},
             "hotspots": [{"x": h["centroid_xy"][0] / W, "y": h["centroid_xy"][1] / H, "peak": h["temp_max_c"],
                           "area": h["area_m2"]} for h in hs], "W": W, "H": H}
    return feats


def grid_stats(t, G):
    H, W = t.shape
    ys = np.linspace(0, H, G + 1).astype(int)
    xs = np.linspace(0, W, G + 1).astype(int)
    tm = np.zeros((G, G))
    fr = np.zeros((G, G))
    for i in range(G):
        for j in range(G):
            c = t[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            tm[i, j] = c.max()
            fr[i, j] = 100.0 * (c >= 200).mean()
    return tm, fr


# ---- quantise + count bits --------------------------------------------------------------------------------
def encode_rsd(t, agl_m, cfg: RSDConfig):
    """Returns (decoded values dict, payload bits)."""
    f = extract(t, agl_m)
    tq, fq = cfg.tq(), LogFracQ(cfg.b_frac)
    bt = cfg.temp_q.bits if cfg.temp_q is not None else cfg.b_temp
    dec, bits = {"layers": cfg.layers, "style": cfg.text_style}, 0
    if "global" in cfg.layers:
        dec.update(tmin=tq(f["tmin"]), tmax=tq(f["tmax"]), tmean=tq(f["tmean"]))
        bits += 3 * bt
        if cfg.max_loc:   # where the scene maximum is (helps when hot pixels form no qualifying hotspot)
            pq = UniformQ(0, 1, cfg.b_pos)
            dec["tmax_xy"] = (pq(f["tmax_xy"][0]), pq(f["tmax_xy"][1]))
            bits += 2 * cfg.b_pos
    if "fractions" in cfg.layers:
        dec["frac"] = {thr: fq(v) for thr, v in f["frac"].items()}
        bits += len(FRAC_THR) * cfg.b_frac
    if "hotspots" in cfg.layers:
        n = len(f["hotspots"])
        dec["n_hot"] = min(n, 2 ** cfg.b_count - 1)
        bits += cfg.b_count
        pq, aq = UniformQ(0, 1, cfg.b_pos), LogQ(0.1, 1e4, cfg.b_area)
        dec["hotspots"] = [{"x": pq(h["x"]), "y": pq(h["y"]), "peak": tq(h["peak"]), "area": aq(h["area"])}
                           for h in f["hotspots"][:cfg.k_max]]
        bits += len(dec["hotspots"]) * (2 * cfg.b_pos + bt + cfg.b_area)
    if "grid" in cfg.layers:
        tm, fr = grid_stats(t, cfg.grid)
        dec["grid_tmax"] = [[tq(v) for v in row] for row in tm]
        dec["grid_frac"] = [[fq(v) for v in row] for row in fr]
        bits += cfg.grid * cfg.grid * (bt + cfg.b_frac)
    return dec, bits


# ---- receiver-side text -----------------------------------------------------------------------------------
def _pct(p, style=1):
    if p <= 0:
        return "0%" if style == 1 else "0% (no pixel)"
    if style >= 2:   # never "<0.01%": tiny but non-zero shares must read as present
        return f"{p:.2g}%" if p < 1 else (f"{p:.2f}%" if p < 10 else f"{p:.1f}%")
    if p < 0.01:
        return "<0.01%"
    return f"{p:.2f}%" if p < 10 else f"{p:.1f}%"


def _region(x, y):
    col = "left" if x < 1 / 3 else ("right" if x >= 2 / 3 else "center")
    row = "top" if y < 1 / 3 else ("bottom" if y >= 2 / 3 else "middle")
    if row == "middle" and col == "center":
        return "center"
    if row == "middle":
        return f"middle-{col}"
    return f"{row}-{col}"


def rsd_text(dec):
    st = dec.get("style", 1)
    P = lambda p: _pct(p, st)  # noqa: E731
    L = ["Thermal camera measurements of the same view (calibrated radiometric data, degrees Celsius):"]
    if "tmax" in dec:
        L.append(f"- Scene temperature: min {dec['tmin']:.0f} C, max {dec['tmax']:.0f} C, mean {dec['tmean']:.0f} C.")
        if "tmax_xy" in dec:
            x, y = dec["tmax_xy"]
            L.append(f"- Hottest point: {_region(x, y)} of the frame (x {100 * x:.0f}% from left, y {100 * y:.0f}% from top).")
    if "frac" in dec:
        L.append("- Share of the scene at or above " + "; ".join(f"{thr:.0f} C: {P(p)}" for thr, p in dec["frac"].items()) + ".")
    if "n_hot" in dec:
        n = dec["n_hot"]
        head = ("- Active hotspots (connected areas at or above 200 C with radius at least 0.75 m)" if st in (1, 3) else
                "- Large hotspots (connected areas at or above 200 C with radius at least 0.75 m; smaller hot "
                "areas are counted only in the shares above)")
        if n == 0 and st == 3:
            s200 = next((p for thr, p in dec.get("frac", {}).items() if abs(float(thr) - 200.0) < 1e-6), 0.0)
            L.append(head + ": none." + (" Smaller areas at or above 200 C are still burning (see the shares above)." if s200 > 0 else ""))
        elif n == 0:
            L.append(head + (": none." if st == 1 else ": 0."))
        else:
            shown = len(dec["hotspots"])
            extra = f" ({shown} hottest listed)" if shown < n else ""
            L.append(f"{head}: {n}{extra}, hottest first:")
            for i, h in enumerate(dec["hotspots"]):
                L.append(f"  {i + 1}. {_region(h['x'], h['y'])} of the frame (x {100 * h['x']:.0f}% from left, "
                         f"y {100 * h['y']:.0f}% from top), peak {h['peak']:.0f} C, area {h['area']:.1f} m2")
    if "grid_tmax" in dec:
        G = len(dec["grid_tmax"])
        L.append(f"- Maximum temperature per cell of a {G}x{G} grid (rows top to bottom, columns left to right; "
                 "share at or above 200 C in brackets):")
        for i in range(G):
            L.append("  row %d: " % (i + 1) + ", ".join(
                f"{dec['grid_tmax'][i][j]:.0f} C [{_pct(dec['grid_frac'][i][j], 1 if (st == 3 and dec['grid_frac'][i][j] <= 0) else st)}]"
                for j in range(G)))
    return "\n".join(L)
