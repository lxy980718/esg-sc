# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Matplotlib style of the result figures: Times New Roman, axis labels 8 pt, ticks and legends 7 pt, one fixed colour
per scheme with ESG-SC in deep red, open markers for the baselines and a filled marker for ESG-SC, inward ticks, light
grid. Every panel is saved as its own PDF and 600-dpi EPS file; a shared boxed legend is saved separately. EPS has no transparency,
so the 95% bands are drawn opaque: each band has its colour at 18% over white, and overlaps get the exact composite
colour.
"""
import os
from itertools import combinations

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Polygon
except ImportError:      # figures.py --data_only writes the plotted values without a plotting library
    matplotlib = plt = to_rgb = Polygon = None

FIG = os.environ.get("ESG_FIG_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "figures"))
BAND_ALPHA = 0.18
BAND_Z = 0.45            # below the grid (axes.axisbelow places the grid at 0.5)

RC = {
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold", "mathtext.sf": "Times New Roman", "mathtext.tt": "Times New Roman",
    "mathtext.cal": "Times New Roman:italic", "axes.unicode_minus": True,
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.pad": 2.5, "ytick.major.pad": 2.0, "axes.labelpad": 2.0,
    "lines.linewidth": 1.0, "lines.markersize": 3.0,
    "legend.frameon": True, "legend.framealpha": 1.0, "legend.edgecolor": "0.75", "legend.fancybox": False,
    "legend.handlelength": 1.8, "legend.borderpad": 0.35, "legend.labelspacing": 0.25, "legend.columnspacing": 1.2,
    "legend.handletextpad": 0.5, "patch.linewidth": 0.5,
    "grid.color": "0.85", "grid.linewidth": 0.4, "grid.linestyle": "-", "axes.grid": True, "axes.axisbelow": True,
    "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42, "image.interpolation": "nearest",
}
if plt is not None:
    plt.rcParams.update(RC)

# One colour, marker, line and label per scheme, used in every figure of the paper.
SCHEME = {
    "digital": dict(label="Digital", color="#7B3294", marker="s", ls="-"),
    "deepjscc": dict(label="DeepJSCC", color="#009E73", marker="^", ls="-"),
    "swinjscc": dict(label="SwinJSCC", color="#6F6F6F", marker="v", ls="-"),
    "swinjscc_ft": dict(label="SwinJSCC-FT", color="#0072B2", marker="D", ls="-"),
    "esg_sc_teacher": dict(label="ESG-SC teacher", color="#E69F00", marker="o", ls="--"),
    "esg_sc": dict(label="ESG-SC", color="#B2182B", marker="o", ls="-", filled=True),
    "uniform": dict(label="Uniform allocation", color="#56B4E9", marker="s", ls="-"),
    "capacity_bound": dict(label="Capacity bound", color="#7B3294", marker=None, ls=(0, (4, 2))),
}


def style_of(key):
    s = dict(SCHEME[key])
    filled = s.pop("filled", False)
    marker = s.pop("marker")
    kw = dict(color=s["color"], ls=s["ls"], label=s["label"], lw=1.25 if filled else 1.0)
    if marker:
        kw.update(marker=marker, ms=3.4 if filled else 3.0, mew=0.7,
                  mfc=s["color"] if filled else "white", mec=s["color"])
    return kw


def panel(width=3.4, height=1.8):
    """One panel of a multi-panel figure as its own matplotlib figure (save_panels sets its final size)."""
    fig = plt.figure(figsize=(width, height))
    return fig, fig.add_subplot(111)


def _over(rgb, bg, a=BAND_ALPHA):
    return tuple(a * c + (1 - a) * b for c, b in zip(rgb, bg))


def bands(ax, items, zorder=BAND_Z):
    """Opaque 95% bands. items: list of (x, lo, hi, color) in drawing order. Each band is painted with its colour
    at 18% over white, and every overlap region with the exact composite colour of the overlapping bands."""
    items = [(np.asarray(x, float), np.asarray(lo, float), np.asarray(hi, float), to_rgb(c)) for x, lo, hi, c in items]
    grid = np.unique(np.concatenate([it[0] for it in items]))
    for x0, x1 in zip(grid[:-1], grid[1:]):
        act = [it for it in items if it[0][0] <= x0 and it[0][-1] >= x1]
        if not act:
            continue
        lines = []                           # (value at x0, value at x1, band index, is_upper)
        for k, (x, lo, hi, _) in enumerate(act):
            lines.append((np.interp(x0, x, lo), np.interp(x1, x, lo), k, 0))
            lines.append((np.interp(x0, x, hi), np.interp(x1, x, hi), k, 1))
        cuts = [x0, x1]
        for (a0, a1, *_), (b0, b1, *_) in combinations(lines, 2):
            d0, d1 = a0 - b0, a1 - b1
            if d0 * d1 < 0:
                cuts.append(x0 + (x1 - x0) * d0 / (d0 - d1))
        cuts = sorted(set(cuts))
        for u0, u1 in zip(cuts[:-1], cuts[1:]):
            f0, f1 = (u0 - x0) / (x1 - x0), (u1 - x0) / (x1 - x0)
            ev = [(l0 + f0 * (l1 - l0), l0 + f1 * (l1 - l0)) for l0, l1, *_ in lines]
            fm = 0.5 * (f0 + f1)
            mid = [l0 + fm * (l1 - l0) for l0, l1, *_ in lines]
            order = np.argsort(mid, kind="stable")
            for i, j in zip(order[:-1], order[1:]):
                ym = 0.5 * (mid[i] + mid[j])
                if mid[j] - mid[i] <= 1e-12:
                    continue
                cover = [k for k, (x, lo, hi, _) in enumerate(act)
                         if np.interp(x0 + fm * (x1 - x0), x, lo) <= ym <= np.interp(x0 + fm * (x1 - x0), x, hi)]
                if not cover:
                    continue
                col = (1.0, 1.0, 1.0)
                for k in cover:
                    col = _over(act[k][3], col)
                poly = [(u0, ev[i][0]), (u1, ev[i][1]), (u1, ev[j][1]), (u0, ev[j][0])]
                ax.add_patch(Polygon(poly, closed=True, facecolor=col, edgecolor=col, lw=0.15, zorder=zorder))


def save_panels(figs, name, total, height, gap=0.12, pad=0.02):
    """Save the panels of figure `name` as <name>_a, <name>_b, ... (PDF and 600-dpi EPS) without labels. The panels
    get one axes size and one outer size (the largest margins of the panels); with gaps of `gap` inches they fill `total` inches."""
    for _ in range(3):
        need = []
        for f in figs:
            f.canvas.draw()
            r = f.canvas.get_renderer()
            tb = f.get_tightbbox(r)
            ab = f.axes[0].get_window_extent(r).transformed(f.dpi_scale_trans.inverted())
            need.append((ab.x0 - tb.x0, tb.x1 - ab.x1, ab.y0 - tb.y0, tb.y1 - ab.y1))
        need = np.maximum(np.array(need), 0.0) + pad
        bottom, top = need[:, 2].max(), need[:, 3].max()
        left, right = need[:, 0].max(), need[:, 1].max()   # one outer size for every panel of the figure
        aw = (total - gap * (len(figs) - 1) - len(figs) * (left + right)) / len(figs)
        for f in figs:
            w = left + aw + right
            f.set_size_inches(w, height)
            f.axes[0].set_position([left / w, bottom / height, aw / w, (height - bottom - top) / height])
    os.makedirs(FIG, exist_ok=True)
    sizes = {}
    for f, tag in zip(figs, "abcdefgh"):
        for ext in ("pdf", "eps"):
            f.savefig(os.path.join(FIG, f"{name}_{tag}.{ext}"))
        sizes[f"{name}_{tag}"] = tuple(round(v, 3) for v in f.get_size_inches())
        plt.close(f)
    return sizes


def save_legend(handles, labels, name, ncol, **kw):
    """Boxed legend shared by the panels of figure `name`, saved as <name>_legend (PDF and EPS)."""
    fig = plt.figure(figsize=(7.16, 1.0))
    leg = fig.legend(handles, labels, loc="center", ncol=ncol, **kw)
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(fig.dpi_scale_trans.inverted()).padded(0.01)
    for ext in ("pdf", "eps"):
        fig.savefig(os.path.join(FIG, f"{name}_legend.{ext}"), bbox_inches=bb)
    plt.close(fig)
    return (round(bb.width, 3), round(bb.height, 3))


def finish(ax):
    ax.grid(True, which="major")
    ax.tick_params(which="both", top=True, right=True)
