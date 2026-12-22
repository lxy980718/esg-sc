# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Redraw the result figures of Sec. IV from paper_results/ (no model runs).

Fig. 3  fig_main_{a,b,c}: visual accuracy versus (a) SNR at CBR 1/16 and (b) CBR at -6 dB, (c) prior-region PSNR
Fig. 4  fig_link_a: expected visual accuracy versus the UAV-GCS distance over the A2G link
Fig. 6  fig_gain_{a,b}: PSNR gains of (a) STP, ESG-SC minus w/o STP, and (b) PGA, kappa = 16 minus uniform
Fig. 7  fig_robust_{a,b}: (a) visual accuracy under a conditioning-SNR offset, (b) thermal-ROI gain under a prior shift
Fig. 5 shows dataset frames and reconstructions; its numbers are in paper_results/qualitative_examples.json and the
reconstructions come from scripts/evaluate.py --save_recon.

Usage: python paper_tools/figures.py [main link gain robust] [--data paper_results]
Panels go to results/figures (or $ESG_FIG_OUT); the plotted values are written to results/figures/plot_data.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import style as S  # noqa: E402

try:
    from matplotlib.ticker import MultipleLocator
except ImportError:
    MultipleLocator = None

CBARS = [16, 32, 64, 96, 192]
SNRS = [-18, -15, -12, -9, -6, -3, 0, 3, 6, 9]
ORDER = ['digital', 'deepjscc', 'swinjscc', 'swinjscc_ft', 'esg_sc_teacher', 'esg_sc']
SNR_MARK = {-12: 'o', -6: 's', 0: '^'}
REPORT = {}
R = {}


def load(data_dir):
    for name in ('awgn_curves', 'link_curves', 'prior_psnr', 'stp_gain', 'pga_gain', 'snr_offset', 'prior_shift'):
        R[name] = json.loads((Path(data_dir) / f'{name}.json').read_text())


def series(scheme, metric, var):
    """Points of one scheme: versus the SNR at cbar 96, or versus the CBR (cbar / 1536) at -6 dB."""
    pts = []
    for key, row in R['awgn_curves']['schemes'][scheme].items():
        s, c = key.split('|')
        s, c = int(s), int(float(c))
        if metric not in row:
            continue
        if var == 'snr' and c == 96 and s in SNRS:
            pts.append((s, row[metric]))
        if var == 'cbr' and s == -6 and c in CBARS:
            pts.append((c / 1536, row[metric]))
    pts.sort(key=lambda p: p[0])
    x = np.array([p[0] for p in pts], float)
    return x, np.array([p[1]['mean'] for p in pts]), np.array([p[1]['lo'] for p in pts]), np.array([p[1]['hi'] for p in pts])


def snr_axis(ax, ticks=(-18, -12, -6, 0, 6), lim=(-19, 10), minor=range(-18, 10, 3)):
    ax.set_xticks(list(ticks))
    ax.set_xticks([t for t in minor if t not in ticks], minor=True)
    ax.set_xlim(*lim)
    ax.set_xlabel('SNR (dB)')


def cbr_axis(ax):
    ax.set_xscale('log', base=2)
    ax.set_xticks([t / 1536 for t in CBARS], [f'1/{1536 // t}' for t in CBARS])
    ax.minorticks_off()
    ax.set_xlim(14 / 1536, 220 / 1536)
    ax.set_xlabel('CBR')


def main_figure():
    """Fig. 3."""
    figs, handles = [], {}
    for var, schemes in (('snr', ORDER), ('cbr', ['digital', 'swinjscc', 'swinjscc_ft', 'esg_sc_teacher', 'esg_sc'])):
        fig, ax = S.panel()
        S.bands(ax, [(series(s, 'img_visual', var)[0], *series(s, 'img_visual', var)[2:], S.SCHEME[s]['color']) for s in schemes])
        for s in schemes:
            x, y, _, _ = series(s, 'img_visual', var)
            h, = ax.plot(x, y, **S.style_of(s), zorder=3 if s == 'esg_sc' else 2)
            handles[s] = h
            REPORT[f'main|{var}|{s}'] = dict(zip(map(float, x), map(float, y)))
        snr_axis(ax) if var == 'snr' else cbr_axis(ax)
        ax.yaxis.set_major_locator(MultipleLocator(5))
        ax.set_ylabel('Accuracy (%)')
        S.finish(ax)
        figs.append(fig)
    fig, ax = S.panel()
    for s in ['deepjscc', 'swinjscc', 'swinjscc_ft', 'esg_sc_teacher', 'esg_sc']:
        d = R['prior_psnr']['by_scheme'][s]
        pts = sorted((int(k), v[0]) for k, v in d.items())
        h, = ax.plot([p[0] for p in pts], [p[1] for p in pts], **S.style_of(s), zorder=3 if s == 'esg_sc' else 2)
        handles.setdefault(s, h)
        REPORT[f'main|prior|{s}'] = dict(pts)
    snr_axis(ax, ticks=(-15, -12, -9, -6, -3, 0, 3), lim=(-15.6, 3.6), minor=[])
    ax.yaxis.set_major_locator(MultipleLocator(4))
    ax.set_ylabel('Prior-region PSNR (dB)')
    S.finish(ax)
    figs.append(fig)
    S.save_panels(figs, 'fig_main', 7.16, 1.85, gap=0.16)
    S.save_legend([handles[s] for s in ORDER], [S.SCHEME[s]['label'] for s in ORDER], 'fig_main', len(ORDER))


def link_figure(dmax=16.0):
    """Fig. 4."""
    L = R['link_curves']
    d = np.array(L['distance_km'])
    fig, ax = S.panel(3.45, 1.75)
    handles = {}
    for s in ['digital', 'deepjscc', 'swinjscc', 'swinjscc_ft', 'esg_sc', 'capacity_bound']:
        y = L['schemes'][s]
        kw = S.style_of(s)
        if s != 'capacity_bound':
            kw['markevery'] = 2
        h, = ax.plot(d, y, **kw, zorder=3 if s == 'esg_sc' else 2)
        handles[s] = h
        REPORT[f'link|{s}'] = dict(zip(map(float, d), map(float, y)))
    ax.axhline(55, color='0.35', ls=':', lw=0.7, zorder=1)
    ax.set_xscale('log')
    ax.set_xticks([0.5, 1, 2, 5, 10, 16], ['0.5', '1', '2', '5', '10', '16'])
    ax.minorticks_off()
    ax.set_xlim(0.5, dmax)
    ax.set_ylim(35, 63)
    ax.set_yticks([35, 45, 55])
    ax.set_xlabel('Distance (km)')
    ax.set_ylabel('Expected accuracy (%)')
    order = ['digital', 'deepjscc', 'swinjscc', 'capacity_bound', 'swinjscc_ft', 'esg_sc']   # two columns of three
    ax.legend([handles[s] for s in order], [S.SCHEME[s]['label'] for s in order], loc='lower left', ncol=2,
              columnspacing=1.0, handlelength=1.8, handletextpad=0.4, borderaxespad=0.4)
    S.finish(ax)
    S.save_panels([fig], 'fig_link', 3.45, 1.75)


def gain_figure():
    """Fig. 6."""
    figs, handles = [], {}
    roi_c, prior_c = S.SCHEME['esg_sc']['color'], S.SCHEME['esg_sc_teacher']['color']
    stp = R['stp_gain']['gains']
    fig, ax = S.panel()
    x = [-12, -6, 0]
    S.bands(ax, [(x, [stp[f'{key}|{s}'][1] for s in x], [stp[f'{key}|{s}'][2] for s in x], col)
                 for key, col in (('psnr_thermal_roi', roi_c), ('psnr_prior', prior_c))])
    for key, col, lab, ls in (('psnr_thermal_roi', roi_c, 'Thermal ROI', '-'), ('psnr_prior', prior_c, 'Prior-defined regions', '--')):
        v = [stp[f'{key}|{s}'][0] for s in x]
        h, = ax.plot(x, v, color=col, ls=ls, marker='o', ms=3.2, mew=0.7, mfc=col if ls == '-' else 'white', mec=col,
                     lw=1.2 if ls == '-' else 1.0, label=lab, zorder=3)
        handles[lab] = h
        REPORT[f'gain|stp|{key}'] = dict(zip(x, v))
    snr_axis(ax, ticks=(-12, -9, -6, -3, 0), lim=(-13, 1), minor=[])
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_locator(MultipleLocator(0.25))
    ax.set_ylabel('PSNR gain (dB)')
    ax.legend([handles['Thermal ROI'], handles['Prior-defined regions']], ['Thermal ROI', 'Prior-defined regions'],
              loc='lower left', borderaxespad=0.4)
    S.finish(ax)
    figs.append(fig)
    pga = R['pga_gain']
    fig, ax = S.panel()
    S.bands(ax, [(pga[key]['x'], [c[0] for c in pga[key]['ci']], [c[1] for c in pga[key]['ci']], col)
                 for key, col in (('thermal_roi', roi_c), ('prior_regions', prior_c))])
    hb = {}
    for key, col, lab, ls in (('thermal_roi', roi_c, 'Thermal ROI', '-'), ('prior_regions', prior_c, 'Prior-defined regions', '--')):
        d = pga[key]
        hb[lab], = ax.plot(d['x'], d['y'], color=col, ls=ls, marker='o', ms=3.2, mew=0.7, mfc=col if ls == '-' else 'white',
                           mec=col, lw=1.2 if ls == '-' else 1.0, zorder=3)
        REPORT[f'gain|pga|{key}'] = dict(zip(d['x'], d['y']))
    snr_axis(ax, ticks=(-12, -6, 0, 6), lim=(-13, 7), minor=[])
    ax.set_ylim(0, 0.4)
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.set_ylabel('PSNR gain (dB)')
    ax.legend([hb['Thermal ROI'], hb['Prior-defined regions']], ['Thermal ROI', 'Prior-defined regions'],
              loc='lower left', borderaxespad=0.4)
    S.finish(ax)
    figs.append(fig)
    S.save_panels(figs, 'fig_gain', 3.5, 1.62, gap=0.10)


def robust_figure():
    """Fig. 7."""
    figs = []
    acc = R['snr_offset']['accuracy']
    fig, ax = S.panel()
    xs = [-3, 0, 3]
    for s in ('swinjscc_ft', 'esg_sc'):
        for snr in (-12, -6, 0):
            y = [acc[f'{snr}|{o}'][s]['estimate'] for o in xs]
            kw = S.style_of(s)
            kw.update(marker=SNR_MARK[snr], ls='-' if s == 'esg_sc' else '--', label=None)
            ax.plot(xs, y, **kw, zorder=3 if s == 'esg_sc' else 2)
            REPORT[f'robust_a|{s}|{snr}'] = dict(zip(xs, y))
    ax.set_xticks(xs)
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(52, 59)
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.set_xlabel('Conditioning SNR offset (dB)')
    ax.set_ylabel('Accuracy (%)')
    S.finish(ax)
    figs.append(fig)
    sg = R['prior_shift']['gain']
    fig, ax = S.panel()
    S.bands(ax, [([0, 1, 2], [sg[snr][k]['ci95'][0] for k in '012'], [sg[snr][k]['ci95'][1] for k in '012'],
                  S.SCHEME['esg_sc']['color']) for snr in ('-12', '-6')])
    ax.axhline(0, color=S.SCHEME['uniform']['color'], lw=1.0, zorder=1.5)
    for snr in ('-12', '-6'):
        y = [sg[snr][k]['estimate'] for k in '012']
        kw = S.style_of('esg_sc')
        kw.update(marker=SNR_MARK[int(snr)], label=None)
        ax.plot([0, 1, 2], y, **kw, zorder=3)
        REPORT[f'robust_b|{snr}'] = y
    ax.set_xticks([0, 1, 2])
    ax.set_xlim(-0.2, 2.2)
    ax.set_ylim(-0.05, 0.4)
    ax.set_xlabel('Prior shift (patches)')
    ax.set_ylabel('Thermal-ROI gain (dB)')
    S.finish(ax)
    figs.append(fig)
    S.save_panels(figs, 'fig_robust', 3.5, 1.5, gap=0.10)
    if S.plt is None:
        return
    from matplotlib.lines import Line2D
    st, ft = S.style_of('esg_sc'), S.style_of('swinjscc_ft')
    handles = [Line2D([], [], color=st['color'], ls='-', lw=st['lw']), Line2D([], [], color=ft['color'], ls='--', lw=ft['lw']),
               Line2D([], [], color=S.SCHEME['uniform']['color'], ls='-', lw=1.0)]
    marks = [Line2D([], [], color='0.25', ls='none', marker=SNR_MARK[s], ms=3.0, mew=0.7, mfc='white', mec='0.25')
             for s in (-12, -6, 0)]
    S.save_legend([handles[0], marks[0], handles[1], marks[1], handles[2], marks[2]],
                  ['ESG-SC', '−12 dB', 'SwinJSCC-FT', '−6 dB', 'Uniform, zero shift', '0 dB'], 'fig_robust', 3)


class _Null:
    """Stand-in for figures and axes in --data_only mode: every call is absorbed."""

    def __getattr__(self, name):
        return self

    def __call__(self, *args, **kwargs):
        return self

    def __iter__(self):
        return iter([self])


def data_only():
    """Record the plotted values without drawing (no plotting library needed)."""
    global MultipleLocator
    S.panel = lambda *a, **k: (_Null(), _Null())
    S.bands = S.finish = S.save_panels = S.save_legend = lambda *a, **k: None
    S.plt = None
    MultipleLocator = _Null()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('figures', nargs='*', default=['main', 'link', 'gain', 'robust'])
    ap.add_argument('--data', default=str(Path(__file__).resolve().parents[1] / 'paper_results'))
    ap.add_argument('--data_only', action='store_true', help='write plot_data.json without drawing')
    a = ap.parse_args(argv)
    load(a.data)
    if a.data_only:
        data_only()
    for name in a.figures:
        globals()[f'{name}_figure']()
    Path(S.FIG).mkdir(parents=True, exist_ok=True)
    Path(S.FIG, 'plot_data.json').write_text(json.dumps(REPORT, indent=1))
    print('figures written to', S.FIG)


if __name__ == '__main__':
    main()
