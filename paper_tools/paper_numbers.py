# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Print every table entry and every result number of the text from paper_results/ (no model runs).

Usage: python paper_tools/paper_numbers.py [--data paper_results] [--json out.json]
Each line gives the location in the paper, the quantity, and the value with the rounding used in the paper. Four
differences are computed here from the unrounded data, while the paper subtracts the rounded table entries, so their
last digits differ (paper: 1.17, 1.73 and 0.07 dB in Sec. IV-C-2, 6.3 pp in Sec. IV-E). Where the paper writes "about"
or a whole number of times, the printed value can have more digits, e.g., 91% for about 90% in Sec. IV-C-2 and 4.1 for
four times in Sec. IV-B-3.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCHEMES = ['digital', 'deepjscc', 'swinjscc', 'swinjscc_ft', 'esg_sc_teacher', 'esg_sc']
NAMES = {'digital': 'Digital', 'deepjscc': 'DeepJSCC', 'swinjscc': 'SwinJSCC', 'swinjscc_ft': 'SwinJSCC-FT',
         'esg_sc_teacher': 'ESG-SC teacher', 'esg_sc': 'ESG-SC', 'capacity_bound': 'Capacity bound'}
OUT = []


def show(where, what, value, digits=1, unit=''):
    text = f'{value:.{digits}f}' if isinstance(value, (int, float)) else str(value)
    OUT.append({'where': where, 'what': what, 'value': value, 'shown': text + unit})
    print(f'{where:<28} {what:<70} {text}{unit}')


def interval(c, digits=2):
    return f'[{c[0]:.{digits}f},{c[1]:.{digits}f}]'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', default=str(ROOT / 'paper_results'))
    ap.add_argument('--json', default='')
    a = ap.parse_args(argv)
    D = {p.stem: json.loads(p.read_text()) for p in Path(a.data).glob('*.json')}
    cfg = json.loads((ROOT / 'configs' / 'no_image_accuracy.json').read_text())
    from esgsc.a2g import TH
    curves = D['awgn_curves']['schemes']
    link = D['link_curves']
    vis = lambda s, p='-12|96': curves[s][p]['img_visual']['mean']        # noqa: E731
    gall = lambda s, p='-12|96': curves[s][p]['gated_all']['mean']        # noqa: E731

    # ------------------------------------------------------------------ Sec. I and Sec. III
    show('Sec. I footnote', 'visual accuracy, uncompressed RGB frame (about)', D['reference_numbers']['uncompressed_visual_accuracy']['estimate'], 0, '%')
    show('Sec. I footnote', 'visual accuracy without the image', 100 * cfg['visual']['none'], 1, '%')
    show('Sec. I footnote', 'Digital keeps 55% up to', link['ranges_km']['digital'], 1, ' km')
    n_patch, c_max, c_min = 1280, 320, 8
    mask_bits = n_patch * math.log2(c_max - c_min + 1)
    show('Sec. I, Sec. III-C', 'uncoded allocation mask N log2(C - c_min + 1)', mask_bits / 1000, 1, ' kbit')
    show('Sec. I', 'mask size / mean RSD size', mask_bits / link['rsd_bits_mean'], 0, ' times')
    show('Sec. II-A', 'mean RSD size', link['rsd_bits_mean'], 0, ' bits')
    show('Sec. IV-A', 'threshold of the lowest-rate RSD mode (repetition 16)', TH[0] - 10 * math.log10(16), 1, ' dB')
    show('Sec. IV-B', 'Digital loses the image below', TH[0], 1, ' dB')
    show('Sec. IV-A', 'channel uses per frame at CBR 1/16', link['channel_uses_per_frame'], 0)
    cx = D['complexity']
    an = cx['analytic']
    show('Sec. III-F', 'analytic GFLOPs, ESG-SC teacher encoder', an['esg_sc_teacher_total'], 1)
    show('Sec. III-F', 'analytic GFLOPs, ESG-SC encoder', an['esg_sc_total'], 2)
    show('Sec. III-F', 'measured GFLOPs, teacher / ESG-SC', f"{an['measured_gflops']['esg_sc_teacher']:.1f} / {an['measured_gflops']['esg_sc']:.1f}")
    show('Sec. III-F', 'tokens of the first two teacher stages', f"{an['tokens']['teacher_stage1']:,} and {an['tokens']['teacher_stage2']:,}")
    show('Sec. III-F', 'GFLOPs of the first two teacher stages', an['teacher_first_two_stages'], 1)
    show('Sec. III-F, IV-E', 'share of the teacher encoder', 100 * an['teacher_first_two_share_of_measured'], 0, '%')
    g = an['esg_sc_gflops']
    show('Sec. III-F', 'ESG-SC stem and stride-2 transitions', g['stem_conv1'] + g['stem_conv2'] + g['dw_blocks'] + g['down2'] + g['down3'], 2)
    show('Sec. III-F', 'ESG-SC Swin stages', g['swin2'] + g['swin3'], 2)
    show('Sec. III-F', 'ESG-SC projection and modulation', g['head'] + g['film'], 2)
    show('Sec. III-F', 'tokens of the two ESG-SC Swin stages', f"{an['tokens']['esg_sc_swin2']:,} and {an['tokens']['esg_sc_swin3']:,}")

    # ------------------------------------------------------------------ Fig. 3 and Sec. IV-B-1
    gap = {s: vis('esg_sc', f'{s}|96') - vis('digital', f'{s}|96') for s in (-18, -15, -12, -9, -6, -3, 0, 3, 6, 9)}
    show('Sec. IV-B-1, Fig. 3(a)', 'ESG-SC minus Digital at -12 dB (about)', gap[-12], 1, ' pp')
    peak = max(gap, key=gap.get)
    show('Sec. IV-B-1, Fig. 3(a)', f'peak gain over Digital (at {peak} dB)', gap[peak], 1, ' pp')
    sf = D['robustness_table']['seeds_folds']['-12']['seedA_visual']
    show('Sec. IV-B-1, Fig. 3(a)', 'ESG-SC minus SwinJSCC-FT at -12 dB', sf[0], 2, ' pp')
    worse = {s: vis('esg_sc', f'{s}|96') - vis('swinjscc_ft', f'{s}|96') for s in gap}
    show('Sec. IV-B-1, Fig. 3(a)', 'largest gain over SwinJSCC-FT is at', f'{max(worse, key=worse.get)} dB')
    top = [s for s in (-18, -15, -12, -9, -6, -3, 0, 3, 6, 9)
           if max(vis('esg_sc', f'{s}|96'), vis('esg_sc_teacher', f'{s}|96')) >= max(vis(b, f'{s}|96') for b in SCHEMES[:4])]
    show('Sec. IV-B-1, Fig. 3(a)', 'SNRs where ESG-SC or its teacher is on top', top)
    show('Sec. IV-B-1, Fig. 3(b)', 'ESG-SC at CBR 1/96 minus SwinJSCC at CBR 1/16, -6 dB', vis('esg_sc', '-6|16') - vis('swinjscc', '-6|96'), 2, ' pp')
    show('Sec. IV-B-1, Fig. 3(b)', 'fewer RGB channel uses (1 - 16/96)', 100 * (1 - 16 / 96), 1, '%')
    cc = D['awgn_curves']['esg_sc_minus_swinjscc_ft_cbr_1_8']['by_cbar']['96']
    show('Sec. IV-B-1, Fig. 3(b)', 'ESG-SC at CBR 1/16 minus SwinJSCC-FT at CBR 1/8, -6 dB', f'{cc[0]:.2f} pp, 95% {interval(cc[1:3])}')
    pp = D['prior_psnr']
    show('Sec. IV-B-1, Fig. 3(c)', 'prior-region PSNR, ESG-SC minus SwinJSCC-FT at -12 dB (about)', pp['esg_sc_minus_swinjscc_ft']['-12'][0], 1, ' dB')
    e12 = pp['by_scheme']['esg_sc']['-12'][0]
    show('Sec. IV-B-1, Fig. 3(c)', 'prior-region PSNR, ESG-SC minus DeepJSCC at -12 dB', e12 - pp['by_scheme']['deepjscc']['-12'][0], 2, ' dB')
    show('Sec. IV-B-1, Fig. 3(c)', 'prior-region PSNR, ESG-SC minus SwinJSCC at -12 dB', e12 - pp['by_scheme']['swinjscc']['-12'][0], 2, ' dB')
    on_top = [int(s) for s in pp['by_scheme']['esg_sc'] if
              max(pp['by_scheme']['esg_sc'][s][0], pp['by_scheme']['esg_sc_teacher'][s][0]) >=
              max(pp['by_scheme'][b][s][0] for b in ('deepjscc', 'swinjscc', 'swinjscc_ft'))]
    show('Sec. IV-B-1, Fig. 3(c)', 'SNRs in [-15, 3] dB where ESG-SC or its teacher is on top', sorted(on_top))

    # ------------------------------------------------------------------ Fig. 4 and Table I
    r = link['ranges_km']
    for s in ('esg_sc', 'swinjscc_ft', 'deepjscc', 'swinjscc', 'digital', 'capacity_bound'):
        show('Sec. IV-B-2, Fig. 4', f'55% range, {NAMES[s]}', r[s], 1, ' km')
    dist = link['distance_km']
    best = [max(link['schemes'][b][i] for b in ('digital', 'deepjscc', 'swinjscc', 'swinjscc_ft')) for i in range(len(dist))]
    margin = [link['schemes']['esg_sc'][i] - best[i] for i in range(len(dist))]
    inside = [i for i, d in enumerate(dist) if d <= 16.0]
    show('Sec. IV-B-2, Fig. 4', 'smallest margin of ESG-SC over the best practical baseline up to 16 km', min(margin[i] for i in inside), 2, ' pp')
    show('Sec. IV-B-2, Fig. 4', 'distance of the largest margin', dist[max(inside, key=lambda i: margin[i])], 1, ' km')
    show('Sec. IV-B-3, Sec. V', 'ESG-SC range / Digital range', r['esg_sc'] / r['digital'], 1, ' times')
    show('Sec. I contributions', 'ESG-SC range / Capacity bound range', r['esg_sc'] / r['capacity_bound'], 1, ' times')
    show('Sec. IV-B-3', 'ESG-SC range minus SwinJSCC-FT range', r['esg_sc'] - r['swinjscc_ft'], 1, ' km')
    q3 = D['qwen3_accuracy']
    q3_rows = {s: v.rstrip(' \\').split('&') for s, v in q3['table_rows_rounded'].items()}      # scheme, all 34, 22 visual
    for s in SCHEMES:
        if s in q3['schemes']:
            q_all, q_vis = f"{q3['schemes'][s]['gated_all']:.1f}", f"{q3['schemes'][s]['img_visual']:.1f}"
        else:
            q_all, q_vis = q3_rows[s][1].strip(), q3_rows[s][2].strip()
        show('Table I', f'{NAMES[s]}: Qwen2.5 all, visual, range | Qwen3 all, visual',
             f'{gall(s):.1f} & {vis(s):.1f} & {r[s]:.1f} & {q_all} & {q_vis}')
    q3_esg = float(q3_rows['esg_sc'][2])
    for s in ('digital', 'deepjscc', 'swinjscc', 'swinjscc_ft'):
        show('Sec. IV-B-3', f'Qwen3 visual, ESG-SC minus {NAMES[s]}', q3_esg - q3['schemes'][s]['img_visual'], 1, ' pp')

    # ------------------------------------------------------------------ Fig. 5
    for row in D['qualitative_examples']['rows']:
        show('Fig. 5', f"{row['frame']} {NAMES[row['scheme']]} thermal-ROI PSNR at -6 dB", row['thermal_roi_psnr'], 2, ' dB')

    # ------------------------------------------------------------------ Fig. 6 and Table II
    st = D['stp_gain']['gains']
    show('Sec. IV-C-1, Fig. 6(a)', 'STP thermal-ROI gain at -12 / -6 / 0 dB',
         ' / '.join(f"{st[f'psnr_thermal_roi|{s}'][0]:.2f}" for s in (-12, -6, 0)) + ' dB')
    show('Sec. IV-C-1, Fig. 6(a)', 'STP prior-region gain at -12 / -6 / 0 dB',
         ' / '.join(f"{st[f'psnr_prior|{s}'][0]:.2f}" for s in (-12, -6, 0)) + ' dB')
    show('Sec. I', 'STP thermal-ROI gain, mean over -12 / -6 / 0 dB (about)', sum(st[f'psnr_thermal_roi|{s}'][0] for s in (-12, -6, 0)) / 3, 1, ' dB')
    pg = D['pga_gain']
    show('Sec. IV-C-1, Fig. 6(b)', 'PGA thermal-ROI gain at -12 / -6 / 0 / 6 dB', ' / '.join(f'{v:.2f}' for v in pg['thermal_roi']['y']) + ' dB')
    show('Sec. IV-C-1, Fig. 6(b)', 'PGA prior-region gain at -12 / -6 / 0 / 6 dB', ' / '.join(f'{v:.2f}' for v in pg['prior_regions']['y']) + ' dB')
    ab = D['distillation_ablation']['variants']
    pts = ['-12|96', '-6|96', '0|96', '6|96']
    avg = {k: sum(v[p]['psnr'] for p in pts) / 4 for k, v in ab.items()}
    prior = {k: sum(v[p]['psnr_fire'] for p in pts) / 4 for k, v in ab.items()}
    for k, label in (('no_distillation', 'No distillation'), ('ad_stage1', 'AD, stage 1'),
                     ('ad_stage2_esg_sc', 'AD, stage 2 (ESG-SC)'), ('esg_sc_teacher', 'ESG-SC teacher')):
        show('Table II', f'{label}: -12, -6, 0, 6 dB, Avg., Prior',
             ' & '.join(f"{ab[k][p]['psnr']:.2f}" for p in pts) + f' & {avg[k]:.2f} & {prior[k]:.2f}')
    show('Table II note', 'fold-1 frames', ab['no_distillation']['-12|96']['n'], 0)
    show('Sec. I', 'No distillation below the teacher, Avg. (about)', avg['esg_sc_teacher'] - avg['no_distillation'], 1, ' dB')
    show('Sec. IV-C-2', 'stage 1 minus No distillation, Avg.', avg['ad_stage1'] - avg['no_distillation'], 2, ' dB')
    show('Sec. IV-C-2', 'stage 1 minus No distillation, Prior', prior['ad_stage1'] - prior['no_distillation'], 2, ' dB')
    show('Sec. IV-C-2', 'stage 1 minus No distillation at -12 / 6 dB',
         f"{ab['ad_stage1']['-12|96']['psnr'] - ab['no_distillation']['-12|96']['psnr']:.2f} / "
         f"{ab['ad_stage1']['6|96']['psnr'] - ab['no_distillation']['6|96']['psnr']:.2f} dB")
    show('Sec. IV-C-2', 'stage 2 minus stage 1, Avg.', avg['ad_stage2_esg_sc'] - avg['ad_stage1'], 2, ' dB')
    show('Sec. IV-C-2', 'stage 2 minus stage 1, Prior', prior['ad_stage2_esg_sc'] - prior['ad_stage1'], 2, ' dB')
    closed = (avg['ad_stage2_esg_sc'] - avg['no_distillation']) / (avg['esg_sc_teacher'] - avg['no_distillation'])
    show('Sec. IV-C-2', 'share of the No distillation to teacher gap closed (Avg.)', 100 * closed, 0, '%')

    # ------------------------------------------------------------------ Fig. 7 and Table III
    gap = D['snr_offset']['gap']
    for snr in (-12, -6, 0):
        show('Sec. IV-D-1, Fig. 7(a)', f'ESG-SC minus SwinJSCC-FT at {snr} dB, offsets -3 / 0 / +3',
             ' / '.join(f"{gap[f'{snr}|{o}']['estimate']:.2f}" for o in (-3, 0, 3)) + ' pp')
    sg = D['prior_shift']['gain']
    for snr in ('-12', '-6'):
        show('Sec. IV-D-1, Fig. 7(b)', f'thermal-ROI gain over uniform at {snr} dB, shift 0 / 1 / 2',
             ' / '.join(f"{sg[snr][k]['estimate']:.2f}" for k in '012') + ' dB')
    rt = D['robustness_table']
    s12 = rt['seeds_folds']['-12']
    for key, label in (('seedA_visual', 'Seed A'), ('seedB_visual', 'Seed B'), ('fold1_visual', 'Fold 1'), ('fold2_visual', 'Fold 2')):
        show('Table III', label, f'{s12[key][0]:.2f} & {interval(s12[key][1:3])}')
    for ch, label in (('rician', 'Rician'), ('rayleigh', 'Rayleigh')):
        f = rt['fading'][ch]['-12']
        show('Table III', label, f"{f['estimate']:.2f} & {interval(f['ci95'])}")

    # ------------------------------------------------------------------ Table IV and Sec. IV-E
    cpu, gpu = cx['cpu'], cx['gpu']
    acc12 = {'deepjscc': vis('deepjscc'), 'swinjscc_ft': vis('swinjscc_ft'), 'esg_sc_teacher': vis('esg_sc_teacher'),
             'esg_sc': vis('esg_sc')}
    rows = [('DeepJSCC', 'deepjscc_encoder', 'deepjscc_encoder', 'deepjscc'),
            ('SwinJSCC-FT', 'swinjscc_encoder', 'esg_sc_teacher_encoder', 'swinjscc_ft'),
            ('ESG-SC teacher', 'esg_sc_teacher_encoder', 'esg_sc_teacher_encoder', 'esg_sc_teacher'),
            ('ESG-SC', 'esg_sc_encoder', 'esg_sc_encoder', 'esg_sc')]
    for label, pkey, tkey, akey in rows:        # SwinJSCC-FT runs the SwinJSCC-base encoder timed for the teacher
        show('Table IV', f'{label}: params, GFLOPs, CPU ms, GPU ms, Acc.',
             f"{cpu[pkey]['params_M']:.2f} & {cpu[pkey]['gflops']:.1f} & {cpu[tkey]['ms']:.1f} & {gpu[tkey]['ms']:.1f} & {acc12[akey]:.1f}")
    d = cpu['gcs_decoder']
    show('Table IV', 'GCS decoder: params, GFLOPs, CPU ms, GPU ms',
         f"{d['params_M']:.2f} & {d['gflops']:.1f} & {d['ms']:.1f} & {gpu['gcs_decoder']['ms']:.1f}")
    st_, sw = cpu['esg_sc_encoder'], cpu['swinjscc_encoder']
    show('Sec. IV-E', 'ESG-SC parameters / SwinJSCC encoder', 100 * st_['params_M'] / sw['params_M'], 1, '%')
    show('Sec. IV-E', 'ESG-SC FLOPs / SwinJSCC encoder', 100 * st_['gflops'] / sw['gflops'], 1, '%')
    show('Sec. IV-E', 'frames per second on CPU / GPU', f"{1000 / st_['ms']:.0f} / {1000 / gpu['esg_sc_encoder']['ms']:.0f}")
    show('Sec. IV-E', 'speed-up over the SwinJSCC encoder on CPU / GPU',
         f"{cpu['esg_sc_teacher_encoder']['ms'] / st_['ms']:.1f} / {gpu['esg_sc_teacher_encoder']['ms'] / gpu['esg_sc_encoder']['ms']:.1f}")
    show('Sec. IV-E', 'ESG-SC minus DeepJSCC visual accuracy at -12 dB', vis('esg_sc') - vis('deepjscc'), 1, ' pp')
    if a.json:
        Path(a.json).write_text(json.dumps(OUT, indent=1, default=str))


if __name__ == '__main__':
    main()
