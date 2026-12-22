# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Cross-fold evaluation of one scheme on the held-out frames (Sec. IV): reconstruction, PSNR metrics and MLLM answers.

Schemes (--codec):
  student      ESG-SC: lightweight UAV encoder (Sec. III-D-3) + GCS decoder of the ESG-SC teacher
  teacher      ESG-SC teacher (also the w/o STP models, recognized from the checkpoint)
  swinjscc     official SwinJSCC (conditioning SNR clipped to its 1-13 dB training range)
  swinjscc_ft  SwinJSCC-FT (fine-tuned on the training fold)
  deepjscc     DeepJSCC
  digital      Digital: WebP at the highest-rate NR MCS that the SNR supports (reconstructions and PSNR, Fig. 5)
  none         uncompressed RGB frame (reference answers)
For every frame, operating point (SNR, cbar) and case, the row stores the whole-frame PSNR, the PSNR of the
prior-defined regions (a_i >= 0.5, Sec. IV-A) and of the thermal ROI (raw temperature >= 200 C), and the per-question
answers of the frozen MLLM (accuracy (11)) for two prompts: 'jscc' (RGB image only) and 'jscc_rsdg' (RGB image and the
rendered RSD context (8)); the learned question gate of the gated accuracy is applied downstream
(scripts/summarize_curves.py).
Cases: noise realization index, conditioning-SNR offset (Fig. 7(a)), shared prior shift (Fig. 7(b)) and the channel
(AWGN, or per-symbol Rician / Rayleigh fading with N_r-branch MRC, Table III).
Rows go to <results_dir>/eval/<tag>_s<i>of<n>.jsonl; an interrupted run resumes and skips the rows already written.
"""
import argparse
import json
import os
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from esgsc.protocol import (array_hash, checkpoint_no_prior, condition_snr, fading_seed, noise_seed,  # noqa: E402
                              shift_prior, thermal_roi)

L_RGB = 'RGB aerial image'
RSD_LAYERS = ('global', 'fractions', 'hotspots', 'grid')
# Rician K factor of the A2G model (esgsc.fading.k_factor) at the elevation of the distance whose mean link SNR equals
# the SNR (25.95, 13.4 and 7.35 km, i.e. 0.221, 0.428 and 0.779 degrees), rounded to four decimals (Table III: -12 dB)
K_BY_SNR = {-12: 1.0067, -6: 1.0129, 0: 1.0237}


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--codec', required=True,
                    choices=['student', 'teacher', 'swinjscc', 'swinjscc_ft', 'deepjscc', 'digital', 'none'])
    for f in (1, 2):
        ap.add_argument(f'--teacher{f}', help=f'ESG-SC teacher / SwinJSCC-FT / DeepJSCC checkpoint trained without fold {f}')
        ap.add_argument(f'--student{f}', help=f'ESG-SC student checkpoint trained without fold {f}')
    ap.add_argument('--alloc', default='prior', choices=['prior', 'uniform', 'three'],
                    help='PGA (20), uniform allocation, or three-level ROI pattern')
    ap.add_argument('--kappa', type=float, default=16.)
    ap.add_argument('--tau', type=float, default=.5)
    ap.add_argument('--points', default='-12:96,-9:96,-6:96,-3:96,0:96,3:96,6:96,9:96,-6:16,-6:32,-6:64,-6:192',
                    help='comma-separated SNR:cbar operating points (cbar 96 = CBR 1/16)')
    ap.add_argument('--folds', default='1,2')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--results_dir', required=True)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--mllm', default='Qwen/Qwen2.5-VL-7B-Instruct', help='or Qwen/Qwen3-VL-8B-Instruct')
    ap.add_argument('--no_mllm', action='store_true', help='reconstruction metrics only')
    ap.add_argument('--noise_seeds', default='0', help='noise realization indices (esgsc.protocol.noise_seed)')
    ap.add_argument('--snr_offsets', default='0', help='conditioning-SNR offsets in dB, e.g. -3,0,3 (Fig. 7(a))')
    ap.add_argument('--prior_shifts', default='0:0', help='dx:dy shared prior shifts in latent patches (Fig. 7(b))')
    ap.add_argument('--channels', default='awgn', help='awgn, rician, rayleigh (Table III)')
    ap.add_argument('--n_r', type=int, default=4, help='receive branches for the fading channels')
    ap.add_argument('--save_recon', default='', help='comma-separated frame keys whose reconstructions are saved')
    ap.add_argument('--frames', default='', help='comma-separated frame keys, default all test frames')
    ap.add_argument('--max_frames', type=int, default=0, help='limit per shard (smoke runs)')
    return ap


def parse_unique(text, parse, name):
    values = [parse(s) for s in text.split(',')]
    if not values or len(set(values)) != len(values):
        raise ValueError(f'{name} must be nonempty and contain no duplicates')
    return values


def row_key(r):
    return (r['frame'], r['snr'], r['cbar'], r['noise_seed_index'], r['snr_offset_db'], r['prior_dx_patches'],
            r['prior_dy_patches'], r['channel'], r['cond'])


class Codec:
    """One scheme for both folds. Both ends use the same (possibly offset) conditioning SNR and the same prior."""

    def __init__(self, a):
        import torch
        from esgsc.alloc import allocate, three_level, uniform
        from esgsc.model import Student, Teacher, awgn, channel_mask
        self.torch, self.a, self.kind, self.models = torch, a, a.codec, {}
        self.allocate, self.three_level, self.uniform = allocate, three_level, uniform
        self.Teacher, self.awgn, self.channel_mask = Teacher, awgn, channel_mask
        self.no_prior = False
        if self.kind in ('swinjscc', 'swinjscc_ft'):
            from esgsc import swinjscc as J
            self.J = J
        if self.kind == 'swinjscc':
            self.net = J.load()
            return
        if self.kind in ('digital', 'none'):
            return
        modes = []
        for fold in a.folds:
            payload = torch.load(getattr(a, f'teacher{fold}'), map_location='cpu', weights_only=False)
            state = payload['model']
            if self.kind == 'swinjscc_ft':
                net = J.load()
                net.load_state_dict(state)
                self.models[fold] = net.eval()
                continue
            if self.kind == 'deepjscc':
                from esgsc.deepjscc import DeepJSCC
                net = DeepJSCC(state['enc.8.weight'].shape[0]).cuda()
                net.load_state_dict(state)
                self.models[fold] = net.eval()
                continue
            modes.append(checkpoint_no_prior(payload))
            teacher = Teacher(pretrained=None).cuda().eval()
            teacher.load_state_dict(state)
            enc, dec = teacher, teacher
            if self.kind == 'student':
                sp = torch.load(getattr(a, f'student{fold}'), map_location='cpu', weights_only=False)
                modes.append(checkpoint_no_prior(sp))
                enc = Student().cuda().eval()
                enc.load_state_dict(sp['student'])
                if 'decoder' in sp:                      # decoder copy adapted in AD stage 2
                    dec = Teacher(pretrained=None).cuda().eval()
                    dec.load_state_dict(sp['decoder'])
            self.models[fold] = (enc, dec)
        if modes and len(set(modes)) != 1:
            raise ValueError('Teacher and student checkpoints disagree on the w/o STP mode')
        self.no_prior = bool(modes and modes[0])

    def alloc(self, a_map, snr_mod, cbar):
        """Allocator Pi (12): PGA (20) with kappa, or the uniform / three-level references; w/o STP is uniform."""
        if self.no_prior or self.a.alloc == 'uniform':
            return self.uniform(*a_map.shape, cbar)
        if self.a.alloc == 'prior':
            return self.allocate(a_map, snr_mod, cbar, self.a.kappa)
        return self.three_level(a_map, cbar, self.a.tau)

    def transmit(self, fold, x, a_map, snr, cbar, seed, offset, channel='awgn', fseed=None, k_value=None):
        """Reconstruction (7) of x at the true SNR `snr`; the conditioning SNR includes the offset."""
        torch, n_r = self.torch, self.a.n_r
        from esgsc import fading as FD
        info = {}
        with torch.no_grad():
            H, W = x.shape[2:]
            if self.kind == 'none':
                return x, {'snr_mod': None}
            if self.kind == 'digital':
                from esgsc import digital as DG
                rgb = Image.fromarray((x[0].permute(1, 2, 0).cpu().numpy() * 255. + .5).astype(np.uint8))
                img, dinfo = DG.reconstruct(rgb, snr, cbar, (H // 16) * (W // 16))
                rec = None if img is None else torch.from_numpy(DG.to_array(img)).permute(2, 0, 1)[None].to(x.device)
                return rec, {'snr_mod': None, 'digital': dinfo}
            mod = condition_snr('official' if self.kind == 'swinjscc' else self.kind, snr, offset)
            if self.kind in ('swinjscc', 'swinjscc_ft'):
                net = self.net if self.kind == 'swinjscc' else self.models[fold]
                if (H, W) != (net.H, net.W):
                    net.encoder.update_resolution(H, W)
                    net.decoder.update_resolution(H // 16, W // 16)
                    net.H, net.W = H, W
                torch.manual_seed(seed)
                feature, mask = net.encoder(x, mod, int(cbar), self.J.MODEL)
                total = int(mask.sum().item())
                if total != int(cbar) * (H // 16) * (W // 16):
                    raise RuntimeError('SwinJSCC selected budget differs from the requested rate')
                power = (feature ** 2).sum() / mask.sum()
                if channel == 'awgn':
                    noisy = net.channel.forward(feature, snr, power) * mask
                else:
                    gen_h = torch.Generator(device=x.device).manual_seed(fseed)
                    norm2 = FD.draw_norm2(channel, n_r, total // 2, gen_h, x.device, k_value)
                    g_half = FD.swinjscc_symbol_scale(mask, FD.symbol_scale(norm2, n_r))
                    noisy = FD.swinjscc_channel(net.channel, feature, snr, power, g_half) * mask
                    info['fading'] = FD.stats(norm2, n_r, snr)
                rec = net.decoder(noisy, mod, self.J.MODEL).float().clamp(0, 1)
                c = mask.sum(dim=-1).cpu().numpy()
            elif self.kind == 'deepjscc':
                if channel != 'awgn':
                    raise ValueError('The fading evaluation covers ESG-SC and SwinJSCC-FT')
                torch.manual_seed(seed)
                net = self.models[fold]
                rec = net(x, torch.tensor([float(snr)], device=x.device)).float().clamp(0, 1)
                total = int(net.c * (H // 4) * (W // 4))
                c = np.full(a_map.shape, 16 * net.c, dtype=np.int64)
            else:
                enc, dec = self.models[fold]
                if isinstance(enc, self.Teacher):
                    enc.set_resolution(H, W)
                dec.set_resolution(H, W)
                c = self.alloc(a_map, mod, cbar)
                total = int(c.sum())
                if total != int(round(cbar * c.size)):
                    raise RuntimeError('The allocation does not meet the budget (2)')
                dev = x.device
                ct = torch.from_numpy(c).to(dev).flatten()[None]
                pt = torch.from_numpy(a_map).to(dev).flatten()[None].float()
                st_mod = torch.tensor([float(mod)], device=dev)
                st_noise = torch.tensor([float(snr)], device=dev)
                cb = torch.tensor([float(cbar)], device=dev)
                y = enc.encode(x, st_mod, cb, pt, ct)
                generator = torch.Generator(device=dev).manual_seed(seed)
                noise = torch.randn(y.shape, device=dev, generator=generator)
                mask = self.channel_mask(ct)
                if channel != 'awgn':
                    gen_h = torch.Generator(device=dev).manual_seed(fseed)
                    norm2 = FD.draw_norm2(channel, n_r, total // 2, gen_h, dev, k_value)
                    noise = FD.esg_noise(noise, mask, FD.symbol_scale(norm2, n_r))
                    info['fading'] = FD.stats(norm2, n_r, snr)
                rx, _ = self.awgn(y, mask, st_noise, noise)
                rec = dec.decode(rx, st_mod, cb, pt, ct).float().clamp(0, 1)
            patches = (H // 16) * (W // 16)
            info.update(snr_mod=mod, budget_real=int(total), channel_uses=int(total // 2),
                        cbar_actual=total / patches, cbr_actual=(total / 2) / (3 * H * W), allocation_sha256=array_hash(c))
            return rec, info


def psnr(mse):
    return None if mse is None else round(float(-10 * np.log10(max(mse, 1e-12))), 3)


def main():
    ap = parser()
    a = ap.parse_args()
    a.folds = parse_unique(a.folds, int, 'folds')
    a.points = parse_unique(a.points, lambda s: (int(s.split(':')[0]), float(s.split(':')[1])), 'points')
    a.noise_indices = parse_unique(a.noise_seeds, int, 'noise_seeds')
    a.offsets = parse_unique(a.snr_offsets, int, 'snr_offsets')
    a.shifts = parse_unique(a.prior_shifts, lambda s: tuple(int(v) for v in s.split(':')), 'prior_shifts')
    a.channel_list = parse_unique(a.channels, str, 'channels')
    if a.codec not in ('student', 'teacher') and a.shifts != [(0, 0)]:
        ap.error('prior shifts apply to ESG-SC only')
    if a.codec in ('deepjscc', 'digital', 'none') and a.offsets != [0]:
        ap.error(f'{a.codec} has no SNR conditioning')
    si, shards = map(int, a.shard.split('/'))
    import torch
    from esgsc.paths import fold_frames, load_index, flame3_dir
    from esgsc.prior import prior_map
    from esgsc.rsd import data, rules
    from esgsc.rsd import rsd as R
    cfg = R.RSDConfig(layers=RSD_LAYERS, max_loc=True, text_style=3)
    fold_of = {}
    for fold in a.folds:
        for frame in fold_frames(fold)[1]:
            fold_of[frame['key']] = fold
    keep = set(filter(None, a.frames.split(',')))
    index = [e for e in load_index() if e['key'] in fold_of and (not keep or e['key'] in keep)]
    if a.max_frames:
        index = index[:a.max_frames * shards]
    frames = [e for i, e in enumerate(index) if i % shards == si]
    root = Path(flame3_dir())
    wf = None if a.no_mllm else data.load_wfvqa()
    codec = Codec(a)
    sc = None
    if not a.no_mllm:
        from esgsc.rsd.mllm import MCScorer
        sc = MCScorer(a.mllm, dtype='fp16', device_map='cuda:0')
    out_dir = Path(a.results_dir) / 'eval'
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'{a.tag}_s{si}of{shards}.jsonl'
    done = set()
    if path.exists():
        with path.open() as f:
            done = {row_key(json.loads(line)) for line in f if line.strip()}
    save = set(filter(None, a.save_recon.split(',')))
    if save:
        (Path(a.results_dir) / 'recon').mkdir(parents=True, exist_ok=True)
    cases = list(product(a.noise_indices, a.offsets, a.shifts, a.channel_list))
    conditions = [('psnr', False)] if a.no_mllm else [('jscc', False), ('jscc_rsdg', True)]
    t0 = time.time()
    with path.open('a') as handle:
        for n, e in enumerate(frames):
            t = data.read_tiff(root / e['tiff'])
            rgb = Image.open(root / e['rgb']).convert('RGB')
            if rgb.size != (t.shape[1], t.shape[0]):
                rgb = rgb.resize((t.shape[1], t.shape[0]), Image.Resampling.LANCZOS)
            H, W = t.shape
            x = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.).permute(2, 0, 1)[None].cuda()
            decoded, rsd_bits = R.encode_rsd(t, e['agl_m'], cfg)             # RSD packet (Sec. II-A)
            original_prior = prior_map(decoded, H // 16, W // 16)             # STP (17)
            prior_roi = np.kron(original_prior >= .5, np.ones((16, 16), dtype=bool)).astype(bool)
            roi, finite = thermal_roi(t)
            prior_mask, roi_mask = torch.from_numpy(prior_roi).cuda(), torch.from_numpy(roi).cuda()
            text = R.rsd_text(decoded)                                        # Gamma(.) of (8)
            qlist = None if wf is None else [dict(question_id=k, question=v['question'], options=v['options'],
                                                  answer=v['answer'], category=v['category'])
                                             for k, v in wf[(e['unit'], e['image_id'])].items()]
            for snr, cbar in a.points:
                for ni, offset, (dx, dy), channel in cases:
                    base = {'frame': e['key'], 'fold': fold_of[e['key']], 'snr': snr, 'cbar': cbar,
                            'noise_seed_index': ni, 'snr_offset_db': offset, 'prior_dx_patches': dx,
                            'prior_dy_patches': dy, 'channel': channel}
                    todo = [(cond, ctx) for cond, ctx in conditions if row_key(dict(base, cond=cond)) not in done]
                    if not todo:
                        continue
                    used_prior = np.zeros_like(original_prior) if codec.no_prior else shift_prior(original_prior, dx, dy)
                    seed = noise_seed(e['key'], snr, cbar, ni)
                    fseed = fading_seed(e['key'], snr, cbar, channel) if channel != 'awgn' else None
                    k_value = None
                    if channel == "rician":
                        k_value = K_BY_SNR[snr]
                    rec, info = codec.transmit(fold_of[e['key']], x, used_prior, snr, cbar, seed, offset,
                                               channel, fseed, k_value)
                    metrics = {k: None for k in ('mse', 'psnr', 'psnr_fire', 'psnr_prior', 'psnr_thermal_roi')}
                    im = None
                    if rec is not None:
                        se = ((rec - x) ** 2).mean(dim=1)[0]
                        mse = float(se.mean().item())
                        mse_prior = float(se[prior_mask].mean().item()) if prior_roi.any() else None
                        mse_roi = float(se[roi_mask].mean().item()) if roi.any() else None
                        metrics = {'mse': mse, 'psnr': psnr(mse), 'psnr_fire': psnr(mse_prior),
                                   'psnr_prior': psnr(mse_prior), 'psnr_thermal_roi': psnr(mse_roi)}
                        im = Image.fromarray((rec[0].permute(1, 2, 0).cpu().numpy() * 255. + .5).astype(np.uint8))
                        if e['key'] in save:
                            im.save(Path(a.results_dir) / 'recon' /
                                    f'{a.tag}__{e["key"].replace("/", "__")}__{snr}_{cbar:g}_{channel}.png')
                    for cond, with_context in todo:
                        rows = []
                        if sc is not None and im is not None:
                            context = text if with_context else None
                            scored = sc.score([im], [L_RGB], context, qlist)
                            rows = [{'q': q['question_id'], 'p': r['pred_idx'],
                                     'c': int(rules.norm_ans(r['pred']) == rules.norm_ans(q['answer'])),
                                     'ok': int(r['finite'])} for q, r in zip(qlist, scored)]
                        row = dict(base, cond=cond, codec=a.codec, no_thermal_prior=codec.no_prior,
                                   alloc='uniform' if codec.no_prior else a.alloc, kappa=a.kappa,
                                   noise_seed=seed, fading_seed=fseed, k_factor=k_value, n_r=a.n_r,
                                   prior_sha256=array_hash(used_prior), image_delivered=rec is not None,
                                   prior_roi_pixels=int(prior_roi.sum()), thermal_roi_pixels=int(roi.sum()),
                                   thermal_roi_finite_pixels=int(finite.sum()), thermal_roi_valid=bool(roi.any()),
                                   rsd_bits=rsd_bits, mllm=None if sc is None else a.mllm,
                                   **metrics, **info, rows=rows)
                        handle.write(json.dumps(row, allow_nan=False) + '\n')
                        handle.flush()
                        done.add(row_key(row))
            print(f'[frame {n + 1}/{len(frames)}] {e["key"]} {time.time() - t0:.0f}s', flush=True)
    print('WROTE', path, flush=True)


if __name__ == '__main__':
    main()
