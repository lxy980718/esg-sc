# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Official SwinJSCC (base, w/ SA&RA, high resolution, AWGN, MSE) for the SwinJSCC and SwinJSCC-FT baselines (Sec. IV-A).

The network keeps its content-adaptive channel mask, which the receiver knows. The channel noise level and the SNR fed
to the modulation networks are separated: the official model conditions on the SNR clipped to its training range
(esgsc.protocol.condition_snr), and SwinJSCC-FT conditions on the true SNR.
"""
import numpy as np
import torch
import torch.nn as nn

from esgsc.paths import add_swinjscc_to_path, swinjscc_ckpt

add_swinjscc_to_path()
from net.network import SwinJSCC  # noqa: E402

MODEL = "SwinJSCC_w/_SAandRA"
RATES = (32, 64, 96, 128, 192)          # bottleneck channels; CBR = C / (2 * 3 * 16 * 16)
TRAIN_SNRS = (1, 4, 7, 10, 13)


def cbr(C):
    return C / (2 * 3 * 16 * 16)


class _Args:
    model = MODEL
    channel_type = "awgn"
    multiple_snr = "1,4,7,10,13"
    C = "32,64,96,128,192"
    distortion_metric = "MSE"
    trainset = "DIV2K"
    model_size = "base"


def _config(device):
    class config:
        pass
    config.device = device
    config.CUDA = True
    config.pass_channel = True
    config.logger = None
    config.norm = False
    config.downsample = 4
    config.encoder_kwargs = dict(model=MODEL, img_size=(256, 256), patch_size=2, in_chans=3, embed_dims=[128, 192, 256, 320],
                                 depths=[2, 2, 6, 2], num_heads=[4, 6, 8, 10], C=None, window_size=8, mlp_ratio=4.,
                                 qkv_bias=True, qk_scale=None, norm_layer=nn.LayerNorm, patch_norm=True)
    config.decoder_kwargs = dict(model=MODEL, img_size=(256, 256), embed_dims=[320, 256, 192, 128], depths=[2, 6, 2, 2],
                                 num_heads=[10, 8, 6, 4], C=None, window_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                                 norm_layer=nn.LayerNorm, patch_norm=True)
    return config


def load(ckpt=None, device="cuda:0"):
    """Official SwinJSCC with its pretrained weights (SwinJSCC-FT loads its fine-tuned state on top)."""
    net = SwinJSCC(_Args(), _config(torch.device(device)))
    net.load_state_dict(torch.load(ckpt or swinjscc_ckpt(), map_location="cpu"), strict=True)
    return net.to(device).eval()


@torch.no_grad()
def transmit(net, x, snr_db, C, snr_mod=None, seed=0):
    """x: (1, 3, H, W) in [0, 1], H and W multiples of 128. AWGN at snr_db; modulation networks conditioned on snr_mod.
    Returns the reconstruction (1, 3, H, W) and its PSNR (dB)."""
    _, _, H, W = x.shape
    if (H, W) != (net.H, net.W):
        net.encoder.update_resolution(H, W)
        net.decoder.update_resolution(H // 16, W // 16)
        net.H, net.W = H, W
    snr_in = snr_db if snr_mod is None else snr_mod
    torch.manual_seed(seed)
    feature, mask = net.encoder(x, snr_in, C, MODEL)
    avg_pwr = torch.sum(feature ** 2) / mask.sum()
    noisy = net.channel.forward(feature, snr_db, avg_pwr) * mask
    rec = net.decoder(noisy, snr_in, MODEL).clamp(0., 1.)
    mse = torch.mean((rec - x) ** 2).item()
    return rec, 10 * np.log10(1.0 / max(mse, 1e-12))
