# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Per-symbol fast fading of Sec. IV-D-2 (Table III): N_r-branch MRC with ideal CSI and unit-gain normalization.

Complex symbol j has unit average power. Branch b observes r_{j,b} = h_{j,b} z_j + w_{j,b} with w ~ CN(0, sigma_b^2),
sigma_b^2 = N_r / gamma, so that the mean post-combining SNR equals the nominal SNR gamma when E|h|^2 = 1. The receiver
combines and restores unit gain,

    zhat_j = h_j^H r_j / ||h_j||^2 = z_j + n_j,   n_j | h_j ~ CN(0, sigma_b^2 / ||h_j||^2),

so the decoder receives the AWGN input of Sec. II-B whose standardized noise of symbol j is multiplied by
g_j = sqrt(N_r / ||h_j||^2). The noise tensor is the one the AWGN path draws from the same noise seed, and the fading
coefficients come from a separate generator (esgsc.protocol.fading_seed); h == 1 therefore reproduces the AWGN
reconstruction exactly.

Rayleigh: h ~ CN(0, 1). Rician: h = sqrt(K/(K+1)) + sqrt(1/(K+1)) CN(0, 1) with the elevation-dependent K factor of
the A2G channel (esgsc.a2g), i.i.d. over symbols and branches.

Symbol pairing. ESG-SC: the transmitted real entries in row-major (patch, channel) order, consecutive pairs form one
symbol. SwinJSCC-FT: its channel pairs entry i with entry i + L/2 of the flattened latent; both halves carry the same
selected channels, so symbol m is the m-th transmitted position of the first half. The same fading seed gives both
codecs the same coefficient sequence.
"""
import math

import numpy as np
import torch

K0, K90 = 1.0, 15.0


def k_factor(theta_deg, k0=K0, k90=K90):
    """Rician K factor at elevation theta: K = K0 exp((2/pi) ln(K90/K0) theta)."""
    if not 0 <= theta_deg <= 90:
        raise ValueError("Elevation must be in [0, 90] degrees")
    return k0 * math.exp((2 / math.pi) * math.log(k90 / k0) * math.radians(theta_deg))


def draw_norm2(kind, n_r, k, generator, device, k_value=None, unit=False):
    """||h_j||^2 for k symbols (float64, shape (k,)). unit=True forces h == 1 on every branch (self-test)."""
    if kind not in ("rayleigh", "rician"):
        raise ValueError("kind must be rayleigh or rician")
    if int(n_r) != n_r or n_r < 1 or k < 1:
        raise ValueError("n_r and the symbol count must be positive integers")
    if unit:
        return torch.full((k,), float(n_r), dtype=torch.float64, device=device)
    re = torch.randn((n_r, k), generator=generator, device=device, dtype=torch.float64)
    im = torch.randn((n_r, k), generator=generator, device=device, dtype=torch.float64)
    cn = torch.complex(re, im) / math.sqrt(2.0)
    if kind == "rayleigh":
        h = cn
    else:
        if k_value is None or not k_value >= 0:
            raise ValueError("Rician fading needs a nonnegative K factor")
        kk = float(k_value)
        h = math.sqrt(kk / (kk + 1)) + math.sqrt(1 / (kk + 1)) * cn
    return (h.abs() ** 2).sum(0)


def symbol_scale(norm2, n_r):
    """Noise-amplitude multiplier g_j = sqrt(N_r / ||h_j||^2) after unit-gain MRC."""
    return torch.sqrt(float(n_r) / norm2)


def stats(norm2, n_r, snr_db):
    ratio = float((n_r / norm2).mean())            # mean noise variance relative to AWGN at the same mean SNR
    return {"n_r": int(n_r), "symbols": int(norm2.numel()), "mean_branch_gain": float(norm2.mean() / n_r),
            "noise_variance_ratio": ratio, "awgn_equivalent_snr_db": float(snr_db) - 10 * math.log10(ratio)}


def esg_noise(noise, mask, g_sym):
    """Scale the standardized AWGN noise per complex symbol of an ESG-SC latent (B, L, C)."""
    sel = mask.expand_as(noise).bool()
    if int(sel.sum()) != 2 * g_sym.numel():
        raise ValueError("Transmitted real entries and symbol count disagree")
    g = torch.ones_like(noise)
    g[sel] = g_sym.to(noise.dtype).repeat_interleave(2)
    return noise * g


def swinjscc_symbol_scale(mask, g_sym):
    """g per complex symbol of the SwinJSCC channel pairing (length L/2, float32, 1 where idle)."""
    flat = mask.reshape(-1)
    half = flat.numel() // 2
    first, second = flat[:half].bool(), flat[half:].bool()
    if flat.numel() % 2 or not torch.equal(first, second):
        raise ValueError("The SwinJSCC pairing would mix transmitted and idle entries")
    idx = torch.nonzero(first).flatten()
    if idx.numel() != g_sym.numel():
        raise ValueError("Transmitted symbols and fading coefficients disagree")
    g = torch.ones(half, dtype=torch.float32, device=mask.device)
    g[idx] = g_sym.to(torch.float32)
    return g


def swinjscc_channel(channel, feature, snr, avg_pwr, g_half):
    """SwinJSCC Channel.forward(feature, snr, avg_pwr) on its AWGN branch with per-symbol scaled noise.

    Only the noise layer is replaced, by the same two torch.normal calls followed by the per-symbol scaling; every other
    operation is the original method, so g_half == 1 reproduces the original output exactly.
    """
    def layer(input_layer, std, name=None):
        device = input_layer.get_device() if input_layer.is_cuda else input_layer.device
        noise_real = torch.normal(mean=0.0, std=std, size=np.shape(input_layer), device=device)
        noise_imag = torch.normal(mean=0.0, std=std, size=np.shape(input_layer), device=device)
        noise = noise_real * g_half + 1j * (noise_imag * g_half)
        return input_layer + noise

    channel.gaussian_noise_layer = layer
    try:
        return channel.forward(feature, snr, avg_pwr)
    finally:
        del channel.gaussian_noise_layer
