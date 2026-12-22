# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""DeepJSCC baseline (Sec. IV-A), the convolutional codec of Bourtsoulatze et al., trained on the same data as ESG-SC.

Five convolutional layers with PReLU, two stride-2 downsamplings, c output channels at 1/4 resolution, average power
normalization, CBR = c / (2 * 3 * 16). Trained with random SNRs and without an SNR input. c = 6 gives CBR 1/16.
"""
import torch
import torch.nn as nn


class DeepJSCC(nn.Module):
    def __init__(self, c=3):
        super().__init__()
        self.c = c
        self.enc = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.PReLU(), nn.Conv2d(16, 32, 5, 2, 2), nn.PReLU(),
            nn.Conv2d(32, 32, 5, 1, 2), nn.PReLU(), nn.Conv2d(32, 32, 5, 1, 2), nn.PReLU(), nn.Conv2d(32, c, 5, 1, 2))
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(c, 32, 5, 1, 2), nn.PReLU(), nn.ConvTranspose2d(32, 32, 5, 1, 2), nn.PReLU(),
            nn.ConvTranspose2d(32, 32, 5, 1, 2), nn.PReLU(), nn.ConvTranspose2d(32, 16, 5, 2, 2, output_padding=1), nn.PReLU(),
            nn.ConvTranspose2d(16, 3, 5, 2, 2, output_padding=1), nn.Sigmoid())

    def forward(self, x, snr_db, noise=None):
        z = self.enc(x)
        p = z.pow(2).flatten(1).mean(1).clamp_min(1e-8)[:, None, None, None]
        z = z / torch.sqrt(2 * p)                                     # unit power per complex symbol
        sigma = torch.sqrt(1.0 / (2 * 10 ** (snr_db.float() / 10)))[:, None, None, None]
        if noise is None:
            noise = torch.randn_like(z)
        return self.dec(z + sigma * noise)


def cbr(c):
    return c / (2 * 3 * 16)
