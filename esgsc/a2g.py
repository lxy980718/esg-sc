# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""A2G channel (Sec. II-B) and MCS table used for the link-level evaluation (Sec. IV-B), as in the companion paper.

Al-Hourani LoS probability with excess losses, Rician fading with the elevation-dependent factor of You and Zhang for
the LoS link, Rayleigh fading for the NLoS link, MRC over N_r antennas at the GCS, block fading per frame.
MCS: 5G NR CQI table (64QAM, thresholds at 10% BLER) plus repetition-coded extensions of the most robust MCS for the
short RSD packet.
"""
import math

import numpy as np

SE = np.array([0.1523, 0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766, 1.9141, 2.4063, 2.7305, 3.3223,
               3.9023, 4.5234, 5.1152, 5.5547])
TH = np.array([-6.7, -4.7, -2.3, 0.2, 2.4, 4.3, 5.9, 8.1, 10.3, 11.7, 14.1, 16.3, 18.7, 21.0, 22.7])
# repetition-coded extensions of the most robust MCS (rate / r, threshold - 10 log10 r), for short packets
REP = [(SE[0] / r, TH[0] - 10 * math.log10(r)) for r in (2, 4, 8, 16)]
ENV = {"suburban": (4.88, 0.43, 0.1, 21.0), "urban": (9.61, 0.16, 1.0, 20.0), "rural": (0.1, 0.75, 0.0, 15.0)}


def snr_samples(d_m, h_m, env, p_dbm, w_hz, nf_db, fc_hz, nr, n, rng):
    """n instantaneous received SNRs (dB) at horizontal distance d_m and altitude h_m; also the LoS probability and the
    elevation angle (degrees)."""
    a, b, eta_l, eta_n = ENV[env]
    th = math.degrees(math.atan2(h_m, d_m))
    p_los = 1.0 / (1.0 + a * math.exp(-b * (th - a)))
    d3 = math.hypot(d_m, h_m)
    fspl = 20 * math.log10(4 * math.pi * fc_hz * d3 / 3e8)
    noise = -174 + 10 * math.log10(w_hz) + nf_db
    los = rng.random(n) < p_los
    k = 1.0 * math.exp((2 / math.pi) * math.log(15.0) * math.radians(th))   # You-Zhang K(theta), 0..11.8 dB
    g = np.zeros(n)
    for _ in range(nr):
        s = np.sqrt(k / (k + 1)) + np.sqrt(1 / (2 * (k + 1))) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        r = np.sqrt(0.5) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        g += np.where(los, np.abs(s) ** 2, np.abs(r) ** 2)
    mean_db = np.where(los, p_dbm - fspl - eta_l - noise, p_dbm - fspl - eta_n - noise)
    return mean_db + 10 * np.log10(g), p_los, th
