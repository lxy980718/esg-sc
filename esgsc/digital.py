# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Digital baseline of Sec. IV-A on the AWGN channel: WebP at the highest-rate 5G NR MCS that the SNR supports.

The RGB branch has k = cbar * N / 2 complex channel uses. At SNR gamma, the highest-rate CQI-table MCS m whose 10% BLER
threshold is at most gamma carries eta_m * k source bits, and the frame is WebP coded within floor(eta_m k / 8) bytes
(esgsc.webp, automatic resolution) and decoded to the frame size. Below the most robust threshold (-6.7 dB) no image
is delivered. This direct transmission gives the Digital reconstructions of Fig. 5 and the Digital PSNR; the Digital
accuracy of Figs. 3 and 4 and Table I comes from the measured WebP accuracy profile (scripts/digital_accuracy.py and
scripts/link_eval.py).
"""
import numpy as np

from esgsc.a2g import SE, TH
from esgsc import webp


def mcs_for_snr(snr_db):
    """Highest-rate MCS index whose threshold is at most snr_db, or None."""
    ok = [i for i, th in enumerate(TH) if snr_db >= th]
    return max(ok, key=lambda i: SE[i]) if ok else None


def budget_bits(snr_db, cbar, patches):
    m = mcs_for_snr(snr_db)
    if m is None:
        return None, None
    return m, cbar * patches / 2 * float(SE[m])


def reconstruct(rgb, snr_db, cbar, patches):
    """Return (PIL image or None, info) for one frame (PIL RGB image)."""
    m, bits = budget_bits(snr_db, cbar, patches)
    info = {"mcs_index": m, "spectral_efficiency": None if m is None else float(SE[m]),
            "threshold_db": None if m is None else float(TH[m]), "channel_uses": cbar * patches / 2,
            "budget_bits": bits, "budget_bytes": None if bits is None else int(bits // 8),
            "coded_bytes": None, "resolution": None, "quality": None, "image_delivered": False}
    if m is None:
        return None, info
    coded = webp.code_image(rgb, int(bits // 8), "auto")
    if coded is None:
        return None, info
    data, res, quality = coded
    rec = webp.decode(data, size=rgb.size)
    info.update(coded_bytes=len(data), resolution=list(res), quality=int(quality), image_delivered=True)
    if len(data) * 8 > bits:
        raise RuntimeError("WebP payload exceeds the MCS bit budget")
    return rec, info


def to_array(img):
    return np.asarray(img, dtype=np.float32) / 255.0
