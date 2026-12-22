# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Frozen vision encoder of Qwen2.5-VL-7B and the prior-weighted perceptual loss (23) of Sec. III-E-1.

Only the vision tower is loaded from the local Hugging Face snapshot. The image preprocessing of the Qwen2-VL processor
(normalization, temporal duplication, 14x14 patches grouped by 2x2 merge windows) is re-implemented in torch so that
gradients flow from the vision features back to the reconstructed image.
"""
import json
import os

import torch

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
P, M, T = 14, 2, 2


def patchify(x):
    """x: (B, 3, H, W) normalized, H and W multiples of 28 -> (B*gh*gw, 3*2*14*14) patches and grid_thw (B, 3)."""
    B, C, H, W = x.shape
    gh, gw = H // P, W // P
    x = x.unsqueeze(1).expand(B, T, C, H, W).reshape(B, 1, T, C, gh // M, M, P, gw // M, M, P)
    x = x.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    flat = x.reshape(B * gh * gw, C * T * P * P)
    grid = torch.tensor([[1, gh, gw]] * B, device=x.device)
    return flat, grid


class QwenVision(torch.nn.Module):
    """Visual tokens V_s(.) of the frozen MLLM vision encoder (fp16)."""

    def __init__(self, model_id="Qwen/Qwen2.5-VL-7B-Instruct", dtype=torch.float16, device="cuda"):
        super().__init__()
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        from transformers import AutoConfig
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
        path = snapshot_download(model_id, local_files_only=True)
        cfg = AutoConfig.from_pretrained(path).vision_config
        cfg._attn_implementation = "sdpa"
        vis = Qwen2_5_VisionTransformerPretrainedModel._from_config(cfg, torch_dtype=dtype)
        wmap = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        sd = {}
        for f in sorted({f for k, f in wmap.items() if k.startswith("visual.")}):
            with safe_open(os.path.join(path, f), framework="pt") as fh:
                for k in fh.keys():
                    if k.startswith("visual."):
                        sd[k[len("visual."):]] = fh.get_tensor(k)
        missing, unexpected = vis.load_state_dict(sd, strict=False)
        assert not missing, f"missing vision weights: {missing[:5]}"
        self.vis = vis.to(device).eval()
        for p in self.vis.parameters():
            p.requires_grad_(False)
        self.dtype = dtype
        self.register_buffer("mean", torch.tensor(MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD, device=device).view(1, 3, 1, 1))

    def forward(self, x):
        """x: (B, 3, H, W) in [0, 1] (cropped to multiples of 28 by the caller). Returns (B, n_tokens, D) features."""
        B = x.shape[0]
        flat, grid = patchify((x - self.mean) / self.std)
        out = self.vis(flat.to(self.dtype), grid_thw=grid)
        if not torch.is_tensor(out):
            out = out[0] if isinstance(out, (tuple, list)) else out.last_hidden_state
        return out.reshape(B, -1, out.shape[-1]).float()


def vision_loss(vis, rec, ref, prior=None, lam_a=4.0):
    """Perceptual loss (23): 1 - cosine similarity of the merged visual tokens, weighted by 1 + lam_a * a_s with the prior
    resized to the 28x28-pixel token grid by area interpolation; the input is center-cropped to multiples of 28 pixels
    and the sums are pooled over the batch."""
    H, W = rec.shape[2] // 28 * 28, rec.shape[3] // 28 * 28
    oy, ox = (rec.shape[2] - H) // 2, (rec.shape[3] - W) // 2
    rec, ref = rec[:, :, oy:oy + H, ox:ox + W], ref[:, :, oy:oy + H, ox:ox + W]
    fr = vis(rec)
    with torch.no_grad():
        ft = vis(ref)
    d = 1 - torch.nn.functional.cosine_similarity(fr, ft, dim=-1)               # (B, n_tokens)
    if prior is None:
        return d.mean()
    w = torch.nn.functional.interpolate(prior[:, None], size=(H // 28, W // 28), mode="area").flatten(1)
    w = 1 + lam_a * w
    return (d * w).sum() / w.sum()
