#!/usr/bin/env bash
# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
# Official SwinJSCC code (not redistributed here) at the commit used in the paper, plus a two-line device fix in
# net/encoder.py so that the attention mask is built on the device of the model (needed for CPU runs, e.g. the CPU
# latency of Table IV; GPU results are unchanged).
set -euo pipefail
cd "$(dirname "$0")/.."
if [ ! -d third_party/SwinJSCC ]; then
  git clone https://github.com/semcomm/SwinJSCC third_party/SwinJSCC
fi
git -C third_party/SwinJSCC checkout a6d0e6d
sed -i.orig \
  -e 's/img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1/img_mask = torch.zeros((1, H, W, 1), device=self.norm1.weight.device)  # 1 H W 1/' \
  -e 's/self.attn_mask = attn_mask.cuda()/self.attn_mask = attn_mask/' \
  third_party/SwinJSCC/net/encoder.py
mkdir -p checkpoints
if [ ! -f checkpoints/SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model ]; then
  echo "Download the pretrained SwinJSCC_w/_SAandRA model (HR images, AWGN, PSNR) from the link in the SwinJSCC README"
  echo "and save it as checkpoints/SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model"
fi
