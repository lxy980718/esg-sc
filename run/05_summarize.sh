#!/usr/bin/env bash
# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
# Rebuild the files of paper_results/ from the per-frame rows (CPU), then measure the complexity of Table IV.
# WEBP_RECORDS: per-frame accuracy of WebP-coded frames from the companion RSD pipeline (see scripts/digital_accuracy.py).
set -euo pipefail
cd "$(dirname "$0")/.."
RESULTS=${RESULTS:-results}
OUT=${OUT:-results/paper_results}
python scripts/summarize_curves.py --results_dir "$RESULTS" --out "$OUT" --webp_records "${WEBP_RECORDS:?set WEBP_RECORDS}" \
    ${WEBP_RECORDS_QWEN3:+--webp_records_qwen3 "$WEBP_RECORDS_QWEN3"}
python scripts/link_eval.py --means "$OUT/awgn_means.json" --out "$OUT"
python scripts/summarize_comparisons.py --results_dir "$RESULTS" --out "$OUT"
python scripts/summarize_robustness.py --results_dir "$RESULTS" --out "$OUT"
python scripts/summarize_ablations.py --results_dir "$RESULTS" --out "$OUT"
python scripts/complexity.py --device cpu --threads 4 --out "$OUT/complexity_cpu.json"
python scripts/complexity.py --device cuda --out "$OUT/complexity_gpu.json"
