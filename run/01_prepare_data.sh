#!/usr/bin/env bash
# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
# Frame index (738 frames of the Sycan Marsh subset matched to WildFireVQA), prior maps and raw-frame copies (Sec. IV-A).
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/build_index.py
python scripts/prepare_data.py
