#!/usr/bin/env bash
# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
# Print every table entry and result number of the paper and redraw Figs. 3, 4, 6 and 7 from paper_results/.
# CPU only, a few seconds.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-paper_results}
python paper_tools/paper_numbers.py --data "$DATA"
python paper_tools/figures.py --data "$DATA"
