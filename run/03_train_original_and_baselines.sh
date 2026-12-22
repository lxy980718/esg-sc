#!/usr/bin/env bash
# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
# Models of the earlier training run of Sec. IV-A (Table II, Figs. 5, 6(b), 7 and the fading rows of Table III), the No distillation
# variant of Table II, and the baselines SwinJSCC-FT and DeepJSCC (Sec. IV-A).
set -euo pipefail
cd "$(dirname "$0")/.."
COMMON="--batch 32 --vis_sub 16 --amp bf16"
for F in 1 2; do
  python scripts/train_teacher.py --fold $F --iters 15000 $COMMON --out runs/teacher_f$F
  python scripts/train_student.py --fold $F --stage 1 --iters 12000 $COMMON --teacher runs/teacher_f$F/model_final.pt \
      --out runs/student1_f$F
  python scripts/train_student.py --fold $F --stage 2 --iters 4000 $COMMON --teacher runs/teacher_f$F/model_final.pt \
      --init runs/student1_f$F/last.pt --out runs/student2_f$F
  python scripts/train_baseline.py --kind swinjscc_ft --fold $F --iters 20000 --out runs/swinjscc_ft_f$F
  python scripts/train_baseline.py --kind deepjscc --fold $F --iters 20000 --c 6 --out runs/deepjscc6_f$F   # CBR 1/16
done
# No distillation (fold 1, fp32)
python scripts/train_student.py --fold 1 --stage 1 --iters 12000 --batch 32 --vis_sub 16 --no_distill \
    --teacher runs/teacher_f1/model_final.pt --out runs/abl_nodistill_f1
