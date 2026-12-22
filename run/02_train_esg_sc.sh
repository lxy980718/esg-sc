#!/usr/bin/env bash
# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
# ESG-SC teacher and the two AD stages of ESG-SC (Secs. III-D, III-E), for both folds, seeds A and B, and the
# w/o STP models (Fig. 6(a)). One GPU per run, bf16 autocast.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMON="--batch 32 --vis_sub 16 --amp bf16 --save_every 2000"
train () {   # seed name, teacher seed, student seed, variant (full or no_thermal_prior)
  local S=$1 TS=$2 SS=$3 V=$4 FLAG=""
  [ "$V" = no_thermal_prior ] && FLAG="--no_thermal_prior"
  for F in 1 2; do
    local D=runs/seed$S/f$F/$V
    python scripts/train_teacher.py --fold $F --iters 15000 --seed $TS --lr 0.0001 --lam_a 4 --lam_v 0.02 $FLAG $COMMON --out $D/teacher
    python scripts/train_student.py --fold $F --stage 1 --iters 12000 --seed $SS --teacher $D/teacher/model_final.pt \
        --lr 0.0004 --lr_dec 0.00002 --lam_lat 1 --lam_out 1 --lam_a 4 --lam_v 0.02 $FLAG $COMMON --out $D/student1
    python scripts/train_student.py --fold $F --stage 2 --iters 4000 --seed $SS --teacher $D/teacher/model_final.pt \
        --init $D/student1/model_12000.pt --lr 0.0004 --lr_dec 0.00002 --lam_lat 1 --lam_out 1 --lam_a 4 --lam_v 0.02 \
        $FLAG $COMMON --out $D/student2
  done
}
train A 0 1 full
train B 1 2 full
train A 0 1 no_thermal_prior
train B 1 2 no_thermal_prior
