#!/usr/bin/env bash
# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
# Per-frame evaluation of every scheme of Sec. IV with scripts/evaluate.py. Each call is split into SHARDS shards
# (--shard i/SHARDS); the shards are independent and can run on separate GPUs. Rows go to RESULTS/eval/<tag>_s*.jsonl.
set -euo pipefail
cd "$(dirname "$0")/.."
RESULTS=${RESULTS:-results}
SHARDS=${SHARDS:-4}
P_SNR="-18:96,-15:96,-12:96,-9:96,-6:96,-3:96,0:96,3:96,6:96,9:96"   # Fig. 3(a); Fig. 3(c) uses -15 to 3 dB
PF="$P_SNR,-6:16,-6:32,-6:64,-6:192"                                  # and Fig. 3(b)
P_LINK="-21:96"          # lower end of the SNR interpolation of Fig. 4 (scripts/link_eval.py), not a point of Fig. 3
P1="-12:96"
P3="-12:96,-6:96,0:96"
P4="-12:96,-6:96,0:96,6:96"
Q3="--mllm Qwen/Qwen3-VL-8B-Instruct --points=$P1"
ev () { for i in $(seq 0 $((SHARDS - 1))); do python scripts/evaluate.py --results_dir "$RESULTS" --shard $i/$SHARDS "$@"; done; }
ckpt () {   # teacher and student checkpoints of a run directory pattern (fold F replaced)
  echo "--teacher1 ${1/F/1}/teacher/model_final.pt --teacher2 ${1/F/2}/teacher/model_final.pt" \
       "--student1 ${1/F/1}/student2/model_4000.pt --student2 ${1/F/2}/student2/model_4000.pt"
}
SA=$(ckpt runs/seedA/fF/full); SB=$(ckpt runs/seedB/fF/full)
WA=$(ckpt runs/seedA/fF/no_thermal_prior); WB=$(ckpt runs/seedB/fF/no_thermal_prior)
TA="--teacher1 runs/seedA/f1/full/teacher/model_final.pt --teacher2 runs/seedA/f2/full/teacher/model_final.pt"
OS="--teacher1 runs/teacher_f1/model_final.pt --teacher2 runs/teacher_f2/model_final.pt --student1 runs/student2_f1/model_4000.pt --student2 runs/student2_f2/model_4000.pt"
OT="--teacher1 runs/teacher_f1/model_final.pt --teacher2 runs/teacher_f2/model_final.pt"
FT="--teacher1 runs/swinjscc_ft_f1/model_final.pt --teacher2 runs/swinjscc_ft_f2/model_final.pt"
DJ="--teacher1 runs/deepjscc6_f1/model_final.pt --teacher2 runs/deepjscc6_f2/model_final.pt"

# Fig. 3, Fig. 4, Table I (Qwen2.5-VL-7B): models of seed A and the baselines
ev --codec student $SA --points=$P_LINK,$PF --tag esg_sc_seedA
ev --codec teacher $TA --points=$P_LINK,$PF --tag esg_sc_teacher_seedA
ev --codec swinjscc_ft $FT --points=$PF --tag swinjscc_ft
ev --codec deepjscc $DJ --points=$P_LINK,$P_SNR --tag deepjscc
ev --codec swinjscc --points=$P_LINK,$PF --tag swinjscc
# earlier training run: Table II, Fig. 5 and the bootstrap stream of the baseline bands (scripts/summarize_curves.py)
ev --codec student $OS --points=$PF --tag esg_sc_original
ev --codec teacher $OT --points=$PF --tag esg_sc_teacher_original
# Table I (Qwen3-VL-8B)
ev --codec student $SA $Q3 --tag esg_sc_seedA_qwen3
ev --codec teacher $TA $Q3 --tag esg_sc_teacher_seedA_qwen3
ev --codec swinjscc_ft $FT $Q3 --tag swinjscc_ft_qwen3
ev --codec deepjscc $DJ $Q3 --tag deepjscc_qwen3
ev --codec swinjscc $Q3 --tag swinjscc_qwen3
# Table III (seeds, -12 dB), Fig. 6(a) (STP: ESG-SC minus w/o STP)
ev --codec student $SB --points=$P3 --tag esg_sc_seedB
ev --codec student $WA --points=$P3 --tag wo_stp_seedA
ev --codec student $WB --points=$P3 --tag wo_stp_seedB
# Table II (fold 1)
ev --codec student --folds 1 --teacher1 runs/teacher_f1/model_final.pt --student1 runs/abl_nodistill_f1/model_12000.pt --points=$P4 --no_mllm --tag no_distillation
ev --codec student --folds 1 --teacher1 runs/teacher_f1/model_final.pt --student1 runs/student1_f1/model_12000.pt --points=$P4 --no_mllm --tag ad_stage1
# Fig. 6(b) (PGA: kappa = 16 minus kappa = 0, i.e. the uniform allocation)
ev --codec student $OS --kappa 16 --points=$P4 --no_mllm --tag esg_sc_original_k16
ev --codec student $OS --kappa 0 --points=$P4 --no_mllm --tag esg_sc_original_k0
# Fig. 7(a) (conditioning-SNR offsets) and Fig. 7(b) (prior shifts)
ev --codec student $OS --snr_offsets=-3,0,3 --points=$P3 --tag esg_sc_original_offsets
ev --codec swinjscc_ft $FT --snr_offsets=-3,0,3 --points=$P3 --tag swinjscc_ft_offsets
ev --codec student $OS --prior_shifts 0:0,1:0,0:1,2:0,0:2 --points=-12:96,-6:96 --no_mllm --tag esg_sc_original_shifts
ev --codec student $OS --alloc uniform --points=-12:96,-6:96 --no_mllm --tag esg_sc_original_uniform
# Table III (per-symbol fading at -12 dB, 4-branch MRC)
ev --codec student $OS --channels rician,rayleigh --n_r 4 --points=$P1 --tag esg_sc_original_fading
ev --codec swinjscc_ft $FT --channels rician,rayleigh --n_r 4 --points=$P1 --tag swinjscc_ft_fading
# Sec. I footnote (uncompressed frame) and Fig. 5 (reconstructions of two frames at -6 dB)
ev --codec none --points=0:96 --tag uncompressed
FR="Fire/00178,Fire/00319"
ev --codec digital --no_mllm --points=-6:96 --frames $FR --save_recon $FR --tag digital_webp
for c in deepjscc swinjscc swinjscc_ft student; do
  case $c in deepjscc) A="$DJ";; swinjscc) A="";; swinjscc_ft) A="$FT";; student) A="$OS";; esac
  ev --codec $c $A --no_mllm --points=-6:96 --frames $FR --save_recon $FR --tag example_$c
done
