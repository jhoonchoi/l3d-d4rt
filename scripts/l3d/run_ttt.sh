#!/usr/bin/env bash
# Per-clip test-time fine-tuning (TTT) runs (docs/l3d/EXPERIMENTS.md section 6) on a CUDA box.
#
#   SPLIT=dev SUBSETS=po_mini,ds_mini bash scripts/l3d/run_ttt.sh          # dev sweep, every config
#   SPLIT=test CONFIGS="cs_lr3e-6_d0.1 gt_lr3e-6_d0.1" bash scripts/l3d/run_ttt.sh
#   SPLIT=dev CONFIGS=zero bash scripts/l3d/run_ttt.sh                      # 0 steps: must equal the baseline
#
# Each config writes output/l3d/dumps/ttt_<split>_<config>/ (designs 0-2, adt/po/ds by default).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

EXP="${EXP:-checkpoints/OpenD4RT_48CLIP_9Mix_NoCropAUG}"
DATA_ROOT="${DATA_ROOT:-data/worldtrack_release}"
OUTPUT_DIR="${OUTPUT_DIR:-output/l3d/dumps}"
SUBSETS="${SUBSETS:-adt_mini,po_mini,ds_mini}"  # the dev sweep uses po_mini,ds_mini (selection rule)
SPLIT="${SPLIT:-dev}"
STEPS="${STEPS:-100}"
LIMIT_SEQS="${LIMIT_SEQS:-0}"
CONFIGS="${CONFIGS:-zero cs_lr3e-6_d0.1 cs_lr1e-6_d0.1 cs_lr3e-6_d0.03 cs_lr3e-6_d0.1_s200}"
PYTHON="${PYTHON:-python}"

config_args() {
  # cs_* = label-free camera swap; gt_* = the same settings with the GT-pose oracle. All fp32, 20 warmup steps.
  local name="$1" loss
  case "$name" in
    zero) echo "--ttt-loss camera_swap --ttt-steps 0"; return ;;
    cs_*) loss=camera_swap ;;
    gt_*) loss=gt_pose ;;
    *) echo "unknown config $name" >&2; return 1 ;;
  esac
  case "${name#*_}" in
    lr3e-6_d0.1) echo "--ttt-loss $loss --ttt-lr 3e-6 --ttt-lam-distill 0.1 --ttt-steps $STEPS" ;;
    lr1e-6_d0.1) echo "--ttt-loss $loss --ttt-lr 1e-6 --ttt-lam-distill 0.1 --ttt-steps $STEPS" ;;
    lr3e-6_d0.03) echo "--ttt-loss $loss --ttt-lr 3e-6 --ttt-lam-distill 0.03 --ttt-steps $STEPS" ;;
    lr3e-6_d0.1_s200) echo "--ttt-loss $loss --ttt-lr 3e-6 --ttt-lam-distill 0.1 --ttt-steps 200" ;;
    *) echo "unknown config $name" >&2; return 1 ;;
  esac
}

for path in "$EXP/model.yaml" "$EXP/opend4rt.ckpt" "$DATA_ROOT"; do
  if [[ ! -e "$path" ]]; then
    echo "[ERROR] Missing $path (run scripts/l3d/setup_cuda_box.sh first)." >&2
    exit 1
  fi
done

for name in $CONFIGS; do
  read -r -a extra <<< "$(config_args "$name")"
  run="ttt_${SPLIT}_${name}"
  mkdir -p "$OUTPUT_DIR/$run"
  start_ts=$(date +%s)
  "$PYTHON" scripts/l3d/dump_queries.py \
    --model-config "$EXP/model.yaml" \
    --ckpt-path "$EXP/opend4rt.ckpt" \
    --data-root "$DATA_ROOT" \
    --subsets "$SUBSETS" \
    --limit-seqs "$LIMIT_SEQS" \
    --designs 0,1,2 \
    --split "$SPLIT" \
    --out-root "$OUTPUT_DIR" \
    --run-name "$run" \
    --device cuda \
    --seed 0 \
    "${extra[@]}" 2>&1 | tee "$OUTPUT_DIR/$run/run_ttt.stdout.log"
  echo "[ttt] $run wall time: $(( $(date +%s) - start_ts ))s"
done
