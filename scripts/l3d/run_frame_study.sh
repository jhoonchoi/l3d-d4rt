#!/usr/bin/env bash
# The frame study: design-6 dumps for the core models on the same WorldTrack clips, then run_frame_eval.py.
# Prereqs: setup_cuda_box.sh (env + data, OpenD4RT checkpoint), setup_flow3r.sh, setup_pointmap_models.sh.
#   SMOKE=1 bash scripts/l3d/run_frame_study.sh   # one sequence per subset -> output/l3d/frame_smoke
#   bash scripts/l3d/run_frame_study.sh           # all clips -> results/l3d_frame
#   CONTEXT=1 ...                                  # also Pi3 and VGGT with 1 and 8 frames per pass (H3)
#   MODELS="pi3 vggt" ...                          # a subset of moge2 pi3 vggt flow3r opend4rt
set -euo pipefail
cd "$(dirname "$0")/../.."

PY="${PY:-python}"
DATA_ROOT="${DATA_ROOT:-data/worldtrack_release}"
SUBSETS="${SUBSETS:-adt_mini,po_mini,pstudio_mini,ds_mini,tum}"
DUMPS="${DUMPS:-output/l3d/dumps}"
MODELS="${MODELS:-moge2 pi3 vggt flow3r opend4rt}"
if [[ "${SMOKE:-0}" == "1" ]]; then
  LIMIT=(--limit-seqs 1); TAG=frame_smoke; RES="${RES:-output/l3d/frame_smoke}"
else
  LIMIT=(); TAG=frame; RES="${RES:-results/l3d_frame}"
fi
COMMON=(--data-root "$DATA_ROOT" --subsets "$SUBSETS" --clip-len 48 --designs 6 --out-root "$DUMPS" "${LIMIT[@]}")

dump() {  # name, then dump_queries args
  local name="$1"; shift
  echo "[dump] $name"
  "$PY" scripts/l3d/dump_queries.py "${COMMON[@]}" --run-name "${name}_${TAG}" "$@"
}
EVAL=()
for m in $MODELS; do
  case "$m" in
    moge2|pi3|vggt) dump "$m" --model "$m" --amp bf16 ;;
    flow3r) dump flow3r --model flow3r --ckpt-path checkpoints/flow3r/flow3r.bin --amp bf16 ;;
    opend4rt) dump opend4rt --ckpt-path checkpoints/OpenD4RT_48CLIP_9Mix_NoCropAUG/opend4rt.ckpt --ckpt-mmap ;;
    *) echo "unknown model $m"; exit 1 ;;
  esac
  EVAL+=(--dump "$m=$DUMPS/${m}_${TAG}")
done
if [[ "${CONTEXT:-0}" == "1" ]]; then
  for m in pi3 vggt; do
    for k in 1 8; do
      dump "${m}_k${k}" --model "$m" --amp bf16 --frames-per-pass "$k"
      EVAL+=(--dump "${m}_k${k}=$DUMPS/${m}_k${k}_${TAG}")
    done
  done
fi
"$PY" scripts/l3d/run_frame_eval.py "${EVAL[@]}" --out "$RES"
echo "[done] results in $RES"
