#!/usr/bin/env bash
# Idempotent HMOG 4-modal solo-encoder training .
# Skips a modality whose best_model.pt exists; resumes from resume_state.pt.
# Select-by-val-loss (eer_eval_every: 0) + --save-every-epoch for the post-hoc
# fused-EER sweep. Env: BBMAS_STEPS_PER_EPOCH (default 500), EPOCHS (default 30).
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export BBMAS_STEPS_PER_EPOCH="${BBMAS_STEPS_PER_EPOCH:-500}"
EPOCHS="${EPOCHS:-30}"
LOGDIR="${LOGDIR:-outputs/hmog_logs}"
mkdir -p "$LOGDIR"

echo "[$(date -u +%FT%TZ)] START run_hmog  steps/epoch=$BBMAS_STEPS_PER_EPOCH epochs=$EPOCHS"
for modality in gyro accel keystroke touch; do
  cfg=configs/hmog_${modality}.yaml
  run=hmog_${modality}_s0
  ckpt=models/${run}/best_model.pt
  log="$LOGDIR/${run}.log"
  if [ -f "$ckpt" ]; then
    echo "[$(date -u +%FT%TZ)] SKIP $run (best_model.pt exists)"
    continue
  fi
  resume_args=()
  resume_state=models/${run}/resume_state.pt
  if [ -f "$resume_state" ]; then
    resume_args=(--resume "$resume_state")
    echo "[$(date -u +%FT%TZ)] RESUME $run from $resume_state"
  fi
  echo "[$(date -u +%FT%TZ)] TRAIN $run -> $log"
  python -u scripts/train.py --config "$cfg" --run-name "$run" --seed 0 \
    --no-onnx --save-every-epoch --epochs "$EPOCHS" "${resume_args[@]}" > "$log" 2>&1
  rc=$?
  echo "[$(date -u +%FT%TZ)] DONE $run rc=$rc"
  if [ "$rc" != "0" ]; then
    echo "[$(date -u +%FT%TZ)] ABORT: $run failed (see $log)"; exit "$rc"
  fi
done
echo "[$(date -u +%FT%TZ)] ALL DONE"
