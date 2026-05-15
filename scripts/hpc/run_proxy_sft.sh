#!/bin/bash
set -euo pipefail

module load cray-python/3.11.7
cd "${SSE_BIO_HOME:-$HOME/SSE-Bio}"
source .venv/bin/activate
SCRATCH_ROOT="${SCRATCH_ROOT:-${SCRATCH:-$PWD}}"
export HF_HOME="${HF_HOME:-$SCRATCH_ROOT/SSE-Bio/.hf_cache}"

BUNDLE_PATH="${BUNDLE_PATH:-$PWD/data/biohopr_bundle}"
TRAIN_JSONL="${TRAIN_JSONL:-$PWD/data/proxy_train_full.jsonl}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-72B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRATCH_ROOT/SSE-Bio/outputs/proxy_sft_full_qwen72b}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"
EPOCHS="${EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
LR_SCHEDULER="${LR_SCHEDULER:-cosine}"
TARGET_EFFECTIVE_BATCH_SIZE="${TARGET_EFFECTIVE_BATCH_SIZE:-64}"
SAVE_STEPS="${SAVE_STEPS:-400}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"

mkdir -p "$(dirname "$BUNDLE_PATH")" "$OUTPUT_DIR" "$HF_HOME"

MODEL_SOURCE="$MODEL_NAME"
LATEST_CHECKPOINT="$(find "$OUTPUT_DIR" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1 || true)"
if [ -n "$LATEST_CHECKPOINT" ] && [ -f "$LATEST_CHECKPOINT/trainer_state.json" ]; then
  MODEL_SOURCE="$LATEST_CHECKPOINT"
fi

if [ ! -f "$PWD/data/BioHopR.json" ]; then
  python scripts/data/download_biohopr.py --output "$PWD/data/BioHopR.json"
fi

python run_proxy_sft.py build-data "$BUNDLE_PATH" --split train --output-path "$TRAIN_JSONL"
accelerate launch --num_processes "$NUM_PROCESSES" run_proxy_sft.py train "$TRAIN_JSONL" --model "$MODEL_SOURCE" --output-dir "$OUTPUT_DIR" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --weight-decay "$WEIGHT_DECAY" --warmup-ratio "$WARMUP_RATIO" --lr-scheduler "$LR_SCHEDULER" --target-effective-batch-size "$TARGET_EFFECTIVE_BATCH_SIZE" --save-steps "$SAVE_STEPS" --logging-steps "$LOGGING_STEPS"
