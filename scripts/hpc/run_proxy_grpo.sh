#!/bin/bash
set -euo pipefail

module load cray-python/3.11.7
cd "${SSE_BIO_HOME:-$HOME/SSE-Bio}"
source .venv/bin/activate
SCRATCH_ROOT="${SCRATCH_ROOT:-${SCRATCH:-$PWD}}"
export HF_HOME="${HF_HOME:-$SCRATCH_ROOT/SSE-Bio/.hf_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export USE_FSDP="${USE_FSDP:-1}"

BUNDLE_PATH="${BUNDLE_PATH:-$PWD/data/biohopr_bundle}"
TRAIN_JSONL="${TRAIN_JSONL:-$PWD/data/proxy_grpo_full.jsonl}"
MODEL_NAME="${MODEL_NAME:-$SCRATCH_ROOT/SSE-Bio/outputs/proxy_sft_full_qwen72b}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRATCH_ROOT/SSE-Bio/outputs/proxy_grpo_full_qwen72b}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"
EPOCHS="${EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
TEMPERATURE="${TEMPERATURE:-1.0}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-256}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
LR_SCHEDULER="${LR_SCHEDULER:-cosine}"
TARGET_EFFECTIVE_BATCH_SIZE="${TARGET_EFFECTIVE_BATCH_SIZE:-32}"
EPSILON="${EPSILON:-0.20}"
BETA="${BETA:-0.002}"
MAX_STEPS="${MAX_STEPS:--1}"
SAVE_STEPS="${SAVE_STEPS:-100}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"

mkdir -p "$(dirname "$BUNDLE_PATH")" "$OUTPUT_DIR" "$HF_HOME"

MODEL_SOURCE="$MODEL_NAME"
if [ -d "$MODEL_NAME" ] && [ ! -f "$MODEL_NAME/config.json" ]; then
  LATEST_CHECKPOINT="$(find "$MODEL_NAME" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1 || true)"
  if [ -n "$LATEST_CHECKPOINT" ]; then
    MODEL_SOURCE="$LATEST_CHECKPOINT"
  fi
fi

if [ ! -f "$PWD/data/BioHopR.json" ]; then
  python scripts/data/download_biohopr.py --output "$PWD/data/BioHopR.json"
fi

python run_proxy_grpo.py build-data "$BUNDLE_PATH" --split train --output-path "$TRAIN_JSONL"
accelerate launch --num_processes "$NUM_PROCESSES" run_proxy_grpo.py train "$TRAIN_JSONL" --model "$MODEL_SOURCE" --output-dir "$OUTPUT_DIR" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --num-generations "$NUM_GENERATIONS" --temperature "$TEMPERATURE" --max-prompt-length "$MAX_PROMPT_LENGTH" --max-completion-length "$MAX_COMPLETION_LENGTH" --weight-decay "$WEIGHT_DECAY" --warmup-ratio "$WARMUP_RATIO" --lr-scheduler "$LR_SCHEDULER" --target-effective-batch-size "$TARGET_EFFECTIVE_BATCH_SIZE" --epsilon "$EPSILON" --beta "$BETA" --save-steps "$SAVE_STEPS" --logging-steps "$LOGGING_STEPS" --max-steps "$MAX_STEPS" ${SKIP_FINAL_SAVE:+--skip-final-save}
