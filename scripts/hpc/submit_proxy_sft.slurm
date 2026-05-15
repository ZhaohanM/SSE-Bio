#!/bin/bash
#SBATCH -A <ACCOUNT_NAME>
#SBATCH -p workq
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH -J seebio_sft

set -euo pipefail

module load cray-python/3.11.7
cd "${SSE_BIO_HOME:-$HOME/SSE-Bio}"
source .venv/bin/activate
SCRATCH_ROOT="${SCRATCH_ROOT:-${SCRATCH:-$PWD}}"
export HF_HOME="${HF_HOME:-$SCRATCH_ROOT/SSE-Bio/.hf_cache}"
export REQUIRE_CUDA_AVAILABLE=1

bash scripts/hpc/ensure_cuda_torch.sh

BUNDLE_PATH="${BUNDLE_PATH:-$PWD/data/biohopr_bundle}"
TRAIN_DATA="${TRAIN_DATA:-$PWD/data/proxy_train_full.jsonl}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-72B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRATCH_ROOT/SSE-Bio/outputs/proxy_sft_full_qwen72b}"

mkdir -p "$(dirname "$BUNDLE_PATH")" "$(dirname "$TRAIN_DATA")" "$OUTPUT_DIR" "$HF_HOME"

MODEL_SOURCE="$MODEL_NAME"
LATEST_CHECKPOINT="$(find "$OUTPUT_DIR" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1 || true)"
if [ -n "$LATEST_CHECKPOINT" ] && [ -f "$LATEST_CHECKPOINT/trainer_state.json" ]; then
  MODEL_SOURCE="$LATEST_CHECKPOINT"
fi

if [ ! -d "$BUNDLE_PATH" ]; then
  python scripts/data/download_biohopr.py --bundle-dir "$BUNDLE_PATH"
fi

if [ ! -f "$TRAIN_DATA" ]; then
  python run_proxy_sft.py build-data "$BUNDLE_PATH" --split train --output-path "$TRAIN_DATA"
fi

accelerate launch --num_processes "${NUM_PROCESSES:-4}" run_proxy_sft.py train "$TRAIN_DATA" --model "$MODEL_SOURCE" --output-dir "$OUTPUT_DIR" --epochs "${EPOCHS:-1}" --batch-size "${BATCH_SIZE:-4}" --grad-accum "${GRAD_ACCUM:-4}" --max-seq-length "${MAX_SEQ_LENGTH:-2048}" --weight-decay "${WEIGHT_DECAY:-0.01}" --warmup-ratio "${WARMUP_RATIO:-0.03}" --lr-scheduler "${LR_SCHEDULER:-cosine}" --target-effective-batch-size "${TARGET_EFFECTIVE_BATCH_SIZE:-64}" --save-steps "${SAVE_STEPS:-400}" --logging-steps "${LOGGING_STEPS:-10}"
