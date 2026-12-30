#!/usr/bin/env bash
# run_epoch2.sh — Stage 2 / Epoch 2 LoRA continuation on the v2 contract.
#
# Starts from the Epoch 1 merged model (`merged_model/Qwen3-4B-Icarus`) so voice,
# character grounding, and body_check discipline are preserved, while writing to
# a NEW checkpoint directory (`checkpoints/qwen3-4b-icarus-lora-v2`).
#
# Usage:
#   ./training/run_epoch2.sh --dry-run
#   ./training/run_epoch2.sh
#   LR=5e-5 MAX_SEQ_LEN=8192 EPOCHS=1 ./training/run_epoch2.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODEL_PATH="${MODEL_PATH:-merged_model/Qwen3-4B-Icarus}"
DATA_DIR="${DATA_DIR:-data/processed_v2}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/qwen3-4b-icarus-lora-v2}"
EPOCHS="${EPOCHS:-1}"
LR="${LR:-7e-5}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-8192}"
SAVE_STEPS="${SAVE_STEPS:-25}"
PRECISION="${PRECISION:-fp16}"
ATTN_BACKEND="${ATTN_BACKEND:-auto}"

PYTHON="${PYTHON:-.venv/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
    PYTHON="python3"
fi

if [[ ! -f "${DATA_DIR}/train.jsonl" ]]; then
    echo "error: ${DATA_DIR}/train.jsonl not found. Build it first with:" >&2
    echo "  python3 training/upgrade_dataset_v2.py" >&2
    exit 1
fi

echo ">>> Epoch 2 LoRA continuation"
echo "    model_path  : ${MODEL_PATH}"
echo "    data_dir    : ${DATA_DIR}"
echo "    output_dir  : ${OUTPUT_DIR}"
echo "    epochs      : ${EPOCHS}"
echo "    lr          : ${LR}"
echo "    max_seq_len : ${MAX_SEQ_LEN}"
echo "    save_steps  : ${SAVE_STEPS}"
echo "    precision   : ${PRECISION}"
echo "    attn_backend: ${ATTN_BACKEND}"

exec "${PYTHON}" training/train_lora.py \
    --model-path "${MODEL_PATH}" \
    --data-dir "${DATA_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --epochs "${EPOCHS}" \
    --lr "${LR}" \
    --batch-size "${BATCH_SIZE}" \
    --grad-accum "${GRAD_ACCUM}" \
    --lora-r "${LORA_R}" \
    --lora-alpha "${LORA_ALPHA}" \
    --max-seq-len "${MAX_SEQ_LEN}" \
    --save-steps "${SAVE_STEPS}" \
    --precision "${PRECISION}" \
    --attn-backend "${ATTN_BACKEND}" \
    "$@"
