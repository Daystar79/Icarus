#!/usr/bin/env bash
# run_v3_vibe.sh — Resumable Cast 2 / v3 Tier 1 data generation via vibe-cli
#
# Usage (from anywhere):
#   ./training/sim_gen/run_v3_vibe.sh
#   ./training/sim_gen/run_v3_vibe.sh --dry-run
#   ./training/sim_gen/run_v3_vibe.sh --max-episodes 2
#
# Optional env overrides:
#   REPEATS=2 WORKERS=2 MODEL=... CARDS_DIR=... SCENARIOS=... START_AT=... ./training/sim_gen/run_v3_vibe.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PROVIDER="vibe-cli"
SHORT_NAME="vibe"
CARDS_DIR="${CARDS_DIR:-training/sim_gen/cards_cast2}"
SCENARIOS="${SCENARIOS:-training/sim_gen/slices/scenarios_v3_general.jsonl}"
OUT_DIR="${OUT_DIR:-runtime/sim_runs_v3/${SHORT_NAME}}"
EXPORT_OUT="${EXPORT_OUT:-${EXPORT_DIR:-training_data/v3}/v3_${SHORT_NAME}.jsonl}"
REPEATS="${REPEATS:-1}"
WORKERS="${WORKERS:-2}"
SEED="${SEED:-149}"
MODEL="${MODEL:-}"
START_AT="${START_AT:-}"

mkdir -p "${OUT_DIR}" "$(dirname "${EXPORT_OUT}")"

CMD=(
    python3 training/sim_gen/batch_runner.py
    --provider "${PROVIDER}"
    --cards-dir "${CARDS_DIR}"
    --scenarios "${SCENARIOS}"
    --out-dir "${OUT_DIR}"
    --export-out "${EXPORT_OUT}"
    --repeats "${REPEATS}"
    --seed "${SEED}"
    --workers "${WORKERS}"
)
if [[ -n "${MODEL}" ]]; then
    CMD+=(--model "${MODEL}")
fi
if [[ -n "${START_AT}" ]]; then
    CMD+=(--start-at "${START_AT}")
fi

echo ">>> Starting ${PROVIDER} (cards=${CARDS_DIR}, scenarios=${SCENARIOS}, seed=${SEED}, repeats=${REPEATS}, workers=${WORKERS}) <<<"
"${CMD[@]}" "$@"
