#!/usr/bin/env bash
# run_v2_codex.sh — Resumable post-fix Tier 1 adult/romantic data generation via codex-cli
#
# Usage (from anywhere):
#   ./training/sim_gen/run_v2_codex.sh
#   ./training/sim_gen/run_v2_codex.sh --dry-run
#   ./training/sim_gen/run_v2_codex.sh --max-episodes 2
#
# Optional env overrides:
#   REPEATS=2 WORKERS=2 MODEL=... SCENARIOS=... START_AT=... ./training/sim_gen/run_v2_codex.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PROVIDER="codex-cli"
SHORT_NAME="codex"
SCENARIOS="${SCENARIOS:-training/sim_gen/slices/scenarios_v2_codex_adult.jsonl}"
OUT_DIR="${OUT_DIR:-runtime/sim_runs_v2/${SHORT_NAME}}"
EXPORT_OUT="${EXPORT_OUT:-${EXPORT_DIR:-training_data/v2}/v2_${SHORT_NAME}.jsonl}"
REPEATS="${REPEATS:-1}"
WORKERS="${WORKERS:-2}"
SEED="${SEED:-99}"
MODEL="${MODEL:-}"
START_AT="${START_AT:-}"

mkdir -p "${OUT_DIR}" "$(dirname "${EXPORT_OUT}")"

CMD=(
    python3 training/sim_gen/batch_runner.py
    --provider "${PROVIDER}"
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

echo ">>> Starting ${PROVIDER} (scenarios=${SCENARIOS}, seed=${SEED}, repeats=${REPEATS}, workers=${WORKERS}) <<<"
"${CMD[@]}" "$@"
