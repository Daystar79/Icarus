#!/usr/bin/env bash
# run_life_gen.sh — Unattended, resumable multi-day synthetic Golem life generator
#
# Usage (from anywhere):
#   ./training/life_gen/run_life_gen.sh                     # default: agy-cli, 7 days, 16 train pairs, 2 workers
#   ./training/life_gen/run_life_gen.sh --dry-run           # preview planned pairs without calling a teacher
#   PROVIDER=codex-cli WORKERS=2 ./training/life_gen/run_life_gen.sh
#   PROVIDER=vibe-cli DAYS=5 MAX_PAIRS=4 ./training/life_gen/run_life_gen.sh
#
# Overnight background usage:
#   nohup ./training/life_gen/run_life_gen.sh > runtime/life_gen_nohup.log 2>&1 &
#
# Held-out eval cards (8 cards excluded by default so eval stays unseen):
#   17_noor_haddad, 18_callum_macleod, 19_mei_ling_zhou, 20_tomasz_zielinski,
#   37_nadira_bennani, 38_owen_kincaid, 39_tessa_lindholm, 40_kenneth_adeyemi

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PROVIDER="${PROVIDER:-agy-cli}"
MODEL="${MODEL:-}"
DAYS="${DAYS:-7}"
TURNS_PER_EXCHANGE="${TURNS_PER_EXCHANGE:-4}"
WORKERS="${WORKERS:-2}"
SEED="${SEED:-42}"
MAX_PAIRS="${MAX_PAIRS:-}"
TIMEOUT="${TIMEOUT:-180}"
MAX_RETRIES="${MAX_RETRIES:-3}"
COMPACT_RATIO="${COMPACT_RATIO:-0.75}"

DEFAULT_EXCLUDE="17_noor_haddad,18_callum_macleod,19_mei_ling_zhou,20_tomasz_zielinski,37_nadira_bennani,38_owen_kincaid,39_tessa_lindholm,40_kenneth_adeyemi"
EXCLUDE_CARDS="${EXCLUDE_CARDS:-${DEFAULT_EXCLUDE}}"

SAFE_PROVIDER="${PROVIDER//[^a-zA-Z0-9_-]/_}"
OUT_DIR="${OUT_DIR:-runtime/life_runs/${SAFE_PROVIDER}}"
EXPORT_OUT="${EXPORT_OUT:-training_data/life_runs_${SAFE_PROVIDER}.jsonl}"
LOG_FILE="${OUT_DIR}/run.log"

mkdir -p "${OUT_DIR}" "$(dirname "${EXPORT_OUT}")"

CMD=(
    python3 training/life_gen/life_runner.py
    --provider "${PROVIDER}"
    --cards-dir training/sim_gen/cards
    --cards-dir training/sim_gen/cards_cast2
    --exclude-cards "${EXCLUDE_CARDS}"
    --days "${DAYS}"
    --turns-per-exchange "${TURNS_PER_EXCHANGE}"
    --workers "${WORKERS}"
    --seed "${SEED}"
    --timeout "${TIMEOUT}"
    --max-retries "${MAX_RETRIES}"
    --out-dir "${OUT_DIR}"
)

if [[ -n "${MODEL}" ]]; then
    CMD+=(--model "${MODEL}")
fi
if [[ -n "${MAX_PAIRS}" ]]; then
    CMD+=(--max-pairs "${MAX_PAIRS}")
fi

# Check if --dry-run was passed so we skip export on dry runs
IS_DRY_RUN=0
for arg in "$@"; do
    if [[ "${arg}" == "--dry-run" ]]; then
        IS_DRY_RUN=1
    fi
done

echo ">>> Starting multi-day synthetic life generation <<<" | tee -a "${LOG_FILE}"
echo "    provider=${PROVIDER} days=${DAYS} turns/exchange=${TURNS_PER_EXCHANGE} workers=${WORKERS} out=${OUT_DIR}" | tee -a "${LOG_FILE}"

RUN_RC=0
"${CMD[@]}" "$@" 2>&1 | tee -a "${LOG_FILE}" || RUN_RC=$?

if [[ "${IS_DRY_RUN}" -eq 0 ]]; then
    echo ">>> Exporting completed lives to ${EXPORT_OUT} <<<" | tee -a "${LOG_FILE}"
    python3 training/life_gen/export_lives.py \
        --runs-dir "${OUT_DIR}" \
        --out "${EXPORT_OUT}" \
        --compact-ratio "${COMPACT_RATIO}" \
        --seed "${SEED}" 2>&1 | tee -a "${LOG_FILE}"
fi

exit "${RUN_RC}"
