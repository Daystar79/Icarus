#!/usr/bin/env bash
# run_life_gen.sh — Multi-night, resumable synthetic Simulacra life generator
#
# Usage (from anywhere):
#   ./training/life_gen/run_life_gen.sh --status            # check multi-night progress
#   ./training/life_gen/run_life_gen.sh --dry-run           # preview planned pairs
#   ./training/life_gen/run_life_gen.sh                     # default: agy-cli, 7 days, 2 pairs/night, 6h cap
#   PROVIDER=codex-cli PAIRS_PER_RUN=3 MAX_HOURS=7 ./training/life_gen/run_life_gen.sh
#
# Overnight background usage:
#   nohup ./training/life_gen/run_life_gen.sh > runtime/life_gen_agy.nohup.log 2>&1 &
#
# Cron example (run every night at 11:00 PM for up to 7 hours, auto-resuming):
#   0 23 * * * MAX_HOURS=7 PAIRS_PER_RUN=4 /mnt/Books/Source/Icarus/training/life_gen/run_life_gen.sh >> /mnt/Books/Source/Icarus/runtime/life_gen_cron.log 2>&1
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
SHARD="${SHARD:-}"
PAIRS_PER_RUN="${PAIRS_PER_RUN:-3}"
MAX_HOURS="${MAX_HOURS:-6}"
TIMEOUT="${TIMEOUT:-180}"
MAX_RETRIES="${MAX_RETRIES:-3}"
COMPACT_RATIO="${COMPACT_RATIO:-0.75}"

DEFAULT_EXCLUDE="17_noor_haddad,18_callum_macleod,19_mei_ling_zhou,20_tomasz_zielinski,37_nadira_bennani,38_owen_kincaid,39_tessa_lindholm,40_kenneth_adeyemi"
EXCLUDE_CARDS="${EXCLUDE_CARDS:-${DEFAULT_EXCLUDE}}"

SAFE_PROVIDER="${PROVIDER//[^a-zA-Z0-9_-]/_}"
OUT_DIR="${OUT_DIR:-runtime/life_runs/${SAFE_PROVIDER}}"
EXPORT_OUT="${EXPORT_OUT:-training_data/life_runs_${SAFE_PROVIDER}.jsonl}"
LOG_FILE="${OUT_DIR}/run.log"
LOCK_FILE="${OUT_DIR}/.lock"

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
if [[ -n "${SHARD}" ]]; then
    CMD+=(--shard "${SHARD}")
fi
if [[ -n "${PAIRS_PER_RUN}" && "${PAIRS_PER_RUN}" != "0" ]]; then
    CMD+=(--pairs-per-run "${PAIRS_PER_RUN}")
fi
if [[ -n "${MAX_HOURS}" && "${MAX_HOURS}" != "0" ]]; then
    CMD+=(--max-hours "${MAX_HOURS}")
fi

# Check for read-only inspection modes (--dry-run / --status)
IS_READONLY=0
for arg in "$@"; do
    if [[ "${arg}" == "--dry-run" || "${arg}" == "--status" ]]; then
        IS_READONLY=1
    fi
done

if [[ "${IS_READONLY}" -eq 1 ]]; then
    exec "${CMD[@]}" "$@"
fi

# Prevent overlapping runs on the same provider directory (safe for cron/systemd)
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
    echo ">>> Another life_gen run is already active for provider=${PROVIDER} (${LOCK_FILE}); exiting cleanly. <<<"
    exit 0
fi

echo ">>> [$(date -Is)] Starting multi-night Simulacra life generation <<<" | tee -a "${LOG_FILE}"
echo "    provider=${PROVIDER} days=${DAYS} pairs_per_run=${PAIRS_PER_RUN:-all} max_hours=${MAX_HOURS:-none} workers=${WORKERS} out=${OUT_DIR}" | tee -a "${LOG_FILE}"

RUN_RC=0
"${CMD[@]}" "$@" 2>&1 | tee -a "${LOG_FILE}" || RUN_RC=$?

echo ">>> [$(date -Is)] Exporting completed lives to ${EXPORT_OUT} <<<" | tee -a "${LOG_FILE}"
python3 training/life_gen/export_lives.py \
    --runs-dir "${OUT_DIR}" \
    --out "${EXPORT_OUT}" \
    --compact-ratio "${COMPACT_RATIO}" \
    --seed "${SEED}" 2>&1 | tee -a "${LOG_FILE}"

echo ">>> [$(date -Is)] Multi-night progress summary <<<" | tee -a "${LOG_FILE}"
"${CMD[@]}" --status 2>&1 | tee -a "${LOG_FILE}"

exit "${RUN_RC}"
