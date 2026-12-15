#!/usr/bin/env bash
# run_nightly_agy_vibe.sh — Dual-teacher (agy-cli + vibe-cli) multi-night Simulacra life generator
#
# Splits the 16 unique training pairs (32 characters; 8 held-out eval cards untouched)
# into two completely disjoint 8-pair shards:
#   - agy-cli  -> shard 1/2 (8 pairs) -> training_data/life_runs_agy-cli.jsonl
#   - vibe-cli -> shard 2/2 (8 pairs) -> training_data/life_runs_vibe-cli.jsonl
#   - combined -> training_data/life_runs_combined.jsonl
#
# Default nightly budget: PAIRS_PER_RUN=2 per provider (4 pairs/night ~= 800-1,000 turns/night),
# MAX_HOURS=6 graceful cap. Two nights reaches ~1,600-2,000 turns (3B/4B LoRA sweet spot);
# four nights completes all 16 pairs (~3,200+ turns).
#
# Usage:
#   ./training/life_gen/run_nightly_agy_vibe.sh --status      # check combined progress
#   ./training/life_gen/run_nightly_agy_vibe.sh --dry-run     # preview disjoint pair plans
#   ./training/life_gen/run_nightly_agy_vibe.sh               # run tonight's batch (foreground)
#   nohup ./training/life_gen/run_nightly_agy_vibe.sh > runtime/nightly_agy_vibe.log 2>&1 &
#
# Cron example (11:00 PM nightly):
#   0 23 * * * /mnt/Books/Source/Icarus/training/life_gen/run_nightly_agy_vibe.sh >> /mnt/Books/Source/Icarus/runtime/nightly_agy_vibe_cron.log 2>&1

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export PATH="${HOME}/.local/bin:${PATH}"

DAYS="${DAYS:-7}"
PAIRS_PER_RUN="${PAIRS_PER_RUN:-2}"
MAX_HOURS="${MAX_HOURS:-6}"
WORKERS="${WORKERS:-2}"
SEED="${SEED:-42}"
COMBINED_OUT="${COMBINED_OUT:-training_data/life_runs_combined.jsonl}"

# Read-only inspection modes
for arg in "$@"; do
    if [[ "${arg}" == "--status" || "${arg}" == "--dry-run" ]]; then
        echo "=== agy-cli (shard 1/2) ==="
        PROVIDER=agy-cli SHARD=1/2 DAYS="${DAYS}" SEED="${SEED}" \
            "${SCRIPT_DIR}/run_life_gen.sh" "${arg}"
        echo "=== vibe-cli (shard 2/2) ==="
        PROVIDER=vibe-cli SHARD=2/2 DAYS="${DAYS}" SEED="${SEED}" \
            "${SCRIPT_DIR}/run_life_gen.sh" "${arg}"
        if [[ "${arg}" == "--status" && -f "${COMBINED_OUT}" ]]; then
            echo "=== combined export ==="
            echo "  ${COMBINED_OUT}: $(wc -l < "${COMBINED_OUT}") turns"
        fi
        exit 0
    fi
done

echo ">>> [$(date -Is)] Launching nightly dual-teacher run: agy-cli (1/2) + vibe-cli (2/2) <<<"
echo "    days=${DAYS} pairs_per_run=${PAIRS_PER_RUN}/provider max_hours=${MAX_HOURS} workers=${WORKERS}/provider"

PROVIDER=agy-cli SHARD=1/2 DAYS="${DAYS}" PAIRS_PER_RUN="${PAIRS_PER_RUN}" \
    MAX_HOURS="${MAX_HOURS}" WORKERS="${WORKERS}" SEED="${SEED}" \
    "${SCRIPT_DIR}/run_life_gen.sh" "$@" &
PID_AGY=$!

PROVIDER=vibe-cli SHARD=2/2 DAYS="${DAYS}" PAIRS_PER_RUN="${PAIRS_PER_RUN}" \
    MAX_HOURS="${MAX_HOURS}" WORKERS="${WORKERS}" SEED="${SEED}" \
    "${SCRIPT_DIR}/run_life_gen.sh" "$@" &
PID_VIBE=$!

RC_AGY=0
RC_VIBE=0
wait "${PID_AGY}" || RC_AGY=$?
wait "${PID_VIBE}" || RC_VIBE=$?

# Combine exported JSONLs into a single training_data/life_runs_combined.jsonl
mkdir -p "$(dirname "${COMBINED_OUT}")"
: > "${COMBINED_OUT}"
for f in training_data/life_runs_agy-cli.jsonl training_data/life_runs_vibe-cli.jsonl; do
    if [[ -s "${f}" ]]; then
        cat "${f}" >> "${COMBINED_OUT}"
    fi
done

TOTAL_LINES=$(wc -l < "${COMBINED_OUT}")
echo ">>> [$(date -Is)] Nightly batch finished (agy_rc=${RC_AGY}, vibe_rc=${RC_VIBE}) | combined turns=${TOTAL_LINES} (${COMBINED_OUT}) <<<"

if [[ "${RC_AGY}" -ne 0 || "${RC_VIBE}" -ne 0 ]]; then
    exit 1
fi
exit 0
