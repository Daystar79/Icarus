#!/usr/bin/env bash
# run_epoch2_gen.sh — Staged v2 synthetic life generator (leaves Epoch 1 untouched).
#
# Writes raw runs to runtime/life_runs_v2/<provider> and exports v2 JSONL files
# to training_data/epoch2_gaps/.
#
# Stages:
#   ./training/life_gen/run_epoch2_gen.sh --stage smoke      # 1 pair, 2 days (quick sanity check)
#   ./training/life_gen/run_epoch2_gen.sh --stage overnight  # 2 pairs/provider, 7 days, 6h cap (resumable)
#   ./training/life_gen/run_epoch2_gen.sh --status           # check progress

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export PATH="${HOME}/.local/bin:${PATH}"

STAGE="smoke"
STATUS_ONLY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage) STAGE="$2"; shift 2 ;;
        --status) STATUS_ONLY=1; shift ;;
        *) shift ;;
    esac
done

RUNS_ROOT="runtime/life_runs_v2"
EXPORT_DIR="training_data/epoch2_gaps"
mkdir -p "${RUNS_ROOT}" "${EXPORT_DIR}"

DEFAULT_EXCLUDE="17_noor_haddad,18_callum_macleod,19_mei_ling_zhou,20_tomasz_zielinski,37_nadira_bennani,38_owen_kincaid,39_tessa_lindholm,40_kenneth_adeyemi"

if [[ "${STATUS_ONLY}" -eq 1 ]]; then
    for p in agy-cli vibe-cli; do
        echo "=== ${p} (v2) ==="
        python3 training/life_gen/life_runner.py \
            --provider "${p}" \
            --cards-dir training/sim_gen/cards \
            --cards-dir training/sim_gen/cards_cast2 \
            --exclude-cards "${DEFAULT_EXCLUDE}" \
            --out-dir "${RUNS_ROOT}/${p}" \
            --status || true
    done
    ls -lh "${EXPORT_DIR}" 2>/dev/null || true
    exit 0
fi

case "${STAGE}" in
    smoke)
        DAYS=2
        PAIRS_PER_RUN=1
        MAX_HOURS=1
        WORKERS=1
        PROVIDERS=("agy-cli")
        ;;
    overnight)
        DAYS=7
        PAIRS_PER_RUN=2
        MAX_HOURS=6
        WORKERS=2
        PROVIDERS=("agy-cli" "vibe-cli")
        ;;
    *)
        echo "error: unknown --stage '${STAGE}' (use: smoke | overnight)" >&2
        exit 2
        ;;
esac

echo ">>> [$(date -Is)] Epoch 2 v2 generation | stage=${STAGE} days=${DAYS} pairs/provider=${PAIRS_PER_RUN} max_hours=${MAX_HOURS}"

PIDS=()
for idx in "${!PROVIDERS[@]}"; do
    p="${PROVIDERS[$idx]}"
    shard=""
    if [[ "${#PROVIDERS[@]}" -eq 2 ]]; then
        shard="$((idx + 1))/2"
    fi
    out_dir="${RUNS_ROOT}/${p}"
    mkdir -p "${out_dir}"
    (
        CMD=(
            python3 training/life_gen/life_runner.py
            --provider "${p}"
            --cards-dir training/sim_gen/cards
            --cards-dir training/sim_gen/cards_cast2
            --exclude-cards "${DEFAULT_EXCLUDE}"
            --days "${DAYS}"
            --pairs-per-run "${PAIRS_PER_RUN}"
            --max-hours "${MAX_HOURS}"
            --workers "${WORKERS}"
            --out-dir "${out_dir}"
        )
        if [[ -n "${shard}" ]]; then
            CMD+=(--shard "${shard}")
        fi
        "${CMD[@]}" 2>&1 | tee -a "${out_dir}/run.log"
        python3 training/life_gen/export_lives.py \
            --runs-dir "${out_dir}" \
            --out "${EXPORT_DIR}/life_runs_v2_${p}.jsonl" \
            --v2 --no-think \
            2>&1 | tee -a "${out_dir}/run.log"
    ) &
    PIDS+=($!)
done

RC=0
for pid in "${PIDS[@]}"; do
    wait "${pid}" || RC=$?
done

echo ">>> [$(date -Is)] Done (rc=${RC}). Output in ${EXPORT_DIR}/"
exit "${RC}"
