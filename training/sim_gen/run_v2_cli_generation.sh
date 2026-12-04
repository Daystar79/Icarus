#!/usr/bin/env bash
# run_v2_cli_generation.sh — Resumable multi-teacher post-fix Tier 1 data generation
#
# Uses local headless CLIs (agy-cli, codex-cli, vibe-cli, grok-cli) with zero API keys.
# Delegates to per-CLI scripts:
#   training/sim_gen/run_v2_agy.sh
#   training/sim_gen/run_v2_codex.sh
#   training/sim_gen/run_v2_vibe.sh
#   training/sim_gen/run_v2_grok.sh
#
# Usage (from anywhere):
#   ./training/sim_gen/run_v2_cli_generation.sh                        # run all configured CLIs
#   ./training/sim_gen/run_v2_cli_generation.sh agy-cli                # run only agy-cli
#   ./training/sim_gen/run_v2_cli_generation.sh codex-cli grok-cli     # run codex-cli and grok-cli
#   ./training/sim_gen/run_v2_cli_generation.sh -- --dry-run           # pass extra args to batch_runner.py
#
# Optional env overrides:
#   REPEATS=2 WORKERS=2 ./training/sim_gen/run_v2_cli_generation.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

EXPORT_DIR="${EXPORT_DIR:-training_data/v2}"
REPEATS="${REPEATS:-1}"
WORKERS="${WORKERS:-2}"
export REPEATS WORKERS EXPORT_DIR

PROVIDERS=()
EXTRA_ARGS=()
PARSING_EXTRA=0
for arg in "$@"; do
    if [[ "${PARSING_EXTRA}" -eq 1 ]]; then
        EXTRA_ARGS+=("${arg}")
    elif [[ "${arg}" == "--" ]]; then
        PARSING_EXTRA=1
    else
        PROVIDERS+=("${arg}")
    fi
done

if [[ ${#PROVIDERS[@]} -eq 0 ]]; then
    PROVIDERS=("agy-cli" "codex-cli" "vibe-cli" "grok-cli")
fi

script_for_provider() {
    case "$1" in
        agy|agy-cli)     echo "${SCRIPT_DIR}/run_v2_agy.sh" ;;
        codex|codex-cli) echo "${SCRIPT_DIR}/run_v2_codex.sh" ;;
        vibe|vibe-cli)   echo "${SCRIPT_DIR}/run_v2_vibe.sh" ;;
        grok|grok-cli)   echo "${SCRIPT_DIR}/run_v2_grok.sh" ;;
        *)
            echo "[ERROR] Unknown CLI provider: $1 (expected: agy-cli, codex-cli, vibe-cli, grok-cli)" >&2
            return 1
            ;;
    esac
}

echo "========================================================================"
echo "ICARUS — V2 POST-FIX MULTI-TEACHER CLI GENERATION"
echo "Repo:       ${REPO_ROOT}"
echo "Providers:  ${PROVIDERS[*]}"
echo "Repeats:    ${REPEATS} | Workers: ${WORKERS}"
echo "Export Dir: ${EXPORT_DIR}"
echo "========================================================================"

FAILED_PROVIDERS=()
for provider in "${PROVIDERS[@]}"; do
    script="$(script_for_provider "${provider}")"
    echo ""
    rc=0
    bash "${script}" "${EXTRA_ARGS[@]}" || rc=$?
    if [[ "${rc}" -ne 0 ]]; then
        echo "[WARN] ${provider} exited with status ${rc}; continuing with remaining providers." >&2
        FAILED_PROVIDERS+=("${provider}(rc=${rc})")
    fi
done

echo ""
echo "========================================================================"
echo "GENERATION RUN FINISHED — exports (when produced) are in: ${REPO_ROOT}/${EXPORT_DIR}"
echo "========================================================================"
ls -lh "${EXPORT_DIR}"/*.jsonl 2>/dev/null || true
echo ""
echo "Next steps (Qwen3-4B Tier 1 training):"
echo "  python3 training/prepare_dataset.py --cognitive-dir ${EXPORT_DIR} --output-dir data/processed_v2"
echo "  python3 training/train_lora.py --data-dir data/processed_v2 --output-dir checkpoints/qwen3-4b-icarus-lora"
echo "  python3 training/merge_and_export.py --adapter-dir checkpoints/qwen3-4b-icarus-lora"

if [[ ${#FAILED_PROVIDERS[@]} -gt 0 ]]; then
    echo "" >&2
    echo "[WARN] Providers with failures: ${FAILED_PROVIDERS[*]}" >&2
    exit 2
fi
