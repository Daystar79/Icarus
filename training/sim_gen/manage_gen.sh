#!/usr/bin/env bash
# manage_gen.sh — start / stop / restart / status / logs for Icarus parallel data gen.
# Resumable: already-saved (card_file, beat_id) rows in data/raw/day_gen_*.jsonl are skipped.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUNTIME_DIR="${REPO_ROOT}/runtime/gen"
PID_FILE="${RUNTIME_DIR}/gen.pid"
LOG_FILE="${RUNTIME_DIR}/gen.log"
PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
GEN_SCRIPT="${SCRIPT_DIR}/run_parallel_gen.py"
CLI_BIN="${SIMULACRA_CLI:-${REPO_ROOT}/../Simulacra/target/release/simulacra-cli}"

mkdir -p "${RUNTIME_DIR}" "${REPO_ROOT}/data/raw"

is_running() {
    if [[ -f "${PID_FILE}" ]]; then
        local pid
        pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

count_saved() {
    local agy_n=0 vibe_n=0
    [[ -f "${REPO_ROOT}/data/raw/day_gen_agy.jsonl" ]] && agy_n="$(wc -l < "${REPO_ROOT}/data/raw/day_gen_agy.jsonl")"
    [[ -f "${REPO_ROOT}/data/raw/day_gen_vibe.jsonl" ]] && vibe_n="$(wc -l < "${REPO_ROOT}/data/raw/day_gen_vibe.jsonl")"
    echo "agy=${agy_n}, vibe=${vibe_n}, total=$((agy_n + vibe_n))"
}

cmd_start() {
    shift || true
    if is_running; then
        echo "Already running (pid=$(cat "${PID_FILE}")). Use '$0 restart' to restart."
        return 0
    fi
    if [[ ! -x "${CLI_BIN}" ]]; then
        echo "Building release simulacra-cli..."
        cargo build --release --manifest-path "${REPO_ROOT}/../Simulacra/Cargo.toml" -p simulacra-cli
    fi
    echo "Starting parallel generator (saved so far: $(count_saved))..."
    SIMULACRA_CLI="${CLI_BIN}" nohup "${PYTHON_BIN}" -u "${GEN_SCRIPT}" "$@" >> "${LOG_FILE}" 2>&1 < /dev/null &
    local pid=$!
    echo "${pid}" > "${PID_FILE}"
    sleep 1
    if kill -0 "${pid}" 2>/dev/null; then
        echo "Started (pid=${pid}). Log: ${LOG_FILE}"
    else
        rm -f "${PID_FILE}"
        echo "Failed to start. Check ${LOG_FILE}:"
        tail -n 20 "${LOG_FILE}" || true
        return 1
    fi
}

cmd_stop() {
    if ! is_running; then
        rm -f "${PID_FILE}"
        echo "Not running. Saved: $(count_saved)"
        return 0
    fi
    local pid
    pid="$(cat "${PID_FILE}")"
    echo "Stopping generator (pid=${pid})..."
    kill "${pid}" 2>/dev/null || true
    for _ in {1..15}; do
        if ! kill -0 "${pid}" 2>/dev/null; then
            break
        fi
        sleep 1
    done
    if kill -0 "${pid}" 2>/dev/null; then
        echo "Force killing pid=${pid}..."
        kill -9 "${pid}" 2>/dev/null || true
    fi
    rm -f "${PID_FILE}"
    echo "Stopped. Saved: $(count_saved)"
}

cmd_status() {
    if is_running; then
        echo "RUNNING (pid=$(cat "${PID_FILE}")) | $(count_saved)"
    else
        echo "STOPPED | $(count_saved)"
    fi
    if [[ -f "${LOG_FILE}" ]]; then
        echo "--- last 10 log lines ---"
        tail -n 10 "${LOG_FILE}"
    fi
}

case "${1:-status}" in
    start)   cmd_start "$@" ;;
    stop)    cmd_stop ;;
    restart) cmd_stop; shift || true; cmd_start start "$@" ;;
    status)  cmd_status ;;
    logs)    tail -n "${2:-40}" "${LOG_FILE}" ;;
    *)
        echo "Usage: $0 {start [args...]|stop|restart [args...]|status|logs [N]}"
        exit 2
        ;;
esac
