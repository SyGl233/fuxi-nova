#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_phase3a_ffn_sweep.sh

Phase 3A runs B3 FlashAttention + HBM workspace while sweeping FFN tile_rows.
The production binary prints ffn_timing_summary, so block_detail is not needed
for the default sweep.

Environment overrides:
  FUXI_NOVA_PHASE3A_TILE_ROWS       default: "256 512 768 1024"
  FUXI_NOVA_PHASE3A_LOG_DIR         default: <repo>/../logs_nova/phase3-a
  FUXI_NOVA_PHASE3A_RUN_8P          default: 1
  FUXI_NOVA_PHASE3A_RUN_1P          default: 0
  FUXI_NOVA_PHASE3A_BLOCK_DETAIL    default: 0; set 1 only for short diagnostic runs
  FUXI_NOVA_PHASE3A_CHECK           default: 0
  FUXI_NOVA_PHASE3A_REBUILD_EACH    default: 0

Inherited one-step settings still work, for example:
  FUXI_NOVA_NUMA_LIST=8-15
  FUXI_NOVA_CPU_BIND=304-339
  FUXI_NOVA_THREADS=36
  FUXI_NOVA_M_BLOCK=64
  FUXI_NOVA_SKIP_BUILD=1

Generated logs:
  <log_dir>/tile256-8p.log
  <log_dir>/tile512-8p.log
  ...
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

TILE_ROWS_RAW="${FUXI_NOVA_PHASE3A_TILE_ROWS:-256 512 768 1024}"
TILE_ROWS_RAW="${TILE_ROWS_RAW//,/ }"
LOG_DIR="${FUXI_NOVA_PHASE3A_LOG_DIR:-${PROJECT_DIR}/../logs_nova/phase3-a}"
RUN_8P="${FUXI_NOVA_PHASE3A_RUN_8P:-1}"
RUN_1P="${FUXI_NOVA_PHASE3A_RUN_1P:-0}"
BLOCK_DETAIL="${FUXI_NOVA_PHASE3A_BLOCK_DETAIL:-0}"
CHECK="${FUXI_NOVA_PHASE3A_CHECK:-0}"
REBUILD_EACH="${FUXI_NOVA_PHASE3A_REBUILD_EACH:-0}"

mkdir -p "${LOG_DIR}"

declare -a TILE_ROWS=()
read -r -a TILE_ROWS <<< "${TILE_ROWS_RAW}"
if ((${#TILE_ROWS[@]} == 0)); then
    echo "empty FUXI_NOVA_PHASE3A_TILE_ROWS" >&2
    exit 2
fi

normalize_flag() {
    case "$1" in
        1|ON|on|true|TRUE|yes|YES) echo 1 ;;
        0|OFF|off|false|FALSE|no|NO) echo 0 ;;
        *) echo "$1" ;;
    esac
}

RUN_8P="$(normalize_flag "${RUN_8P}")"
RUN_1P="$(normalize_flag "${RUN_1P}")"
BLOCK_DETAIL="$(normalize_flag "${BLOCK_DETAIL}")"
CHECK="$(normalize_flag "${CHECK}")"
REBUILD_EACH="$(normalize_flag "${REBUILD_EACH}")"

if [[ "${RUN_8P}" != "1" && "${RUN_1P}" != "1" ]]; then
    echo "nothing to run: enable FUXI_NOVA_PHASE3A_RUN_8P=1 or FUXI_NOVA_PHASE3A_RUN_1P=1" >&2
    exit 2
fi

phase3a_skip_build() {
    local built="$1"
    if [[ "${REBUILD_EACH}" == "1" ]]; then
        echo "${FUXI_NOVA_SKIP_BUILD:-0}"
    elif [[ "${built}" == "1" ]]; then
        echo 1
    else
        echo "${FUXI_NOVA_SKIP_BUILD:-0}"
    fi
}

run_8p_case() {
    local tile_rows="$1"
    local built="$2"
    local log_path="${LOG_DIR}/tile${tile_rows}-8p.log"
    local skip_build
    skip_build="$(phase3a_skip_build "${built}")"

    echo "Phase3A 8p tile_rows=${tile_rows} log=${log_path} skip_build=${skip_build}"
    FUXI_NOVA_SKIP_BUILD="${skip_build}" \
    FUXI_NOVA_LOG_PATH="${log_path}" \
    FUXI_NOVA_NUMA_LIST="${FUXI_NOVA_NUMA_LIST:-8-15}" \
    FUXI_NOVA_CHECK="${CHECK}" \
    FUXI_NOVA_BLOCK_SUMMARY=1 \
    FUXI_NOVA_BLOCK_DETAIL="${BLOCK_DETAIL}" \
    FUXI_NOVA_FFN_TILED=1 \
    FUXI_NOVA_FFN_TILE_ROWS="${tile_rows}" \
    FUXI_NOVA_FLASH_ATTENTION=1 \
    FUXI_NOVA_FLASH_QKV_PREPACK=0 \
    FUXI_NOVA_FLASH_KV_CACHE=1 \
    FUXI_NOVA_HBM_WORKSPACE=1 \
    FUXI_NOVA_MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-1}" \
        "${SCRIPT_DIR}/run_one_step_mpi.sh"
}

run_1p_case() {
    local tile_rows="$1"
    local built="$2"
    local log_path="${LOG_DIR}/tile${tile_rows}-1p.log"
    local skip_build
    skip_build="$(phase3a_skip_build "${built}")"

    echo "Phase3A 1p tile_rows=${tile_rows} log=${log_path} skip_build=${skip_build}"
    FUXI_NOVA_SKIP_BUILD="${skip_build}" \
    FUXI_NOVA_LOG_PATH="${log_path}" \
    FUXI_NOVA_CHECK="${CHECK}" \
    FUXI_NOVA_BLOCK_SUMMARY=1 \
    FUXI_NOVA_BLOCK_DETAIL="${BLOCK_DETAIL}" \
    FUXI_NOVA_FFN_TILED=1 \
    FUXI_NOVA_FFN_TILE_ROWS="${tile_rows}" \
    FUXI_NOVA_FLASH_ATTENTION=1 \
    FUXI_NOVA_FLASH_QKV_PREPACK=0 \
    FUXI_NOVA_FLASH_KV_CACHE=1 \
    FUXI_NOVA_HBM_WORKSPACE=1 \
    FUXI_NOVA_MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-1}" \
        "${SCRIPT_DIR}/run_one_step.sh"
}

mpi_built=0
single_built=0

for tile_rows in "${TILE_ROWS[@]}"; do
    if ! [[ "${tile_rows}" =~ ^[0-9]+$ ]]; then
        echo "invalid tile_rows: ${tile_rows}" >&2
        exit 2
    fi

    if [[ "${RUN_8P}" == "1" ]]; then
        run_8p_case "${tile_rows}" "${mpi_built}"
        mpi_built=1
    fi

    if [[ "${RUN_1P}" == "1" ]]; then
        run_1p_case "${tile_rows}" "${single_built}"
        single_built=1
    fi
done

echo "Phase3A sweep complete: ${LOG_DIR}"
