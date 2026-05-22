#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_phase3c_ffn_weight_hbm_stage.sh

Phase 3C compares the baseline HBM-workspace tiled FFN path with synchronous
FFN packed-weight HBM staging:
  baseline: use packed FFN weights directly from loaded DDR assets
  weightstage: before each block, copy W1/W3/W2 packed weights to HBM and use them for FFN GEMM

Environment overrides:
  FUXI_NOVA_PHASE3C_LOG_DIR       default: <repo>/../logs_nova/phase3-c
  FUXI_NOVA_PHASE3C_TILE_ROWS     default: 512
  FUXI_NOVA_PHASE3C_RUN_8P        default: 1
  FUXI_NOVA_PHASE3C_RUN_1P        default: 0
  FUXI_NOVA_PHASE3C_CHECK         default: 0
  FUXI_NOVA_PHASE3C_BLOCK_DETAIL  default: 0
  FUXI_NOVA_PHASE3C_REBUILD_EACH  default: 0

Inherited one-step settings still work, for example:
  FUXI_NOVA_NUMA_LIST=8-15
  FUXI_NOVA_CPU_BIND=304-339
  FUXI_NOVA_THREADS=36
  FUXI_NOVA_SKIP_BUILD=1

Generated logs:
  <log_dir>/baseline-tile<T>-8p.log
  <log_dir>/weightstage-tile<T>-8p.log
  optionally corresponding 1p logs.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

LOG_DIR="${FUXI_NOVA_PHASE3C_LOG_DIR:-${PROJECT_DIR}/../logs_nova/phase3-c}"
TILE_ROWS="${FUXI_NOVA_PHASE3C_TILE_ROWS:-512}"
RUN_8P="${FUXI_NOVA_PHASE3C_RUN_8P:-1}"
RUN_1P="${FUXI_NOVA_PHASE3C_RUN_1P:-0}"
CHECK="${FUXI_NOVA_PHASE3C_CHECK:-0}"
BLOCK_DETAIL="${FUXI_NOVA_PHASE3C_BLOCK_DETAIL:-0}"
REBUILD_EACH="${FUXI_NOVA_PHASE3C_REBUILD_EACH:-0}"

normalize_flag() {
    case "$1" in
        1|ON|on|true|TRUE|yes|YES) echo 1 ;;
        0|OFF|off|false|FALSE|no|NO) echo 0 ;;
        *) echo "$1" ;;
    esac
}

RUN_8P="$(normalize_flag "${RUN_8P}")"
RUN_1P="$(normalize_flag "${RUN_1P}")"
CHECK="$(normalize_flag "${CHECK}")"
BLOCK_DETAIL="$(normalize_flag "${BLOCK_DETAIL}")"
REBUILD_EACH="$(normalize_flag "${REBUILD_EACH}")"

if ! [[ "${TILE_ROWS}" =~ ^[0-9]+$ ]]; then
    echo "invalid FUXI_NOVA_PHASE3C_TILE_ROWS=${TILE_ROWS}" >&2
    exit 2
fi
if [[ "${RUN_8P}" != "1" && "${RUN_1P}" != "1" ]]; then
    echo "nothing to run: enable FUXI_NOVA_PHASE3C_RUN_8P=1 or FUXI_NOVA_PHASE3C_RUN_1P=1" >&2
    exit 2
fi

mkdir -p "${LOG_DIR}"

phase3c_skip_build() {
    local built="$1"
    if [[ "${REBUILD_EACH}" == "1" ]]; then
        echo "${FUXI_NOVA_SKIP_BUILD:-0}"
    elif [[ "${built}" == "1" ]]; then
        echo 1
    else
        echo "${FUXI_NOVA_SKIP_BUILD:-0}"
    fi
}

run_case() {
    local np_kind="$1"
    local weight_stage="$2"
    local built="$3"
    local label="baseline"
    if [[ "${weight_stage}" == "1" ]]; then
        label="weightstage"
    fi
    local log_path="${LOG_DIR}/${label}-tile${TILE_ROWS}-${np_kind}.log"
    local skip_build
    skip_build="$(phase3c_skip_build "${built}")"

    echo "Phase3C ${np_kind} ${label} tile_rows=${TILE_ROWS} log=${log_path} skip_build=${skip_build}"
    if [[ "${np_kind}" == "8p" ]]; then
        FUXI_NOVA_SKIP_BUILD="${skip_build}" \
        FUXI_NOVA_LOG_PATH="${log_path}" \
        FUXI_NOVA_NUMA_LIST="${FUXI_NOVA_NUMA_LIST:-8-15}" \
        FUXI_NOVA_CHECK="${CHECK}" \
        FUXI_NOVA_BLOCK_SUMMARY=1 \
        FUXI_NOVA_BLOCK_DETAIL="${BLOCK_DETAIL}" \
        FUXI_NOVA_FFN_TILED=1 \
        FUXI_NOVA_FFN_TILE_ROWS="${TILE_ROWS}" \
        FUXI_NOVA_FFN_GATE_PACK=0 \
        FUXI_NOVA_FFN_WEIGHT_STAGE="${weight_stage}" \
        FUXI_NOVA_FLASH_ATTENTION=1 \
        FUXI_NOVA_FLASH_QKV_PREPACK=0 \
        FUXI_NOVA_FLASH_KV_CACHE=1 \
        FUXI_NOVA_HBM_WORKSPACE=1 \
        FUXI_NOVA_MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-1}" \
            "${SCRIPT_DIR}/run_one_step_mpi.sh"
    else
        FUXI_NOVA_SKIP_BUILD="${skip_build}" \
        FUXI_NOVA_LOG_PATH="${log_path}" \
        FUXI_NOVA_CHECK="${CHECK}" \
        FUXI_NOVA_BLOCK_SUMMARY=1 \
        FUXI_NOVA_BLOCK_DETAIL="${BLOCK_DETAIL}" \
        FUXI_NOVA_FFN_TILED=1 \
        FUXI_NOVA_FFN_TILE_ROWS="${TILE_ROWS}" \
        FUXI_NOVA_FFN_GATE_PACK=0 \
        FUXI_NOVA_FFN_WEIGHT_STAGE="${weight_stage}" \
        FUXI_NOVA_FLASH_ATTENTION=1 \
        FUXI_NOVA_FLASH_QKV_PREPACK=0 \
        FUXI_NOVA_FLASH_KV_CACHE=1 \
        FUXI_NOVA_HBM_WORKSPACE=1 \
        FUXI_NOVA_MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-1}" \
            "${SCRIPT_DIR}/run_one_step.sh"
    fi
}

mpi_built=0
single_built=0

if [[ "${RUN_8P}" == "1" ]]; then
    run_case 8p 0 "${mpi_built}"
    mpi_built=1
    run_case 8p 1 "${mpi_built}"
fi

if [[ "${RUN_1P}" == "1" ]]; then
    run_case 1p 0 "${single_built}"
    single_built=1
    run_case 1p 1 "${single_built}"
fi

echo "Phase3C FFN weight HBM staging comparison complete: ${LOG_DIR}"
