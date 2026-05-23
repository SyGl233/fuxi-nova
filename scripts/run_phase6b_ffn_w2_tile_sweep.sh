#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_phase6b_ffn_w2_tile_sweep.sh

Phase 6B runs the current optimized one-step path and sweeps FFN row blocking.
It has two independent sweeps:
  1. FFN tile_rows sweep: W1/W3/gate/W2 all use the same row tile.
  2. W2-only tile_rows sweep: W1/W3/gate use a fixed tile_rows, then W2 is split
     into smaller row chunks after gate.

Environment overrides:
  FUXI_NOVA_PHASE6B_LOG_DIR           default: <repo>/../logs_nova/phase6-b
  FUXI_NOVA_PHASE6B_RUN_8P            default: 1
  FUXI_NOVA_PHASE6B_RUN_1P            default: 0
  FUXI_NOVA_PHASE6B_RUN_TILE_SWEEP    default: 1
  FUXI_NOVA_PHASE6B_RUN_W2_SWEEP      default: 1
  FUXI_NOVA_PHASE6B_TILE_ROWS         default: "256 384 512 768 1024"
  FUXI_NOVA_PHASE6B_BASE_TILE_ROWS    default: 512
  FUXI_NOVA_PHASE6B_W2_TILE_ROWS      default: "64 128 256 512"
  FUXI_NOVA_PHASE6B_CHECK             default: 0; 8p should usually keep this 0
  FUXI_NOVA_PHASE6B_CHECK_1P          default: 1
  FUXI_NOVA_PHASE6B_REBUILD_EACH      default: 0

Stable target defaults:
  1p: FUXI_NOVA_CPU_BIND=304-339
  8p: FUXI_NOVA_NUMA_LIST=8-15

Generated examples:
  <log_dir>/tile256-w2same-8p.log
  <log_dir>/tile512-w264-8p.log

This script intentionally uses FUXI_NOVA_FFN_GATE_IMPL=sve_fexpa as the Phase6A
recommended main path. Override individual FUXI_NOVA_* variables if a diagnostic
run needs a different configuration.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

LOG_DIR="${FUXI_NOVA_PHASE6B_LOG_DIR:-${PROJECT_DIR}/../logs_nova/phase6-b}"
RUN_8P="${FUXI_NOVA_PHASE6B_RUN_8P:-1}"
RUN_1P="${FUXI_NOVA_PHASE6B_RUN_1P:-0}"
RUN_TILE_SWEEP="${FUXI_NOVA_PHASE6B_RUN_TILE_SWEEP:-1}"
RUN_W2_SWEEP="${FUXI_NOVA_PHASE6B_RUN_W2_SWEEP:-1}"
TILE_ROWS_RAW="${FUXI_NOVA_PHASE6B_TILE_ROWS:-256 384 512 768 1024}"
BASE_TILE_ROWS="${FUXI_NOVA_PHASE6B_BASE_TILE_ROWS:-512}"
W2_TILE_ROWS_RAW="${FUXI_NOVA_PHASE6B_W2_TILE_ROWS:-64 128 256 512}"
CHECK="${FUXI_NOVA_PHASE6B_CHECK:-0}"
CHECK_1P="${FUXI_NOVA_PHASE6B_CHECK_1P:-1}"
REBUILD_EACH="${FUXI_NOVA_PHASE6B_REBUILD_EACH:-0}"

TILE_ROWS_RAW="${TILE_ROWS_RAW//,/ }"
W2_TILE_ROWS_RAW="${W2_TILE_ROWS_RAW//,/ }"

mkdir -p "${LOG_DIR}"

normalize_flag() {
    case "$1" in
        1|ON|on|true|TRUE|yes|YES) echo 1 ;;
        0|OFF|off|false|FALSE|no|NO) echo 0 ;;
        *) echo "$1" ;;
    esac
}

RUN_8P="$(normalize_flag "${RUN_8P}")"
RUN_1P="$(normalize_flag "${RUN_1P}")"
RUN_TILE_SWEEP="$(normalize_flag "${RUN_TILE_SWEEP}")"
RUN_W2_SWEEP="$(normalize_flag "${RUN_W2_SWEEP}")"
CHECK="$(normalize_flag "${CHECK}")"
CHECK_1P="$(normalize_flag "${CHECK_1P}")"
REBUILD_EACH="$(normalize_flag "${REBUILD_EACH}")"

if [[ "${RUN_8P}" != "1" && "${RUN_1P}" != "1" ]]; then
    echo "nothing to run: enable FUXI_NOVA_PHASE6B_RUN_8P=1 or FUXI_NOVA_PHASE6B_RUN_1P=1" >&2
    exit 2
fi
if [[ "${RUN_TILE_SWEEP}" != "1" && "${RUN_W2_SWEEP}" != "1" ]]; then
    echo "nothing to run: enable tile sweep or W2 sweep" >&2
    exit 2
fi
if ! [[ "${BASE_TILE_ROWS}" =~ ^[0-9]+$ ]]; then
    echo "invalid FUXI_NOVA_PHASE6B_BASE_TILE_ROWS=${BASE_TILE_ROWS}" >&2
    exit 2
fi

declare -a TILE_ROWS=()
declare -a W2_TILE_ROWS=()
read -r -a TILE_ROWS <<< "${TILE_ROWS_RAW}"
read -r -a W2_TILE_ROWS <<< "${W2_TILE_ROWS_RAW}"

validate_rows() {
    local value="$1"
    local name="$2"
    if ! [[ "${value}" =~ ^[0-9]+$ ]]; then
        echo "invalid ${name}: ${value}" >&2
        exit 2
    fi
}

phase6b_skip_build() {
    local built="$1"
    if [[ "${REBUILD_EACH}" == "1" ]]; then
        echo "${FUXI_NOVA_SKIP_BUILD:-0}"
    elif [[ "${built}" == "1" ]]; then
        echo 1
    else
        echo "${FUXI_NOVA_SKIP_BUILD:-0}"
    fi
}

run_common_env() {
    local log_path="$1"
    local ffn_tile_rows="$2"
    local ffn_w2_tile_rows="$3"
    local check="$4"
    local skip_build="$5"
    shift 5

    FUXI_NOVA_SKIP_BUILD="${skip_build}" \
    FUXI_NOVA_LOG_PATH="${log_path}" \
    FUXI_NOVA_CHECK="${check}" \
    FUXI_NOVA_BLOCK_SUMMARY=1 \
    FUXI_NOVA_BLOCK_DETAIL="${FUXI_NOVA_BLOCK_DETAIL:-0}" \
    FUXI_NOVA_FFN_TILED=1 \
    FUXI_NOVA_FFN_TILE_ROWS="${ffn_tile_rows}" \
    FUXI_NOVA_FFN_W2_TILE_ROWS="${ffn_w2_tile_rows}" \
    FUXI_NOVA_FFN_GATE_PACK=0 \
    FUXI_NOVA_FFN_GATE_IMPL="${FUXI_NOVA_FFN_GATE_IMPL:-sve_fexpa}" \
    FUXI_NOVA_FFN_WEIGHT_STAGE="${FUXI_NOVA_FFN_WEIGHT_STAGE:-1}" \
    FUXI_NOVA_FFN_WEIGHT_PREFETCH="${FUXI_NOVA_FFN_WEIGHT_PREFETCH:-0}" \
    FUXI_NOVA_FFN_WEIGHT_PREFETCH_ASYNC="${FUXI_NOVA_FFN_WEIGHT_PREFETCH_ASYNC:-0}" \
    FUXI_NOVA_ATTENTION_WEIGHT_STAGE="${FUXI_NOVA_ATTENTION_WEIGHT_STAGE:-1}" \
    FUXI_NOVA_FLASH_ATTENTION="${FUXI_NOVA_FLASH_ATTENTION:-1}" \
    FUXI_NOVA_FLASH_QKV_PREPACK="${FUXI_NOVA_FLASH_QKV_PREPACK:-0}" \
    FUXI_NOVA_FLASH_KV_CACHE="${FUXI_NOVA_FLASH_KV_CACHE:-1}" \
    FUXI_NOVA_ATTENTION_SOFTMAX_IMPL="${FUXI_NOVA_ATTENTION_SOFTMAX_IMPL:-sve_fexpa_exp2}" \
    FUXI_NOVA_PATCH_GEMM_KBLOCKED="${FUXI_NOVA_PATCH_GEMM_KBLOCKED:-1}" \
    FUXI_NOVA_PATCH_GEMM_K_TILE="${FUXI_NOVA_PATCH_GEMM_K_TILE:-1536}" \
    FUXI_NOVA_HBM_WORKSPACE="${FUXI_NOVA_HBM_WORKSPACE:-1}" \
    FUXI_NOVA_MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-1}" \
        "$@"
}

run_8p_case() {
    local name="$1"
    local ffn_tile_rows="$2"
    local ffn_w2_tile_rows="$3"
    local built="$4"
    local log_path="${LOG_DIR}/${name}-8p.log"
    local skip_build
    skip_build="$(phase6b_skip_build "${built}")"

    echo "Phase6B 8p ${name}: tile_rows=${ffn_tile_rows} w2_tile_rows=${ffn_w2_tile_rows} log=${log_path} skip_build=${skip_build}"
    run_common_env "${log_path}" "${ffn_tile_rows}" "${ffn_w2_tile_rows}" "${CHECK}" "${skip_build}" \
        env FUXI_NOVA_NUMA_LIST="${FUXI_NOVA_NUMA_LIST:-8-15}" \
        "${SCRIPT_DIR}/run_one_step_mpi.sh"
}

run_1p_case() {
    local name="$1"
    local ffn_tile_rows="$2"
    local ffn_w2_tile_rows="$3"
    local built="$4"
    local log_path="${LOG_DIR}/${name}-1p.log"
    local skip_build
    skip_build="$(phase6b_skip_build "${built}")"

    echo "Phase6B 1p ${name}: tile_rows=${ffn_tile_rows} w2_tile_rows=${ffn_w2_tile_rows} log=${log_path} skip_build=${skip_build}"
    run_common_env "${log_path}" "${ffn_tile_rows}" "${ffn_w2_tile_rows}" "${CHECK_1P}" "${skip_build}" \
        env FUXI_NOVA_CPU_BIND="${FUXI_NOVA_CPU_BIND:-304-339}" \
        "${SCRIPT_DIR}/run_one_step.sh"
}

mpi_built=0
single_built=0

run_case() {
    local name="$1"
    local ffn_tile_rows="$2"
    local ffn_w2_tile_rows="$3"

    validate_rows "${ffn_tile_rows}" "tile_rows"
    validate_rows "${ffn_w2_tile_rows}" "w2_tile_rows"
    if ((ffn_w2_tile_rows > 0 && ffn_w2_tile_rows > ffn_tile_rows)); then
        echo "invalid case ${name}: w2_tile_rows must be <= tile_rows" >&2
        exit 2
    fi

    if [[ "${RUN_8P}" == "1" ]]; then
        run_8p_case "${name}" "${ffn_tile_rows}" "${ffn_w2_tile_rows}" "${mpi_built}"
        mpi_built=1
    fi
    if [[ "${RUN_1P}" == "1" ]]; then
        run_1p_case "${name}" "${ffn_tile_rows}" "${ffn_w2_tile_rows}" "${single_built}"
        single_built=1
    fi
}

if [[ "${RUN_TILE_SWEEP}" == "1" ]]; then
    for tile_rows in "${TILE_ROWS[@]}"; do
        run_case "tile${tile_rows}-w2same" "${tile_rows}" 0
    done
fi

if [[ "${RUN_W2_SWEEP}" == "1" ]]; then
    for w2_tile_rows in "${W2_TILE_ROWS[@]}"; do
        run_case "tile${BASE_TILE_ROWS}-w2${w2_tile_rows}" "${BASE_TILE_ROWS}" "${w2_tile_rows}"
    done
fi

echo "Phase6B sweep complete: ${LOG_DIR}"
