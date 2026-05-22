#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_phase4a_attention_core_detail.sh

Phase 4A runs the current recommended one-step path and prints
attention_core_timing_summary for FlashAttention core bottleneck analysis.

Default path:
  FFN tiled + FFN packed-weight HBM staging
  FlashAttention + KV packed tile cache
  no Attention packed-weight staging

Environment overrides:
  FUXI_NOVA_PHASE4A_LOG_DIR       default: <repo>/../logs_nova/phase4-a
  FUXI_NOVA_PHASE4A_TILE_ROWS     default: 512
  FUXI_NOVA_PHASE4A_RUN_1P        default: 1
  FUXI_NOVA_PHASE4A_RUN_8P        default: 1
  FUXI_NOVA_PHASE4A_RUN_COMBO     default: 0; also run attention_weight_stage=1
  FUXI_NOVA_PHASE4A_CHECK         default: 0 for 8p, 1 for 1p
  FUXI_NOVA_PHASE4A_BLOCK_DETAIL  default: 0; set 1 for every-block deep lines
  FUXI_NOVA_PHASE4A_REBUILD_EACH  default: 0

Inherited one-step settings still work:
  FUXI_NOVA_NUMA_LIST=8-15
  FUXI_NOVA_CPU_BIND=304-339
  FUXI_NOVA_THREADS=36
  FUXI_NOVA_SKIP_BUILD=1

Generated logs:
  <log_dir>/main-tile<T>-1p.log
  <log_dir>/main-tile<T>-8p.log
  optionally combo-tile<T>-1p/8p.log
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

LOG_DIR="${FUXI_NOVA_PHASE4A_LOG_DIR:-${PROJECT_DIR}/../logs_nova/phase4-a}"
TILE_ROWS="${FUXI_NOVA_PHASE4A_TILE_ROWS:-512}"
RUN_1P="${FUXI_NOVA_PHASE4A_RUN_1P:-1}"
RUN_8P="${FUXI_NOVA_PHASE4A_RUN_8P:-1}"
RUN_COMBO="${FUXI_NOVA_PHASE4A_RUN_COMBO:-0}"
CHECK="${FUXI_NOVA_PHASE4A_CHECK:-}"
BLOCK_DETAIL="${FUXI_NOVA_PHASE4A_BLOCK_DETAIL:-0}"
REBUILD_EACH="${FUXI_NOVA_PHASE4A_REBUILD_EACH:-0}"

normalize_flag() {
    case "$1" in
        1|ON|on|true|TRUE|yes|YES) echo 1 ;;
        0|OFF|off|false|FALSE|no|NO) echo 0 ;;
        *) echo "$1" ;;
    esac
}

RUN_1P="$(normalize_flag "${RUN_1P}")"
RUN_8P="$(normalize_flag "${RUN_8P}")"
RUN_COMBO="$(normalize_flag "${RUN_COMBO}")"
BLOCK_DETAIL="$(normalize_flag "${BLOCK_DETAIL}")"
REBUILD_EACH="$(normalize_flag "${REBUILD_EACH}")"

if ! [[ "${TILE_ROWS}" =~ ^[0-9]+$ ]]; then
    echo "invalid FUXI_NOVA_PHASE4A_TILE_ROWS=${TILE_ROWS}" >&2
    exit 2
fi
if [[ "${RUN_1P}" != "1" && "${RUN_8P}" != "1" ]]; then
    echo "nothing to run: enable FUXI_NOVA_PHASE4A_RUN_1P=1 or FUXI_NOVA_PHASE4A_RUN_8P=1" >&2
    exit 2
fi

mkdir -p "${LOG_DIR}"

phase4a_skip_build() {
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
    local label="$2"
    local attention_weight_stage="$3"
    local built="$4"
    local log_path="${LOG_DIR}/${label}-tile${TILE_ROWS}-${np_kind}.log"
    local skip_build
    skip_build="$(phase4a_skip_build "${built}")"

    echo "Phase4A ${np_kind} ${label} tile_rows=${TILE_ROWS} attention_weight_stage=${attention_weight_stage} log=${log_path} skip_build=${skip_build}"
    if [[ "${np_kind}" == "8p" ]]; then
        FUXI_NOVA_SKIP_BUILD="${skip_build}" \
        FUXI_NOVA_LOG_PATH="${log_path}" \
        FUXI_NOVA_NUMA_LIST="${FUXI_NOVA_NUMA_LIST:-8-15}" \
        FUXI_NOVA_CHECK="${CHECK:-0}" \
        FUXI_NOVA_BLOCK_SUMMARY=1 \
        FUXI_NOVA_BLOCK_DETAIL="${BLOCK_DETAIL}" \
        FUXI_NOVA_FFN_TILED=1 \
        FUXI_NOVA_FFN_TILE_ROWS="${TILE_ROWS}" \
        FUXI_NOVA_FFN_GATE_PACK=0 \
        FUXI_NOVA_FFN_WEIGHT_STAGE=1 \
        FUXI_NOVA_FFN_WEIGHT_PREFETCH=0 \
        FUXI_NOVA_FFN_WEIGHT_PREFETCH_ASYNC=0 \
        FUXI_NOVA_ATTENTION_WEIGHT_STAGE="${attention_weight_stage}" \
        FUXI_NOVA_FLASH_ATTENTION=1 \
        FUXI_NOVA_FLASH_QKV_PREPACK=0 \
        FUXI_NOVA_FLASH_KV_CACHE=1 \
        FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING=1 \
        FUXI_NOVA_HBM_WORKSPACE=1 \
        FUXI_NOVA_MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-1}" \
            "${SCRIPT_DIR}/run_one_step_mpi.sh"
    else
        FUXI_NOVA_SKIP_BUILD="${skip_build}" \
        FUXI_NOVA_LOG_PATH="${log_path}" \
        FUXI_NOVA_CHECK="${CHECK:-1}" \
        FUXI_NOVA_BLOCK_SUMMARY=1 \
        FUXI_NOVA_BLOCK_DETAIL="${BLOCK_DETAIL}" \
        FUXI_NOVA_FFN_TILED=1 \
        FUXI_NOVA_FFN_TILE_ROWS="${TILE_ROWS}" \
        FUXI_NOVA_FFN_GATE_PACK=0 \
        FUXI_NOVA_FFN_WEIGHT_STAGE=1 \
        FUXI_NOVA_FFN_WEIGHT_PREFETCH=0 \
        FUXI_NOVA_FFN_WEIGHT_PREFETCH_ASYNC=0 \
        FUXI_NOVA_ATTENTION_WEIGHT_STAGE="${attention_weight_stage}" \
        FUXI_NOVA_FLASH_ATTENTION=1 \
        FUXI_NOVA_FLASH_QKV_PREPACK=0 \
        FUXI_NOVA_FLASH_KV_CACHE=1 \
        FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING=1 \
        FUXI_NOVA_HBM_WORKSPACE=1 \
        FUXI_NOVA_MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-1}" \
            "${SCRIPT_DIR}/run_one_step.sh"
    fi
}

single_built=0
mpi_built=0

if [[ "${RUN_1P}" == "1" ]]; then
    run_case 1p main 0 "${single_built}"
    single_built=1
    if [[ "${RUN_COMBO}" == "1" ]]; then
        run_case 1p combo 1 "${single_built}"
    fi
fi

if [[ "${RUN_8P}" == "1" ]]; then
    run_case 8p main 0 "${mpi_built}"
    mpi_built=1
    if [[ "${RUN_COMBO}" == "1" ]]; then
        run_case 8p combo 1 "${mpi_built}"
    fi
fi

echo "Phase4A attention core detail complete: ${LOG_DIR}"
