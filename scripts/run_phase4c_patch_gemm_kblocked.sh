#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_phase4c_patch_gemm_kblocked.sh

Phase 4C-A sweeps the pure-SME K-blocked Patch Embed GEMM path.
It does not fuse im2col yet. The experiment answers whether full-K A-pack
is the main Patch GEMM bottleneck.

Default path:
  FFN tiled + FFN packed-weight HBM staging
  FlashAttention + KV packed tile cache
  HBM workspace enabled
  Patch/Const Embed detail enabled

Environment overrides:
  FUXI_NOVA_PHASE4C_LOG_DIR       default: <repo>/../logs_nova/phase4-c
  FUXI_NOVA_PHASE4C_K_TILES       default: "512 768 1024 1536 2048"
  FUXI_NOVA_PHASE4C_RUN_BASELINE  default: 1; also run full-K baseline
  FUXI_NOVA_PHASE4C_RUN_1P        default: 1
  FUXI_NOVA_PHASE4C_RUN_8P        default: 1
  FUXI_NOVA_PHASE4C_CHECK         default: 0 for 8p, 1 for 1p
  FUXI_NOVA_PHASE4C_REBUILD_EACH  default: 0

Inherited one-step settings still work:
  FUXI_NOVA_NUMA_LIST=8-15
  FUXI_NOVA_CPU_BIND=304-339
  FUXI_NOVA_THREADS=36
  FUXI_NOVA_SKIP_BUILD=1

Generated logs:
  <log_dir>/baseline-1p.log
  <log_dir>/ktile1536-1p.log
  <log_dir>/baseline-8p.log
  <log_dir>/ktile1536-8p.log
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

LOG_DIR="${FUXI_NOVA_PHASE4C_LOG_DIR:-${PROJECT_DIR}/../logs_nova/phase4-c}"
K_TILES_RAW="${FUXI_NOVA_PHASE4C_K_TILES:-512 768 1024 1536 2048}"
RUN_BASELINE="${FUXI_NOVA_PHASE4C_RUN_BASELINE:-1}"
RUN_1P="${FUXI_NOVA_PHASE4C_RUN_1P:-1}"
RUN_8P="${FUXI_NOVA_PHASE4C_RUN_8P:-1}"
CHECK="${FUXI_NOVA_PHASE4C_CHECK:-}"
REBUILD_EACH="${FUXI_NOVA_PHASE4C_REBUILD_EACH:-0}"
TILE_ROWS="${FUXI_NOVA_PHASE4C_FFN_TILE_ROWS:-512}"

normalize_flag() {
    case "$1" in
        1|ON|on|true|TRUE|yes|YES) echo 1 ;;
        0|OFF|off|false|FALSE|no|NO) echo 0 ;;
        *) echo "$1" ;;
    esac
}

RUN_BASELINE="$(normalize_flag "${RUN_BASELINE}")"
RUN_1P="$(normalize_flag "${RUN_1P}")"
RUN_8P="$(normalize_flag "${RUN_8P}")"
REBUILD_EACH="$(normalize_flag "${REBUILD_EACH}")"

if [[ "${RUN_1P}" != "1" && "${RUN_8P}" != "1" ]]; then
    echo "nothing to run: enable FUXI_NOVA_PHASE4C_RUN_1P=1 or FUXI_NOVA_PHASE4C_RUN_8P=1" >&2
    exit 2
fi

K_TILES_RAW="${K_TILES_RAW//,/ }"
read -r -a K_TILES <<< "${K_TILES_RAW}"
if ((${#K_TILES[@]} == 0)); then
    echo "empty FUXI_NOVA_PHASE4C_K_TILES" >&2
    exit 2
fi
for k_tile in "${K_TILES[@]}"; do
    if ! [[ "${k_tile}" =~ ^[0-9]+$ ]] || ((k_tile <= 0 || k_tile % 2 != 0)); then
        echo "invalid K tile: ${k_tile}; expected positive even integer" >&2
        exit 2
    fi
done

mkdir -p "${LOG_DIR}"

phase4c_skip_build() {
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
    local patch_kblocked="$3"
    local patch_k_tile="$4"
    local built="$5"
    local log_path="${LOG_DIR}/${label}-${np_kind}.log"
    local skip_build
    skip_build="$(phase4c_skip_build "${built}")"

    echo "Phase4C-A ${np_kind} ${label} patch_kblocked=${patch_kblocked} patch_k_tile=${patch_k_tile} log=${log_path} skip_build=${skip_build}"
    if [[ "${np_kind}" == "8p" ]]; then
        FUXI_NOVA_SKIP_BUILD="${skip_build}" \
        FUXI_NOVA_LOG_PATH="${log_path}" \
        FUXI_NOVA_NUMA_LIST="${FUXI_NOVA_NUMA_LIST:-8-15}" \
        FUXI_NOVA_CHECK="${CHECK:-0}" \
        FUXI_NOVA_PROGRESS=1 \
        FUXI_NOVA_BLOCK_SUMMARY=1 \
        FUXI_NOVA_BLOCK_DETAIL=0 \
        FUXI_NOVA_PATCH_EMBED_DETAIL=1 \
        FUXI_NOVA_FFN_TILED=1 \
        FUXI_NOVA_FFN_TILE_ROWS="${TILE_ROWS}" \
        FUXI_NOVA_FFN_GATE_PACK=0 \
        FUXI_NOVA_FFN_WEIGHT_STAGE=1 \
        FUXI_NOVA_FFN_WEIGHT_PREFETCH=0 \
        FUXI_NOVA_FFN_WEIGHT_PREFETCH_ASYNC=0 \
        FUXI_NOVA_ATTENTION_WEIGHT_STAGE=0 \
        FUXI_NOVA_FLASH_ATTENTION=1 \
        FUXI_NOVA_FLASH_QKV_PREPACK=0 \
        FUXI_NOVA_FLASH_KV_CACHE=1 \
        FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING=0 \
        FUXI_NOVA_PATCH_GEMM_KBLOCKED="${patch_kblocked}" \
        FUXI_NOVA_PATCH_GEMM_K_TILE="${patch_k_tile}" \
        FUXI_NOVA_HBM_WORKSPACE=1 \
        FUXI_NOVA_MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-1}" \
            "${SCRIPT_DIR}/run_one_step_mpi.sh"
    else
        FUXI_NOVA_SKIP_BUILD="${skip_build}" \
        FUXI_NOVA_LOG_PATH="${log_path}" \
        FUXI_NOVA_CHECK="${CHECK:-1}" \
        FUXI_NOVA_PROGRESS=1 \
        FUXI_NOVA_BLOCK_SUMMARY=1 \
        FUXI_NOVA_BLOCK_DETAIL=0 \
        FUXI_NOVA_PATCH_EMBED_DETAIL=1 \
        FUXI_NOVA_FFN_TILED=1 \
        FUXI_NOVA_FFN_TILE_ROWS="${TILE_ROWS}" \
        FUXI_NOVA_FFN_GATE_PACK=0 \
        FUXI_NOVA_FFN_WEIGHT_STAGE=1 \
        FUXI_NOVA_FFN_WEIGHT_PREFETCH=0 \
        FUXI_NOVA_FFN_WEIGHT_PREFETCH_ASYNC=0 \
        FUXI_NOVA_ATTENTION_WEIGHT_STAGE=0 \
        FUXI_NOVA_FLASH_ATTENTION=1 \
        FUXI_NOVA_FLASH_QKV_PREPACK=0 \
        FUXI_NOVA_FLASH_KV_CACHE=1 \
        FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING=0 \
        FUXI_NOVA_PATCH_GEMM_KBLOCKED="${patch_kblocked}" \
        FUXI_NOVA_PATCH_GEMM_K_TILE="${patch_k_tile}" \
        FUXI_NOVA_HBM_WORKSPACE=1 \
        FUXI_NOVA_MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-1}" \
            "${SCRIPT_DIR}/run_one_step.sh"
    fi
}

single_built=0
mpi_built=0

if [[ "${RUN_1P}" == "1" ]]; then
    if [[ "${RUN_BASELINE}" == "1" ]]; then
        run_case 1p baseline 0 1536 "${single_built}"
        single_built=1
    fi
    for k_tile in "${K_TILES[@]}"; do
        run_case 1p "ktile${k_tile}" 1 "${k_tile}" "${single_built}"
        single_built=1
    done
fi

if [[ "${RUN_8P}" == "1" ]]; then
    if [[ "${RUN_BASELINE}" == "1" ]]; then
        run_case 8p baseline 0 1536 "${mpi_built}"
        mpi_built=1
    fi
    for k_tile in "${K_TILES[@]}"; do
        run_case 8p "ktile${k_tile}" 1 "${k_tile}" "${mpi_built}"
        mpi_built=1
    done
fi

echo "Phase4C-A patch GEMM K-blocking sweep complete: ${LOG_DIR}"
