#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_phase7a_attention_tile_sweep.sh

Phase 7A sweeps the FlashAttention KV tile size while keeping Q tile fixed at 128.
The default path uses the current best production stack and runs 8p on NUMA8-15.

Environment overrides:
  FUXI_NOVA_PHASE7A_LOG_DIR       default: <repo>/../logs_nova/phase7-a
  FUXI_NOVA_PHASE7A_KV_TILES      default: "64 128 256 320 640"
  FUXI_NOVA_PHASE7A_RUN_8P        default: 1
  FUXI_NOVA_PHASE7A_RUN_1P_CHECK  default: 0; optional final DIDA check for selected tiles, launched as MPI np=1
  FUXI_NOVA_PHASE7A_CHECK_TILES   default: "320 640"
  FUXI_NOVA_SKIP_BUILD            default: 0 for first run, then 1 inside this script
  FUXI_NOVA_BUILD_DIR             default inherited by run_one_step*.sh
  FUXI_NOVA_REPEAT                default: 1
  FUXI_NOVA_WARMUP                default: 0
  FUXI_NOVA_THREADS               default: 36
  FUXI_NOVA_MPI_NP                default: 8
  FUXI_NOVA_NUMA_LIST             default: 8-15

Generated logs:
  <log_dir>/kv64-8p.log
  <log_dir>/kv128-8p.log
  ...
  <log_dir>/kv128-1p-check.log when FUXI_NOVA_PHASE7A_RUN_1P_CHECK=1
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

LOG_DIR="${FUXI_NOVA_PHASE7A_LOG_DIR:-${PROJECT_DIR}/../logs_nova/phase7-a}"
KV_TILES_RAW="${FUXI_NOVA_PHASE7A_KV_TILES:-64 128 256 320 640}"
CHECK_TILES_RAW="${FUXI_NOVA_PHASE7A_CHECK_TILES:-320 640}"
RUN_8P="${FUXI_NOVA_PHASE7A_RUN_8P:-1}"
RUN_1P_CHECK="${FUXI_NOVA_PHASE7A_RUN_1P_CHECK:-0}"
INITIAL_SKIP_BUILD="${FUXI_NOVA_SKIP_BUILD:-0}"

KV_TILES_RAW="${KV_TILES_RAW//,/ }"
CHECK_TILES_RAW="${CHECK_TILES_RAW//,/ }"

mkdir -p "${LOG_DIR}"

declare -a KV_TILES=()
declare -a CHECK_TILES=()
read -r -a KV_TILES <<< "${KV_TILES_RAW}"
read -r -a CHECK_TILES <<< "${CHECK_TILES_RAW}"

normalize_flag() {
    case "$1" in
        1|ON|on|true|TRUE|yes|YES) echo 1 ;;
        0|OFF|off|false|FALSE|no|NO) echo 0 ;;
        *) echo "$1" ;;
    esac
}

run_common_env() {
    local tile="$1"
    local log_path="$2"
    local skip_build="$3"
    shift 3

    FUXI_NOVA_SKIP_BUILD="${skip_build}" \
    FUXI_NOVA_LOG_PATH="${log_path}" \
    FUXI_NOVA_HBM_WORKSPACE=1 \
    FUXI_NOVA_FFN_WEIGHT_STAGE=1 \
    FUXI_NOVA_ATTENTION_WEIGHT_STAGE=1 \
    FUXI_NOVA_FLASH_ATTENTION=1 \
    FUXI_NOVA_FLASH_QKV_PREPACK=0 \
    FUXI_NOVA_FLASH_KV_CACHE=1 \
    FUXI_NOVA_FLASH_KV_TILE="${tile}" \
    FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING=1 \
    FUXI_NOVA_ATTENTION_SOFTMAX_IMPL=sve_fexpa_exp2 \
    FUXI_NOVA_PATCH_GEMM_KBLOCKED=1 \
    FUXI_NOVA_PATCH_GEMM_K_TILE=1536 \
    FUXI_NOVA_FFN_FUSED=1 \
    FUXI_NOVA_FFN_FUSED_K_TILE=1024 \
    FUXI_NOVA_FUSED_FFN_GATE=poly5 \
    FUXI_NOVA_FUSED_FFN_ZA=4za_alt \
    FUXI_NOVA_BLOCK_SUMMARY=1 \
    FUXI_NOVA_BLOCK_DETAIL=0 \
    FUXI_NOVA_PATCH_EMBED_DETAIL=0 \
    FUXI_NOVA_MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-0}" \
    FUXI_NOVA_MEMORY_DETAIL="${FUXI_NOVA_MEMORY_DETAIL:-0}" \
    "$@"
}

build_done=0
set_next_skip_build() {
    if [[ "${INITIAL_SKIP_BUILD}" == "1" || "${build_done}" == "1" ]]; then
        NEXT_SKIP_BUILD=1
    else
        build_done=1
        NEXT_SKIP_BUILD=0
    fi
}

RUN_8P="$(normalize_flag "${RUN_8P}")"
RUN_1P_CHECK="$(normalize_flag "${RUN_1P_CHECK}")"

if [[ "${RUN_8P}" == "1" ]]; then
    for tile in "${KV_TILES[@]}"; do
        log_path="${LOG_DIR}/kv${tile}-8p.log"
        echo "Phase7A 8p KV tile=${tile} log=${log_path}"
        set_next_skip_build
        run_common_env "${tile}" "${log_path}" "${NEXT_SKIP_BUILD}" \
            env \
            FUXI_NOVA_MPI_NP="${FUXI_NOVA_MPI_NP:-8}" \
            FUXI_NOVA_NUMA_LIST="${FUXI_NOVA_NUMA_LIST:-8-15}" \
            FUXI_NOVA_CHECK=0 \
            FUXI_NOVA_CHECK_ALL_RANKS=0 \
            FUXI_NOVA_PROGRESS="${FUXI_NOVA_PROGRESS:-0}" \
            FUXI_NOVA_PRINT_AFFINITY="${FUXI_NOVA_PRINT_AFFINITY:-0}" \
            "${PROJECT_DIR}/scripts/run_one_step_mpi.sh"
    done
fi

if [[ "${RUN_1P_CHECK}" == "1" ]]; then
    for tile in "${CHECK_TILES[@]}"; do
        log_path="${LOG_DIR}/kv${tile}-1p-check.log"
        echo "Phase7A 1p correctness KV tile=${tile} log=${log_path}"
        set_next_skip_build
        run_common_env "${tile}" "${log_path}" "${NEXT_SKIP_BUILD}" \
            env \
            FUXI_NOVA_MPI_NP=1 \
            FUXI_NOVA_NUMA_LIST=8 \
            FUXI_NOVA_CHECK=1 \
            FUXI_NOVA_CHECK_ALL_RANKS=0 \
            FUXI_NOVA_PROGRESS="${FUXI_NOVA_PROGRESS:-0}" \
            FUXI_NOVA_PRINT_AFFINITY="${FUXI_NOVA_PRINT_AFFINITY:-0}" \
            "${PROJECT_DIR}/scripts/run_one_step_mpi.sh"
    done
fi

echo "Phase7A attention KV tile sweep complete: ${LOG_DIR}"
