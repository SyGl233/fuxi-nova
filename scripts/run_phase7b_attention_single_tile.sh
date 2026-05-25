#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_phase7b_attention_single_tile.sh

Phase 7B validates the specialized FlashAttention single-KV-tile path.
It uses the current best production stack with flash_kv_tile=640.

Environment overrides:
  FUXI_NOVA_PHASE7B_LOG_DIR       default: <repo>/../logs_nova/phase7-b
  FUXI_NOVA_PHASE7B_LOG_TAG       default: single-kv640-a2
  FUXI_NOVA_PHASE7B_RUN_8P        default: 1
  FUXI_NOVA_PHASE7B_RUN_1P_CHECK  default: 1
  FUXI_NOVA_SKIP_BUILD            default: 0 for first run, then 1 inside this script
  FUXI_NOVA_BUILD_DIR             default inherited by run_one_step*.sh
  FUXI_NOVA_REPEAT                default: 1
  FUXI_NOVA_WARMUP                default: 0
  FUXI_NOVA_THREADS               default: 36
  FUXI_NOVA_MPI_NP                default: 8 for 8p
  FUXI_NOVA_NUMA_LIST             default: 8-15 for 8p

Generated logs:
  <log_dir>/<tag>-8p.log
  <log_dir>/<tag>-1p-check.log
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

LOG_DIR="${FUXI_NOVA_PHASE7B_LOG_DIR:-${PROJECT_DIR}/../logs_nova/phase7-b}"
LOG_TAG="${FUXI_NOVA_PHASE7B_LOG_TAG:-single-kv640-a2}"
RUN_8P="${FUXI_NOVA_PHASE7B_RUN_8P:-1}"
RUN_1P_CHECK="${FUXI_NOVA_PHASE7B_RUN_1P_CHECK:-1}"
INITIAL_SKIP_BUILD="${FUXI_NOVA_SKIP_BUILD:-0}"

mkdir -p "${LOG_DIR}"

normalize_flag() {
    case "$1" in
        1|ON|on|true|TRUE|yes|YES) echo 1 ;;
        0|OFF|off|false|FALSE|no|NO) echo 0 ;;
        *) echo "$1" ;;
    esac
}

run_common_env() {
    local log_path="$1"
    local skip_build="$2"
    shift 2

    FUXI_NOVA_SKIP_BUILD="${skip_build}" \
    FUXI_NOVA_LOG_PATH="${log_path}" \
    FUXI_NOVA_HBM_WORKSPACE=1 \
    FUXI_NOVA_FFN_WEIGHT_STAGE=1 \
    FUXI_NOVA_ATTENTION_WEIGHT_STAGE=1 \
    FUXI_NOVA_FLASH_ATTENTION=1 \
    FUXI_NOVA_FLASH_QKV_PREPACK=0 \
    FUXI_NOVA_FLASH_KV_CACHE=1 \
    FUXI_NOVA_FLASH_KV_TILE=640 \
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
    log_path="${LOG_DIR}/${LOG_TAG}-8p.log"
    echo "Phase7B 8p single KV tile log=${log_path}"
    set_next_skip_build
    run_common_env "${log_path}" "${NEXT_SKIP_BUILD}" \
        env \
        FUXI_NOVA_MPI_NP="${FUXI_NOVA_MPI_NP:-8}" \
        FUXI_NOVA_NUMA_LIST="${FUXI_NOVA_NUMA_LIST:-8-15}" \
        FUXI_NOVA_CHECK=0 \
        FUXI_NOVA_CHECK_ALL_RANKS=0 \
        FUXI_NOVA_PROGRESS="${FUXI_NOVA_PROGRESS:-0}" \
        FUXI_NOVA_PRINT_AFFINITY="${FUXI_NOVA_PRINT_AFFINITY:-0}" \
        "${PROJECT_DIR}/scripts/run_one_step_mpi.sh"
fi

if [[ "${RUN_1P_CHECK}" == "1" ]]; then
    log_path="${LOG_DIR}/${LOG_TAG}-1p-check.log"
    echo "Phase7B 1p correctness single KV tile log=${log_path}"
    set_next_skip_build
    run_common_env "${log_path}" "${NEXT_SKIP_BUILD}" \
        env \
        FUXI_NOVA_MPI_NP=1 \
        FUXI_NOVA_NUMA_LIST=8 \
        FUXI_NOVA_CHECK=1 \
        FUXI_NOVA_CHECK_ALL_RANKS=0 \
        FUXI_NOVA_PROGRESS="${FUXI_NOVA_PROGRESS:-0}" \
        FUXI_NOVA_PRINT_AFFINITY="${FUXI_NOVA_PRINT_AFFINITY:-0}" \
        "${PROJECT_DIR}/scripts/run_one_step_mpi.sh"
fi

echo "Phase7B attention single KV tile run complete: ${LOG_DIR}"
