#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_phase9b_patch_pack_group_sweep.sh

Phase9B sweeps Patch Embed im2col/A-pack fusion group size:
  group=0: no-fusion base path, row-major patch_im2col -> K-blocked SME GEMM
  group=1: Phase9A path, one m-block A-pack + one prepacked-A GEMM call
  group=N: produce N adjacent m-block A-pack buffers, then call grouped prepacked-A GEMM once

Environment overrides:
  FUXI_NOVA_PHASE9B_LOG_DIR       default: <repo>/../logs_nova/phase9-b
  FUXI_NOVA_PHASE9B_GROUPS        default: 0,1,2,4,8
  FUXI_NOVA_PHASE9B_RUN_8P        default: 1
  FUXI_NOVA_PHASE9B_RUN_1P_CHECK  default: 1
  FUXI_NOVA_SKIP_BUILD            default: 0 for first run, then 1 inside this script
  FUXI_NOVA_MPI_NP                default: 8 for 8p
  FUXI_NOVA_NUMA_LIST             default: 8-15 for 8p

Generated logs:
  <log_dir>/base-8p.log
  <log_dir>/group1-8p.log
  <log_dir>/group2-8p.log
  <log_dir>/group4-8p.log
  <log_dir>/group8-8p.log
  <log_dir>/base-1p-check.log
  <log_dir>/group1-1p-check.log
  ...
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

LOG_DIR="${FUXI_NOVA_PHASE9B_LOG_DIR:-${PROJECT_DIR}/../logs_nova/phase9-b}"
GROUPS="${FUXI_NOVA_PHASE9B_GROUPS:-0,1,2,4,8}"
RUN_8P="${FUXI_NOVA_PHASE9B_RUN_8P:-1}"
RUN_1P_CHECK="${FUXI_NOVA_PHASE9B_RUN_1P_CHECK:-1}"
INITIAL_SKIP_BUILD="${FUXI_NOVA_SKIP_BUILD:-0}"

mkdir -p "${LOG_DIR}"

normalize_flag() {
    case "$1" in
        1|ON|on|true|TRUE|yes|YES) echo 1 ;;
        0|OFF|off|false|FALSE|no|NO) echo 0 ;;
        *) echo "$1" ;;
    esac
}

validate_group() {
    local group="$1"
    if ! [[ "${group}" =~ ^[0-9]+$ ]]; then
        echo "invalid Phase9B group: ${group}" >&2
        return 1
    fi
    if ((group < 0 || group > 16)); then
        echo "invalid Phase9B group: ${group}; supported range is 0..16; 0 means no-fusion base" >&2
        return 1
    fi
}

group_log_tag() {
    local group="$1"
    if ((group == 0)); then
        echo "base"
    else
        echo "group${group}"
    fi
}

run_common_env() {
    local log_path="$1"
    local skip_build="$2"
    local group="$3"
    shift 3
    local fusion=1
    local effective_group="${group}"
    if ((group == 0)); then
        fusion=0
        effective_group=1
    fi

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
    FUXI_NOVA_PATCH_IM2COL_PACK_FUSION="${fusion}" \
    FUXI_NOVA_PATCH_IM2COL_PACK_GROUP_BLOCKS="${effective_group}" \
    FUXI_NOVA_FFN_FUSED=1 \
    FUXI_NOVA_FFN_FUSED_K_TILE=1024 \
    FUXI_NOVA_FUSED_FFN_GATE=poly5 \
    FUXI_NOVA_FUSED_FFN_ZA=4za_alt \
    FUXI_NOVA_SMALL_OP_SVE=0 \
    FUXI_NOVA_FFN_RESIDUAL2_FUSION=1 \
    FUXI_NOVA_BLOCK_SUMMARY=1 \
    FUXI_NOVA_BLOCK_DETAIL="${FUXI_NOVA_BLOCK_DETAIL:-0}" \
    FUXI_NOVA_PATCH_EMBED_DETAIL=1 \
    FUXI_NOVA_MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-1}" \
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

IFS=',' read -r -a group_array <<< "${GROUPS}"
for group in "${group_array[@]}"; do
    group="${group//[[:space:]]/}"
    [[ -z "${group}" ]] && continue
    validate_group "${group}"
    log_tag="$(group_log_tag "${group}")"

    if [[ "${RUN_8P}" == "1" ]]; then
        log_path="${LOG_DIR}/${log_tag}-8p.log"
        echo "Phase9B 8p group=${group} tag=${log_tag} log=${log_path}"
        set_next_skip_build
        run_common_env "${log_path}" "${NEXT_SKIP_BUILD}" "${group}" \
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
        log_path="${LOG_DIR}/${log_tag}-1p-check.log"
        echo "Phase9B 1p check group=${group} tag=${log_tag} log=${log_path}"
        set_next_skip_build
        run_common_env "${log_path}" "${NEXT_SKIP_BUILD}" "${group}" \
            env \
            FUXI_NOVA_MPI_NP=1 \
            FUXI_NOVA_NUMA_LIST=8 \
            FUXI_NOVA_CHECK=1 \
            FUXI_NOVA_CHECK_ALL_RANKS=0 \
            FUXI_NOVA_PROGRESS="${FUXI_NOVA_PROGRESS:-0}" \
            FUXI_NOVA_PRINT_AFFINITY="${FUXI_NOVA_PRINT_AFFINITY:-0}" \
            "${PROJECT_DIR}/scripts/run_one_step_mpi.sh"
    fi
done

echo "Phase9B Patch A-pack group sweep complete: ${LOG_DIR}"
