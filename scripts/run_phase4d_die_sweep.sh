#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_phase4d_die_sweep.sh

Phase 4D-A runs full-die MPI sweeps to diagnose rank/NUMA stability.
The default cases are:
  1die: NUMA 12-15      -> 4p
  2die: NUMA 8-15       -> 8p
  3die: NUMA 0-3,8-15   -> 12p
  4die: NUMA 0-15       -> 16p

Default model path:
  FFN tiled + FFN packed-weight HBM staging
  FlashAttention + KV packed tile cache
  HBM workspace enabled
  Patch GEMM K-blocking enabled, K_TILE=1536
  Patch/Const Embed detail enabled

Environment overrides:
  FUXI_NOVA_PHASE4D_LOG_DIR              default: <repo>/../logs_nova/phase4-d/die-sweep
  FUXI_NOVA_PHASE4D_CASES                default: "1die 2die 3die 4die"
  FUXI_NOVA_PHASE4D_ONE_DIE_NUMA_LIST    default: 12-15
  FUXI_NOVA_PHASE4D_TWO_DIE_NUMA_LIST    default: 8-15
  FUXI_NOVA_PHASE4D_THREE_DIE_NUMA_LIST  default: 0-3,8-15
  FUXI_NOVA_PHASE4D_FOUR_DIE_NUMA_LIST   default: 0-15
  FUXI_NOVA_PHASE4D_REBUILD_EACH         default: 0
  FUXI_NOVA_SKIP_BUILD                   inherited; after first run, later cases skip build
  FUXI_NOVA_PREPARE_NUMA_ASSETS=1        optionally duplicate assets before each MPI launch

Notes:
  - If you really want the diagnostic 13p case from "0-4,8-15", run:
      FUXI_NOVA_PHASE4D_CASES=3die \
      FUXI_NOVA_PHASE4D_THREE_DIE_NUMA_LIST=0-4,8-15 \
      scripts/run_phase4d_die_sweep.sh
  - 1p correctness is intentionally disabled here. This script is for multi-rank stability/perf.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

LOG_DIR="${FUXI_NOVA_PHASE4D_LOG_DIR:-${PROJECT_DIR}/../logs_nova/phase4-d/die-sweep}"
RUN_CASES_RAW="${FUXI_NOVA_PHASE4D_CASES:-1die 2die 3die 4die}"
ONE_DIE_NUMA_LIST="${FUXI_NOVA_PHASE4D_ONE_DIE_NUMA_LIST:-12-15}"
TWO_DIE_NUMA_LIST="${FUXI_NOVA_PHASE4D_TWO_DIE_NUMA_LIST:-8-15}"
THREE_DIE_NUMA_LIST="${FUXI_NOVA_PHASE4D_THREE_DIE_NUMA_LIST:-0-3,8-15}"
FOUR_DIE_NUMA_LIST="${FUXI_NOVA_PHASE4D_FOUR_DIE_NUMA_LIST:-0-15}"
REBUILD_EACH="${FUXI_NOVA_PHASE4D_REBUILD_EACH:-0}"
PATCH_GEMM_K_TILE="${FUXI_NOVA_PATCH_GEMM_K_TILE:-1536}"
TILE_ROWS="${FUXI_NOVA_FFN_TILE_ROWS:-512}"

normalize_flag() {
    case "$1" in
        1|ON|on|true|TRUE|yes|YES) echo 1 ;;
        0|OFF|off|false|FALSE|no|NO) echo 0 ;;
        *) echo "$1" ;;
    esac
}

REBUILD_EACH="$(normalize_flag "${REBUILD_EACH}")"
mkdir -p "${LOG_DIR}"

count_numa_list() {
    local raw="${1// /}"
    local count=0
    local -a tokens=()
    local token
    IFS=',' read -r -a tokens <<< "${raw}"
    for token in "${tokens[@]}"; do
        if [[ "${token}" =~ ^([0-9]+)-([0-9]+)$ ]]; then
            local start="${BASH_REMATCH[1]}"
            local end="${BASH_REMATCH[2]}"
            if ((start > end)); then
                echo "invalid descending NUMA range: ${token}" >&2
                exit 2
            fi
            count=$((count + end - start + 1))
        elif [[ "${token}" =~ ^[0-9]+$ ]]; then
            count=$((count + 1))
        else
            echo "invalid NUMA token: ${token}" >&2
            exit 2
        fi
    done
    echo "${count}"
}

case_enabled() {
    local name="$1"
    local item
    for item in ${RUN_CASES_RAW}; do
        if [[ "${item}" == "all" || "${item}" == "${name}" ]]; then
            return 0
        fi
    done
    return 1
}

skip_build_for_case() {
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
    local label="$1"
    local numa_list="$2"
    local built="$3"
    local np
    local skip_build
    local numa_tag
    local log_path

    np="$(count_numa_list "${numa_list}")"
    skip_build="$(skip_build_for_case "${built}")"
    numa_tag="${numa_list//,/_}"
    log_path="${LOG_DIR}/${label}-${np}p-numa${numa_tag}.log"

    echo "Phase4D-A ${label}: np=${np} numa_list=${numa_list} patch_k_tile=${PATCH_GEMM_K_TILE} log=${log_path} skip_build=${skip_build}"
    FUXI_NOVA_SKIP_BUILD="${skip_build}" \
    FUXI_NOVA_LOG_PATH="${log_path}" \
    FUXI_NOVA_MPI_NP="${np}" \
    FUXI_NOVA_NUMA_LIST="${numa_list}" \
    FUXI_NOVA_RANK_NUMA_OFFSET=0 \
    FUXI_NOVA_CHECK=0 \
    FUXI_NOVA_CHECK_ALL_RANKS=0 \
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
    FUXI_NOVA_PATCH_GEMM_KBLOCKED=1 \
    FUXI_NOVA_PATCH_GEMM_K_TILE="${PATCH_GEMM_K_TILE}" \
    FUXI_NOVA_HBM_WORKSPACE=1 \
    FUXI_NOVA_MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-1}" \
    FUXI_NOVA_MEMORY_DETAIL="${FUXI_NOVA_MEMORY_DETAIL:-0}" \
        "${SCRIPT_DIR}/run_one_step_mpi.sh"
}

built=0
if case_enabled "1die"; then
    run_case "1die" "${ONE_DIE_NUMA_LIST}" "${built}"
    built=1
fi
if case_enabled "2die"; then
    run_case "2die" "${TWO_DIE_NUMA_LIST}" "${built}"
    built=1
fi
if case_enabled "3die"; then
    run_case "3die" "${THREE_DIE_NUMA_LIST}" "${built}"
    built=1
fi
if case_enabled "4die"; then
    run_case "4die" "${FOUR_DIE_NUMA_LIST}" "${built}"
    built=1
fi

echo "Phase4D-A die sweep complete: ${LOG_DIR}"
