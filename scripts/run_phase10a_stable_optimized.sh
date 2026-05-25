#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_phase10a_stable_optimized.sh [1p|8p|16p|custom]

This script runs the current stable optimized one-step path.
It is a thin wrapper over scripts/run_one_step_mpi.sh, keeping the same MPI,
rankfile, NUMA duplication, HBM node inference, and asset layout behavior.

Stable optimization defaults:
  HBM workspace                         ON
  FFN packed weight HBM stage            ON
  Attention packed weight HBM stage      ON
  FlashAttention                         ON
  Flash KV cache                         ON
  Flash KV tile                          640
  Attention softmax                      sve_fexpa_exp2
  Patch Embed K-blocked GEMM             ON, K tile 1536
  Patch im2col/A-pack fusion             OFF by default; Phase9A still ablation
  Fused FFN SME worker                   ON, K tile 1024
  Fused FFN gate approximation           poly5
  Fused FFN ZA strategy                  4za_alt
  residual2 fusion                       ON
  small-op SVE                           OFF by default

Mode defaults:
  1p   -> FUXI_NOVA_MPI_NP=1,  FUXI_NOVA_NUMA_LIST=8,    check=1
  8p   -> FUXI_NOVA_MPI_NP=8,  FUXI_NOVA_NUMA_LIST=8-15, check=0
  16p  -> FUXI_NOVA_MPI_NP=16, FUXI_NOVA_NUMA_LIST=0-15, check=0
  custom -> use FUXI_NOVA_MPI_NP and FUXI_NOVA_NUMA_LIST

Common overrides:
  FUXI_NOVA_MPI_NP                 override process count
  FUXI_NOVA_NUMA_LIST              override rank NUMA list, e.g. 0-15 or 0-3,8-15
  FUXI_NOVA_RANK_NUMA_OFFSET       rotate rank->NUMA mapping, default: 0
  FUXI_NOVA_THREADS                default: 36
  FUXI_NOVA_CPUS_PER_RANK          default: FUXI_NOVA_THREADS
  FUXI_NOVA_CHECK                  default: 1 for 1p, otherwise 0
  FUXI_NOVA_CHECK_ALL_RANKS        default: 0
  FUXI_NOVA_SKIP_BUILD             default: 0; set 1 to reuse existing binary
  FUXI_NOVA_PREPARE_NUMA_ASSETS    default: 0; set 1 if duplicated assets are missing
  FUXI_NOVA_STABLE_LOG_DIR         default: <repo>/../logs_nova/phase10-a
  FUXI_NOVA_LOG_PATH               optional full log path
  FUXI_NOVA_PROGRESS               default: 0
  FUXI_NOVA_PRINT_AFFINITY         default: 0
  FUXI_NOVA_MEMORY_REPORT          default: 0
  FUXI_NOVA_PATCH_EMBED_DETAIL     default: 0
  FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING default: 1

Examples:
  scripts/run_phase10a_stable_optimized.sh 1p
  scripts/run_phase10a_stable_optimized.sh 8p
  scripts/run_phase10a_stable_optimized.sh 16p

  FUXI_NOVA_SKIP_BUILD=1 \
  FUXI_NOVA_NUMA_LIST=0-15 \
  scripts/run_phase10a_stable_optimized.sh 16p

  FUXI_NOVA_MPI_NP=12 \
  FUXI_NOVA_NUMA_LIST=0-3,8-15 \
  scripts/run_phase10a_stable_optimized.sh custom
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

MODE="${1:-${FUXI_NOVA_STABLE_MODE:-8p}}"
case "${MODE}" in
    1|1p)
        DEFAULT_NP=1
        DEFAULT_NUMA_LIST=8
        DEFAULT_CHECK=1
        MODE_TAG=1p
        ;;
    8|8p)
        DEFAULT_NP=8
        DEFAULT_NUMA_LIST=8-15
        DEFAULT_CHECK=0
        MODE_TAG=8p
        ;;
    16|16p)
        DEFAULT_NP=16
        DEFAULT_NUMA_LIST=0-15
        DEFAULT_CHECK=0
        MODE_TAG=16p
        ;;
    custom)
        DEFAULT_NP="${FUXI_NOVA_MPI_NP:-8}"
        DEFAULT_NUMA_LIST="${FUXI_NOVA_NUMA_LIST:-8-15}"
        DEFAULT_CHECK=0
        MODE_TAG=custom
        ;;
    *)
        echo "unknown mode: ${MODE}; expected 1p, 8p, 16p, or custom" >&2
        exit 1
        ;;
esac

NP="${FUXI_NOVA_MPI_NP:-${DEFAULT_NP}}"
NUMA_LIST="${FUXI_NOVA_NUMA_LIST:-${DEFAULT_NUMA_LIST}}"
CHECK="${FUXI_NOVA_CHECK:-${DEFAULT_CHECK}}"
LOG_DIR="${FUXI_NOVA_STABLE_LOG_DIR:-${PROJECT_DIR}/../logs_nova/phase10-a}"
SAFE_NUMA_TAG="$(printf '%s' "${NUMA_LIST}" | tr ',' '_' | tr ':' '_' | tr -cd '[:alnum:]_.-')"
LOG_NAME="${FUXI_NOVA_LOG_NAME:-stable-${MODE_TAG}-np${NP}-numa${SAFE_NUMA_TAG}.log}"
LOG_PATH="${FUXI_NOVA_LOG_PATH:-${LOG_DIR}/${LOG_NAME}}"

mkdir -p "$(dirname "${LOG_PATH}")"

echo "Phase10A stable optimized run"
echo "mode=${MODE_TAG} np=${NP} numa_list=${NUMA_LIST} check=${CHECK}"
echo "log_path=${LOG_PATH}"
echo "note: override FUXI_NOVA_NUMA_LIST for custom NUMA binding"

FUXI_NOVA_MPI_NP="${NP}" \
FUXI_NOVA_NUMA_LIST="${NUMA_LIST}" \
FUXI_NOVA_CHECK="${CHECK}" \
FUXI_NOVA_CHECK_ALL_RANKS="${FUXI_NOVA_CHECK_ALL_RANKS:-0}" \
FUXI_NOVA_LOG_PATH="${LOG_PATH}" \
FUXI_NOVA_HBM_WORKSPACE="${FUXI_NOVA_HBM_WORKSPACE:-1}" \
FUXI_NOVA_FFN_WEIGHT_STAGE="${FUXI_NOVA_FFN_WEIGHT_STAGE:-1}" \
FUXI_NOVA_ATTENTION_WEIGHT_STAGE="${FUXI_NOVA_ATTENTION_WEIGHT_STAGE:-1}" \
FUXI_NOVA_FLASH_ATTENTION="${FUXI_NOVA_FLASH_ATTENTION:-1}" \
FUXI_NOVA_FLASH_QKV_PREPACK="${FUXI_NOVA_FLASH_QKV_PREPACK:-0}" \
FUXI_NOVA_FLASH_KV_CACHE="${FUXI_NOVA_FLASH_KV_CACHE:-1}" \
FUXI_NOVA_FLASH_KV_TILE="${FUXI_NOVA_FLASH_KV_TILE:-640}" \
FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING="${FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING:-1}" \
FUXI_NOVA_ATTENTION_SOFTMAX_IMPL="${FUXI_NOVA_ATTENTION_SOFTMAX_IMPL:-sve_fexpa_exp2}" \
FUXI_NOVA_PATCH_GEMM_KBLOCKED="${FUXI_NOVA_PATCH_GEMM_KBLOCKED:-1}" \
FUXI_NOVA_PATCH_GEMM_K_TILE="${FUXI_NOVA_PATCH_GEMM_K_TILE:-1536}" \
FUXI_NOVA_PATCH_IM2COL_PACK_FUSION="${FUXI_NOVA_PATCH_IM2COL_PACK_FUSION:-0}" \
FUXI_NOVA_PATCH_IM2COL_PACK_GROUP_BLOCKS="${FUXI_NOVA_PATCH_IM2COL_PACK_GROUP_BLOCKS:-1}" \
FUXI_NOVA_FFN_FUSED="${FUXI_NOVA_FFN_FUSED:-1}" \
FUXI_NOVA_FFN_FUSED_K_TILE="${FUXI_NOVA_FFN_FUSED_K_TILE:-1024}" \
FUXI_NOVA_FUSED_FFN_GATE="${FUXI_NOVA_FUSED_FFN_GATE:-poly5}" \
FUXI_NOVA_FUSED_FFN_ZA="${FUXI_NOVA_FUSED_FFN_ZA:-4za_alt}" \
FUXI_NOVA_SMALL_OP_SVE="${FUXI_NOVA_SMALL_OP_SVE:-0}" \
FUXI_NOVA_FFN_RESIDUAL2_FUSION="${FUXI_NOVA_FFN_RESIDUAL2_FUSION:-1}" \
FUXI_NOVA_BLOCK_SUMMARY="${FUXI_NOVA_BLOCK_SUMMARY:-1}" \
FUXI_NOVA_BLOCK_DETAIL="${FUXI_NOVA_BLOCK_DETAIL:-0}" \
FUXI_NOVA_PATCH_EMBED_DETAIL="${FUXI_NOVA_PATCH_EMBED_DETAIL:-0}" \
FUXI_NOVA_MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-0}" \
FUXI_NOVA_MEMORY_DETAIL="${FUXI_NOVA_MEMORY_DETAIL:-0}" \
FUXI_NOVA_PROGRESS="${FUXI_NOVA_PROGRESS:-0}" \
FUXI_NOVA_PRINT_AFFINITY="${FUXI_NOVA_PRINT_AFFINITY:-0}" \
FUXI_NOVA_THREADS="${FUXI_NOVA_THREADS:-36}" \
FUXI_NOVA_CPUS_PER_RANK="${FUXI_NOVA_CPUS_PER_RANK:-${FUXI_NOVA_THREADS:-36}}" \
FUXI_NOVA_PIN_WORKERS="${FUXI_NOVA_PIN_WORKERS:-1}" \
FUXI_NOVA_PIN_CPU_OFFSET="${FUXI_NOVA_PIN_CPU_OFFSET:-0}" \
FUXI_NOVA_THREAD_TIMING="${FUXI_NOVA_THREAD_TIMING:-0}" \
FUXI_NOVA_MPI_PASSIVE_WAIT="${FUXI_NOVA_MPI_PASSIVE_WAIT:-1}" \
FUXI_NOVA_MPI_POLL_US="${FUXI_NOVA_MPI_POLL_US:-1000}" \
FUXI_NOVA_ENABLE_NUMA_DUPLICATION="${FUXI_NOVA_ENABLE_NUMA_DUPLICATION:-1}" \
FUXI_NOVA_USE_NUMA_ASSETS="${FUXI_NOVA_USE_NUMA_ASSETS:-${FUXI_NOVA_ENABLE_NUMA_DUPLICATION:-1}}" \
FUXI_NOVA_PREPARE_NUMA_ASSETS="${FUXI_NOVA_PREPARE_NUMA_ASSETS:-0}" \
FUXI_NOVA_MPI_INIT_DEBUG="${FUXI_NOVA_MPI_INIT_DEBUG:-1}" \
    "${PROJECT_DIR}/scripts/run_one_step_mpi.sh"
