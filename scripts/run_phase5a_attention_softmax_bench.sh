#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_phase5a_attention_softmax_bench.sh

Phase 5A runs a production-shaped FlashAttention online-softmax microbench.
It does not require SME code generation because it isolates scalar softmax
logic after QK has produced 128x128 score tiles.

Environment overrides:
  FUXI_NOVA_PHASE5A_LOG_DIR      default: <repo>/../logs_nova/phase5-a
  FUXI_NOVA_PHASE5A_LOG_NAME     default: attention_softmax_bench.log
  FUXI_NOVA_BUILD_DIR            default: build-phase5a-softmax
  FUXI_NOVA_SKIP_BUILD           default: 0
  FUXI_NOVA_THREADS              default: 36
  FUXI_NOVA_REPEAT               default: 5
  FUXI_NOVA_WARMUP               default: 1
  FUXI_NOVA_PHASE5A_SLICES       default: 3072
  FUXI_NOVA_PHASE5A_CASES        default: nomask,odd_mix,masked
  FUXI_NOVA_PHASE5A_IMPLS        default: prod_double,float_expf,poly_exp5,poly_exp7,fast_exp_bits
  FUXI_NOVA_PHASE5A_MODES        default: full,no_zero,no_write,no_acc_scale,math_only
  FUXI_NOVA_PHASE5A_DIST         default: normal; one of normal,wide,peaky
  FUXI_NOVA_PHASE5A_CHECK        default: 1
  FUXI_NOVA_PHASE5A_ENABLE_SVE   default: 0; auto-enabled if impl list contains "sve"
  FUXI_NOVA_CPU_BIND             default: 304-339; NUMA8 first 36 CPUs
  FUXI_NOVA_USE_NUMACTL          default: 1
  FUXI_NOVA_PIN_WORKERS          default: 1
  FUXI_NOVA_PIN_CPU_OFFSET       default: 0
  FUXI_NOVA_THREAD_TIMING        default: 0

Generated log:
  <log_dir>/<log_name>

Common examples:
  ./scripts/run_phase5a_attention_softmax_bench.sh

  FUXI_NOVA_PHASE5A_MODES=full \
  FUXI_NOVA_REPEAT=8 \
  ./scripts/run_phase5a_attention_softmax_bench.sh

  FUXI_NOVA_PHASE5A_DIST=wide \
  FUXI_NOVA_PHASE5A_IMPLS=prod_double,float_expf,poly_exp5,poly_exp7 \
  ./scripts/run_phase5a_attention_softmax_bench.sh

  FUXI_NOVA_PHASE5A_MODES=full,math_only \
  FUXI_NOVA_PHASE5A_IMPLS=prod_double,float_expf,poly_exp5,sve_poly_exp5,sve_poly_exp7,sve_fexpa_exp2 \
  ./scripts/run_phase5a_attention_softmax_bench.sh
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

LOG_DIR="${FUXI_NOVA_PHASE5A_LOG_DIR:-${PROJECT_DIR}/../logs_nova/phase5-a}"
LOG_NAME="${FUXI_NOVA_PHASE5A_LOG_NAME:-attention_softmax_bench.log}"
LOG_PATH="${FUXI_NOVA_LOG_PATH:-${LOG_DIR}/${LOG_NAME}}"
BUILD_DIR="${FUXI_NOVA_BUILD_DIR:-build-phase5a-softmax}"
THREADS="${FUXI_NOVA_THREADS:-36}"
REPEAT="${FUXI_NOVA_REPEAT:-5}"
WARMUP="${FUXI_NOVA_WARMUP:-1}"
SLICES="${FUXI_NOVA_PHASE5A_SLICES:-3072}"
CASES="${FUXI_NOVA_PHASE5A_CASES:-nomask,odd_mix,masked}"
IMPLS="${FUXI_NOVA_PHASE5A_IMPLS:-prod_double,float_expf,poly_exp5,poly_exp7,fast_exp_bits}"
MODES="${FUXI_NOVA_PHASE5A_MODES:-full,no_zero,no_write,no_acc_scale,math_only}"
DIST="${FUXI_NOVA_PHASE5A_DIST:-normal}"
CHECK="${FUXI_NOVA_PHASE5A_CHECK:-1}"
ENABLE_SVE="${FUXI_NOVA_PHASE5A_ENABLE_SVE:-${FUXI_NOVA_ENABLE_SVE:-0}}"
CPU_BIND="${FUXI_NOVA_CPU_BIND:-304-339}"
USE_NUMACTL="${FUXI_NOVA_USE_NUMACTL:-1}"

if [[ "${IMPLS}" == *sve* || "${IMPLS}" == *SVE* ]]; then
    ENABLE_SVE=1
fi

if [[ "${ENABLE_SVE}" == "1" || "${ENABLE_SVE}" == "ON" || "${ENABLE_SVE}" == "on" || "${ENABLE_SVE}" == "true" || "${ENABLE_SVE}" == "TRUE" ]]; then
    CMAKE_ENABLE_SVE=ON
else
    CMAKE_ENABLE_SVE=OFF
fi

mkdir -p "$(dirname "${LOG_PATH}")"

run_phase5a() {
    cd "${PROJECT_DIR}"

    echo "FuxiNova Phase5A attention softmax bench"
    echo "project_dir=${PROJECT_DIR}"
    echo "build_dir=${BUILD_DIR}"
    echo "log_path=${LOG_PATH}"
    echo "threads=${THREADS} repeat=${REPEAT} warmup=${WARMUP} slices=${SLICES}"
    echo "cases=${CASES} impls=${IMPLS} modes=${MODES} dist=${DIST} check=${CHECK}"
    echo "enable_sve=${CMAKE_ENABLE_SVE}"
    echo "cpu_bind=${CPU_BIND} use_numactl=${USE_NUMACTL}"
    echo "pin_workers=${FUXI_NOVA_PIN_WORKERS:-1} pin_cpu_offset=${FUXI_NOVA_PIN_CPU_OFFSET:-0} thread_timing=${FUXI_NOVA_THREAD_TIMING:-0}"
    date

    if [[ "${FUXI_NOVA_SKIP_BUILD:-0}" != "1" ]]; then
        FUXI_NOVA_BUILD_DIR="${BUILD_DIR}" \
        FUXI_NOVA_BUILD_APP=OFF \
        FUXI_NOVA_BUILD_BENCH=ON \
        FUXI_NOVA_ENABLE_SME=OFF \
        FUXI_NOVA_ENABLE_SVE="${CMAKE_ENABLE_SVE}" \
        FUXI_NOVA_ENABLE_KBLAS=OFF \
        FUXI_NOVA_ENABLE_MPI=OFF \
        FUXI_NOVA_ENABLE_NUMA=OFF \
            "${SCRIPT_DIR}/compile.sh" attention_softmax_bench
    fi

    local binary="${PROJECT_DIR}/${BUILD_DIR}/attention_softmax_bench"
    if [[ ! -x "${binary}" ]]; then
        echo "missing executable: ${binary}" >&2
        return 1
    fi

    local -a run_prefix
    if [[ "${USE_NUMACTL}" != "0" ]] && command -v numactl >/dev/null 2>&1; then
        run_prefix=(numactl "--physcpubind=${CPU_BIND}" --localalloc)
    else
        run_prefix=()
    fi

    FUXI_NOVA_PIN_WORKERS="${FUXI_NOVA_PIN_WORKERS:-1}" \
    FUXI_NOVA_PIN_CPU_OFFSET="${FUXI_NOVA_PIN_CPU_OFFSET:-0}" \
    FUXI_NOVA_THREAD_TIMING="${FUXI_NOVA_THREAD_TIMING:-0}" \
        "${run_prefix[@]}" "${binary}" \
            --threads "${THREADS}" \
            --repeat "${REPEAT}" \
            --warmup "${WARMUP}" \
            --slices "${SLICES}" \
            --cases "${CASES}" \
            --impls "${IMPLS}" \
            --modes "${MODES}" \
            --dist "${DIST}" \
            --check "${CHECK}"

    date
}

run_phase5a 2>&1 | tee "${LOG_PATH}"

echo "Phase5A attention softmax bench complete: ${LOG_PATH}"
