#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export FUXI_NOVA_BUILD_DIR="${FUXI_NOVA_BUILD_DIR:-build-stage9-conv}"
export FUXI_NOVA_LOG_DIR="${FUXI_NOVA_LOG_DIR:-${PROJECT_DIR}/../logs_nova/stage9-c}"
export FUXI_NOVA_LOG_NAME="${FUXI_NOVA_LOG_NAME:-v1.log}"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_stage9c.sh

Environment overrides:
  FUXI_NOVA_BUILD_DIR       default: build-stage9-conv
  FUXI_NOVA_SKIP_BUILD=1    skip scripts/compile.sh
  FUXI_NOVA_DUMP_ROOT       default: dump/stage9_b/py_ref/latest
  FUXI_NOVA_WEIGHT_ROOT     default: .
  FUXI_NOVA_REPEAT          default: 1
  FUXI_NOVA_WARMUP          default: 0
  FUXI_NOVA_THREADS         default: 36
  FUXI_NOVA_M_BLOCK         default: 64
  FUXI_NOVA_CPU_BIND        default: 0-35
  FUXI_NOVA_USE_NUMACTL=0   run without numactl binding
  FUXI_NOVA_LOG_DIR         default: <repo>/../logs_nova/stage9-c
  FUXI_NOVA_LOG_NAME        default: v1.log

Stage9-C runs:
  final_h TokenMajor -> one fused upper/lower GEMM-based SmoothDeconv
  -> col2im scatter with stride=9,kernel=12,pad=1,crop=1801x3600.
  It reuses Stage9-B dump and existing upper/lower deconv weight files.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

DUMP_ROOT="${FUXI_NOVA_DUMP_ROOT:-dump/stage9_b/py_ref/latest}"
WEIGHT_ROOT="${FUXI_NOVA_WEIGHT_ROOT:-.}"
REPEAT="${FUXI_NOVA_REPEAT:-1}"
WARMUP="${FUXI_NOVA_WARMUP:-0}"
THREADS="${FUXI_NOVA_THREADS:-36}"
M_BLOCK="${FUXI_NOVA_M_BLOCK:-64}"
CPU_BIND="${FUXI_NOVA_CPU_BIND:-0-35}"
USE_NUMACTL="${FUXI_NOVA_USE_NUMACTL:-1}"
LOG_PATH="${FUXI_NOVA_LOG_DIR}/${FUXI_NOVA_LOG_NAME}"

mkdir -p "${FUXI_NOVA_LOG_DIR}"

run_stage9c() {
    cd "${PROJECT_DIR}"

    echo "FuxiNova Stage9-C run"
    echo "project_dir=${PROJECT_DIR}"
    echo "build_dir=${FUXI_NOVA_BUILD_DIR}"
    echo "dump_root=${DUMP_ROOT}"
    echo "weight_root=${WEIGHT_ROOT}"
    echo "repeat=${REPEAT} warmup=${WARMUP} threads=${THREADS} m_block=${M_BLOCK}"
    echo "cpu_bind=${CPU_BIND} use_numactl=${USE_NUMACTL}"
    echo "log_path=${LOG_PATH}"
    date

    if [[ "${FUXI_NOVA_SKIP_BUILD:-0}" != "1" ]]; then
        "${PROJECT_DIR}/scripts/compile.sh" conv_deconv_flow_bench
    fi

    local binary="${PROJECT_DIR}/${FUXI_NOVA_BUILD_DIR}/conv_deconv_flow_bench"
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

    local prefix_text=""
    if ((${#run_prefix[@]} > 0)); then
        prefix_text="${run_prefix[*]} "
    fi
    local -a args=("stage9c" "${DUMP_ROOT}" "${WEIGHT_ROOT}" "${REPEAT}" "${WARMUP}" "${THREADS}" "${M_BLOCK}")

    echo "${prefix_text}${binary} ${args[*]}"
    if ((${#run_prefix[@]} > 0)); then
        "${run_prefix[@]}" "${binary}" "${args[@]}"
    else
        "${binary}" "${args[@]}"
    fi

    echo
    echo "FuxiNova Stage9-C run complete"
    date
}

set +e
run_stage9c 2>&1 | tee "${LOG_PATH}"
status=${PIPESTATUS[0]}
set -e
exit "${status}"
