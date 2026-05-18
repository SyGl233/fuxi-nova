#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export FUXI_NOVA_BUILD_DIR="${FUXI_NOVA_BUILD_DIR:-build-stage8-adaln}"
export FUXI_NOVA_LOG_DIR="${FUXI_NOVA_LOG_DIR:-${PROJECT_DIR}/../logs_nova/stage8-c1}"
export FUXI_NOVA_LOG_NAME="${FUXI_NOVA_LOG_NAME:-v1.log}"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_stage8c1.sh

Environment overrides:
  FUXI_NOVA_BUILD_DIR       default: build-stage8-adaln
  FUXI_NOVA_SKIP_BUILD=1    skip scripts/compile.sh
  FUXI_NOVA_DUMP_ROOT       default: dump/stage8_c/py_ref/latest
  FUXI_NOVA_WEIGHT_ROOT     default: .
  FUXI_NOVA_REPEAT          default: 10
  FUXI_NOVA_WARMUP          default: 2
  FUXI_NOVA_THREADS         default: 36
  FUXI_NOVA_CHECK           default: check
  FUXI_NOVA_CPU_BIND        default: 0-35
  FUXI_NOVA_USE_NUMACTL=0   run without numactl binding
  FUXI_NOVA_LOG_DIR         default: <repo>/../logs_nova/stage8-c1
  FUXI_NOVA_LOG_NAME        default: v1.log
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

DUMP_ROOT="${FUXI_NOVA_DUMP_ROOT:-dump/stage8_c/py_ref/latest}"
WEIGHT_ROOT="${FUXI_NOVA_WEIGHT_ROOT:-.}"
REPEAT="${FUXI_NOVA_REPEAT:-10}"
WARMUP="${FUXI_NOVA_WARMUP:-2}"
THREADS="${FUXI_NOVA_THREADS:-36}"
CHECK="${FUXI_NOVA_CHECK:-check}"
CPU_BIND="${FUXI_NOVA_CPU_BIND:-0-35}"
USE_NUMACTL="${FUXI_NOVA_USE_NUMACTL:-1}"
LOG_PATH="${FUXI_NOVA_LOG_DIR}/${FUXI_NOVA_LOG_NAME}"

mkdir -p "${FUXI_NOVA_LOG_DIR}"

run_stage8c1() {
    cd "${PROJECT_DIR}"

    echo "FuxiNova Stage8-C1 run"
    echo "project_dir=${PROJECT_DIR}"
    echo "build_dir=${FUXI_NOVA_BUILD_DIR}"
    echo "dump_root=${DUMP_ROOT}"
    echo "weight_root=${WEIGHT_ROOT}"
    echo "repeat=${REPEAT} warmup=${WARMUP} threads=${THREADS} check=${CHECK}"
    echo "cpu_bind=${CPU_BIND} use_numactl=${USE_NUMACTL}"
    echo "log_path=${LOG_PATH}"
    date

    if [[ "${FUXI_NOVA_SKIP_BUILD:-0}" != "1" ]]; then
        FUXI_NOVA_ENABLE_SME=OFF \
        FUXI_NOVA_ENABLE_SVE=OFF \
        FUXI_NOVA_ENABLE_KBLAS=OFF \
        "${PROJECT_DIR}/scripts/compile.sh" adaln_flow_bench
    fi

    local binary="${PROJECT_DIR}/${FUXI_NOVA_BUILD_DIR}/adaln_flow_bench"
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
    local -a args=(stage8c1 "${DUMP_ROOT}" "${WEIGHT_ROOT}" "${REPEAT}" "${WARMUP}" "${THREADS}" "${CHECK}")

    echo "${prefix_text}${binary} ${args[*]}"
    if ((${#run_prefix[@]} > 0)); then
        "${run_prefix[@]}" "${binary}" "${args[@]}"
    else
        "${binary}" "${args[@]}"
    fi

    echo
    echo "FuxiNova Stage8-C1 run complete"
    date
}

set +e
run_stage8c1 2>&1 | tee "${LOG_PATH}"
status=${PIPESTATUS[0]}
set -e
exit "${status}"
