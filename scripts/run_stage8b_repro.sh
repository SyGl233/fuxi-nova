#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_stage8b_repro.sh

Purpose:
  Run Stage8-B Nova/Py modulation A/B under one build and one target-machine
  session. Use this for reproducible performance comparisons instead of
  comparing logs from different stages or different days.

Environment overrides:
  FUXI_NOVA_BUILD_DIR       default: build-stage5-block
  FUXI_NOVA_DUMP_ROOT       default: dump/stage7_a/py_ref/latest
  FUXI_NOVA_WEIGHT_ROOT     default: .
  FUXI_NOVA_REPRO_RUNS      default: 3
  FUXI_NOVA_REPEAT          default: 1
  FUXI_NOVA_WARMUP          default: 0
  FUXI_NOVA_THREADS         default: 36
  FUXI_NOVA_M_BLOCK         default: 64
  FUXI_NOVA_POST            default: scalar
  FUXI_NOVA_CHECK           default: perf
  FUXI_NOVA_CPU_BIND        default: 0-35
  FUXI_NOVA_USE_NUMACTL     default: 1
  FUXI_NOVA_LOG_DIR         default: <repo>/../logs_nova/stage8-b/repro_<timestamp>
  FUXI_NOVA_SKIP_BUILD=1    skip scripts/compile.sh
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

timestamp="$(date +%Y%m%d_%H%M%S)"
export FUXI_NOVA_BUILD_DIR="${FUXI_NOVA_BUILD_DIR:-build-stage5-block}"
export FUXI_NOVA_DUMP_ROOT="${FUXI_NOVA_DUMP_ROOT:-dump/stage7_a/py_ref/latest}"
export FUXI_NOVA_WEIGHT_ROOT="${FUXI_NOVA_WEIGHT_ROOT:-.}"
export FUXI_NOVA_REPRO_RUNS="${FUXI_NOVA_REPRO_RUNS:-3}"
export FUXI_NOVA_REPEAT="${FUXI_NOVA_REPEAT:-1}"
export FUXI_NOVA_WARMUP="${FUXI_NOVA_WARMUP:-0}"
export FUXI_NOVA_THREADS="${FUXI_NOVA_THREADS:-36}"
export FUXI_NOVA_M_BLOCK="${FUXI_NOVA_M_BLOCK:-64}"
export FUXI_NOVA_POST="${FUXI_NOVA_POST:-scalar}"
export FUXI_NOVA_CHECK="${FUXI_NOVA_CHECK:-perf}"
export FUXI_NOVA_CPU_BIND="${FUXI_NOVA_CPU_BIND:-0-35}"
export FUXI_NOVA_USE_NUMACTL="${FUXI_NOVA_USE_NUMACTL:-1}"
export FUXI_NOVA_LOG_DIR="${FUXI_NOVA_LOG_DIR:-${PROJECT_DIR}/../logs_nova/stage8-b/repro_${timestamp}}"

mkdir -p "${FUXI_NOVA_LOG_DIR}"

summary_path="${FUXI_NOVA_LOG_DIR}/summary.txt"

{
    echo "FuxiNova Stage8-B reproducibility A/B"
    echo "project_dir=${PROJECT_DIR}"
    echo "log_dir=${FUXI_NOVA_LOG_DIR}"
    echo "timestamp=${timestamp}"
    date
    echo
    echo "[git]"
    git -C "${PROJECT_DIR}" rev-parse --short HEAD 2>/dev/null || true
    git -C "${PROJECT_DIR}" status --short 2>/dev/null || true
    echo
    echo "[config]"
    echo "build_dir=${FUXI_NOVA_BUILD_DIR}"
    echo "dump_root=${FUXI_NOVA_DUMP_ROOT}"
    echo "weight_root=${FUXI_NOVA_WEIGHT_ROOT}"
    echo "runs=${FUXI_NOVA_REPRO_RUNS}"
    echo "repeat=${FUXI_NOVA_REPEAT}"
    echo "warmup=${FUXI_NOVA_WARMUP}"
    echo "threads=${FUXI_NOVA_THREADS}"
    echo "m_block=${FUXI_NOVA_M_BLOCK}"
    echo "post=${FUXI_NOVA_POST}"
    echo "check=${FUXI_NOVA_CHECK}"
    echo "cpu_bind=${FUXI_NOVA_CPU_BIND}"
    echo "use_numactl=${FUXI_NOVA_USE_NUMACTL}"
    echo
    echo "[system]"
    uname -a || true
    command -v numactl >/dev/null 2>&1 && numactl --show || true
    command -v lscpu >/dev/null 2>&1 && lscpu | sed -n '1,30p' || true
    echo
} | tee "${summary_path}"

cd "${PROJECT_DIR}"

if [[ "${FUXI_NOVA_SKIP_BUILD:-0}" != "1" ]]; then
    "${PROJECT_DIR}/scripts/compile.sh" block_dump_flow_bench 2>&1 | tee "${FUXI_NOVA_LOG_DIR}/build.log"
fi

for run_id in $(seq 1 "${FUXI_NOVA_REPRO_RUNS}"); do
    for modulation in nova py; do
        log_name="run${run_id}_${modulation}.log"
        echo "== run=${run_id} modulation=${modulation} log=${log_name} ==" | tee -a "${summary_path}"
        FUXI_NOVA_MODE=stage8b \
        FUXI_NOVA_MODULATION="${modulation}" \
        FUXI_NOVA_LOG_NAME="${log_name}" \
        FUXI_NOVA_SKIP_BUILD=1 \
        "${PROJECT_DIR}/scripts/run_stage7a.sh"
        {
            echo "summary run=${run_id} modulation=${modulation}"
            rg "stage7a_30block_chain_wall|stage7a_even_avg_wall|stage7a_odd_avg_wall|stage7a_even_avg_softmax|stage7a_odd_avg_softmax|stage7a_slowest_block|stage7a_fastest_block|checksum_stage7a_block29_output" \
                "${FUXI_NOVA_LOG_DIR}/${log_name}" || true
            echo
        } | tee -a "${summary_path}"
    done
done

echo "summary_path=${summary_path}"
