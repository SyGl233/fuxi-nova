#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export FUXI_NOVA_MODE="${FUXI_NOVA_MODE:-stage8d}"
export FUXI_NOVA_MODULATION="${FUXI_NOVA_MODULATION:-nova}"
export FUXI_NOVA_DUMP_ROOT="${FUXI_NOVA_DUMP_ROOT:-dump/stage8_d/py_ref/latest}"
export FUXI_NOVA_LOG_DIR="${FUXI_NOVA_LOG_DIR:-${PROJECT_DIR}/../logs_nova/stage8-d}"
export FUXI_NOVA_LOG_NAME="${FUXI_NOVA_LOG_NAME:-v1.log}"
export FUXI_NOVA_CHECK="${FUXI_NOVA_CHECK:-check}"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_stage8d.sh

Environment overrides:
  FUXI_NOVA_BUILD_DIR       default inherited from run_stage7a.sh: build-stage5-block
  FUXI_NOVA_SKIP_BUILD=1    skip scripts/compile.sh
  FUXI_NOVA_DUMP_ROOT       default: dump/stage8_d/py_ref/latest
  FUXI_NOVA_WEIGHT_ROOT     default: .
  FUXI_NOVA_REPEAT          default: 1
  FUXI_NOVA_WARMUP          default: 0
  FUXI_NOVA_THREADS         default: 36
  FUXI_NOVA_M_BLOCK         default: 64
  FUXI_NOVA_POST            default: scalar
  FUXI_NOVA_CHECK           default: check; use perf for no final_h reference I/O
  FUXI_NOVA_CPU_BIND        default: 0-35
  FUXI_NOVA_USE_NUMACTL=0   run without numactl binding
  FUXI_NOVA_LOG_DIR         default: <repo>/../logs_nova/stage8-d
  FUXI_NOVA_LOG_NAME        default: v1.log

Stage8-D runs:
  block0 TokenMajor dump -> WindowMajor 30-block chain with Nova AdaLN
  -> WindowMajor-to-TokenMajor -> final AdaLN + h0 residual
  -> compare final_h if FUXI_NOVA_CHECK=check
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

"${PROJECT_DIR}/scripts/run_stage7a.sh" "$@"
