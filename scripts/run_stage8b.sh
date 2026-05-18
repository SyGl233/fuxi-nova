#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export FUXI_NOVA_MODE="${FUXI_NOVA_MODE:-stage8b}"
export FUXI_NOVA_MODULATION="${FUXI_NOVA_MODULATION:-nova}"
export FUXI_NOVA_DUMP_ROOT="${FUXI_NOVA_DUMP_ROOT:-dump/stage8_a/py_ref/latest}"
export FUXI_NOVA_LOG_DIR="${FUXI_NOVA_LOG_DIR:-${PROJECT_DIR}/../logs_nova/stage8-b}"
export FUXI_NOVA_LOG_NAME="${FUXI_NOVA_LOG_NAME:-v1.log}"

"${PROJECT_DIR}/scripts/run_stage7a.sh" "$@"
