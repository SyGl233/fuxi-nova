#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export FUXI_NOVA_MODE="${FUXI_NOVA_MODE:-stage6b}"
export FUXI_NOVA_LOG_DIR="${FUXI_NOVA_LOG_DIR:-${PROJECT_DIR}/../logs_nova/stage6-b}"
export FUXI_NOVA_LOG_NAME="${FUXI_NOVA_LOG_NAME:-v1.log}"
export FUXI_NOVA_RUN_LABEL="${FUXI_NOVA_RUN_LABEL:-FuxiNova Stage6-B run}"

"${SCRIPT_DIR}/run_stage6a.sh" "$@"
