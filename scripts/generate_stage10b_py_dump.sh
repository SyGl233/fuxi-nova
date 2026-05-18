#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"
FUXI_PY_DIR="${FUXI_NOVA_FUXI_PY_DIR:-${WORKSPACE_DIR}/fuxi_py}"

usage() {
    cat <<'EOF'
Usage:
  scripts/generate_stage10b_py_dump.sh

Environment overrides:
  FUXI_NOVA_FUXI_PY_DIR     default: ../fuxi_py
  FUXI_NOVA_DUMP_ROOT       default: <repo>/dump/stage10_b/py_ref/latest
  FUXI_INPUT_BIN            default: <fuxi_py>/data/fp32_input.bin
  FUXI_FORCING_DIR          default: <fuxi_py>/data
  FUXI_FORCING_TIME         default: fp32_forcing
  FUXI_CKPT_PATH            default: <fuxi_py>/model/fuxi.pt

This runs fuxi_py/main.py with FUXI_NOVA_DUMP=stage10b and writes only the
final DIDA70 output dump needed by Stage10-B. It does not dump per-block assets.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

DUMP_ROOT="${FUXI_NOVA_DUMP_ROOT:-${PROJECT_DIR}/dump/stage10_b/py_ref/latest}"
INPUT_BIN="${FUXI_INPUT_BIN:-${FUXI_PY_DIR}/data/fp32_input.bin}"
FORCING_DIR="${FUXI_FORCING_DIR:-${FUXI_PY_DIR}/data}"
FORCING_TIME="${FUXI_FORCING_TIME:-fp32_forcing}"
CKPT_PATH="${FUXI_CKPT_PATH:-${FUXI_PY_DIR}/model/fuxi.pt}"

mkdir -p "${DUMP_ROOT}"

echo "FuxiNova Stage10-B PyTorch dump generation"
echo "fuxi_py_dir=${FUXI_PY_DIR}"
echo "dump_root=${DUMP_ROOT}"
echo "input_bin=${INPUT_BIN}"
echo "forcing_dir=${FORCING_DIR}"
echo "forcing_time=${FORCING_TIME}"
echo "ckpt_path=${CKPT_PATH}"
date

cd "${FUXI_PY_DIR}"
FUXI_NOVA_DUMP_ROOT="${DUMP_ROOT}" \
FUXI_NOVA_DUMP="stage10b" \
FUXI_INPUT_BIN="${INPUT_BIN}" \
FUXI_FORCING_DIR="${FORCING_DIR}" \
FUXI_FORCING_TIME="${FORCING_TIME}" \
FUXI_CKPT_PATH="${CKPT_PATH}" \
python3 main.py

echo "Stage10-B PyTorch dump generation complete"
date
