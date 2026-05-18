#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  tools/upload_stage10_c_assets.sh [remote] [remote_root]

Defaults:
  remote       = 920F
  remote_root  = ~/shy/fuxi_nova

Stage10-C reuses Stage10-A and Stage10-B assets:
  data/fp32_input.bin
  data/fp32_forcing.bin
  model_buffers/{mean,std,const,channel_mask}
  dump/stage9_a/py_ref/latest
  dump/stage9_b/py_ref/latest
  dump/stage10_b/py_ref/latest
  dump/stage8_d/py_ref/latest
  weights/ and weights_f32/

Environment overrides:
  FUXI_NOVA_REMOTE                  default: 920F
  FUXI_NOVA_REMOTE_ROOT             default: ~/shy/fuxi_nova
  FUXI_NOVA_UPLOAD_REUSED_ASSETS=1  upload reused Stage10-B assets and timestep weights
  FUXI_NOVA_UPLOAD_STAGE9=1         when uploading Stage10-B assets, also upload Stage9-A/B
  FUXI_NOVA_UPLOAD_EMBED_DUMP=1     upload Stage8-D embed dump through Stage10-A assets
  FUXI_NOVA_UPLOAD_TIMESTEP_WEIGHTS default: follows FUXI_NOVA_UPLOAD_REUSED_ASSETS
  FUXI_NOVA_FORCE_STATIC_UPLOAD=1   forward to Stage10-B upload script
  FUXI_NOVA_FORCE_DUMP_UPLOAD=1     forward to Stage10-B upload script

By default this script only prints the required remote paths, because Stage10-C
normally runs after Stage10-A/B and should not re-upload large dumps.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE="${1:-${FUXI_NOVA_REMOTE:-920F}}"
REMOTE_ROOT="${2:-${FUXI_NOVA_REMOTE_ROOT:-~/shy/fuxi_nova}}"
UPLOAD_REUSED="${FUXI_NOVA_UPLOAD_REUSED_ASSETS:-0}"
UPLOAD_TIMESTEP="${FUXI_NOVA_UPLOAD_TIMESTEP_WEIGHTS:-${UPLOAD_REUSED}}"
UPLOAD_EMBED_DUMP="${FUXI_NOVA_UPLOAD_EMBED_DUMP:-0}"

echo "Stage10-C reuses existing assets on ${REMOTE}:${REMOTE_ROOT}"
echo "required remote paths:"
echo "  ${REMOTE_ROOT}/data/fp32_input.bin"
echo "  ${REMOTE_ROOT}/data/fp32_forcing.bin"
echo "  ${REMOTE_ROOT}/model_buffers"
echo "  ${REMOTE_ROOT}/dump/stage9_a/py_ref/latest"
echo "  ${REMOTE_ROOT}/dump/stage9_b/py_ref/latest"
echo "  ${REMOTE_ROOT}/dump/stage10_b/py_ref/latest"
echo "  ${REMOTE_ROOT}/dump/stage8_d/py_ref/latest"
echo "  ${REMOTE_ROOT}/weights"
echo "  ${REMOTE_ROOT}/weights_f32"

if [[ "${UPLOAD_REUSED}" != "1" && "${UPLOAD_TIMESTEP}" != "1" && "${UPLOAD_EMBED_DUMP}" != "1" ]]; then
    echo "skip upload by default; set FUXI_NOVA_UPLOAD_REUSED_ASSETS=1 if target is missing Stage10-C assets"
    exit 0
fi

if [[ "${UPLOAD_REUSED}" == "1" ]]; then
    echo "uploading Stage10-B reusable assets"
    "${SCRIPT_DIR}/upload_stage10_b_assets.sh" "${REMOTE}" "${REMOTE_ROOT}"
fi

if [[ "${UPLOAD_TIMESTEP}" == "1" || "${UPLOAD_EMBED_DUMP}" == "1" ]]; then
    echo "uploading Stage10-A reused assets requested by Stage10-C"
    if [[ "${UPLOAD_EMBED_DUMP}" == "1" ]]; then
        FUXI_NOVA_UPLOAD_REUSED_ASSETS=1 \
        FUXI_NOVA_UPLOAD_TIMESTEP_WEIGHTS="${UPLOAD_TIMESTEP}" \
            "${SCRIPT_DIR}/upload_stage10_a_assets.sh" "${REMOTE}" "${REMOTE_ROOT}"
    else
        FUXI_NOVA_UPLOAD_REUSED_ASSETS=0 \
        FUXI_NOVA_UPLOAD_TIMESTEP_WEIGHTS=1 \
            "${SCRIPT_DIR}/upload_stage10_a_assets.sh" "${REMOTE}" "${REMOTE_ROOT}"
    fi
fi

echo "Stage10-C asset check/upload complete"
