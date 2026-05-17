#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  tools/upload_stage5_block_assets.sh [remote] [remote_root]

Defaults:
  remote       = 920F
  remote_root  = ~/shy/fuxi_nova

Environment overrides:
  FUXI_NOVA_DUMP_SRC      local dump dir, default: <repo>/dump/stage5_block/py_ref/latest
  FUXI_NOVA_REMOTE        remote host alias, default: 920F
  FUXI_NOVA_REMOTE_ROOT   remote nova root, default: ~/shy/fuxi_nova
  FUXI_NOVA_UPLOAD_WEIGHTS=0 disables weights/ and weights_f32/ upload

The script uploads:
  dump/stage5_block/py_ref/latest/
  weights/       if it exists and is non-empty
  weights_f32/   if it exists and is non-empty
  weights_export_manifest.json if it exists
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NOVA_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

REMOTE="${1:-${FUXI_NOVA_REMOTE:-920F}}"
REMOTE_ROOT="${2:-${FUXI_NOVA_REMOTE_ROOT:-~/shy/fuxi_nova}}"
DUMP_SRC="${FUXI_NOVA_DUMP_SRC:-${NOVA_ROOT}/dump/stage5_block/py_ref/latest}"
UPLOAD_WEIGHTS="${FUXI_NOVA_UPLOAD_WEIGHTS:-1}"

if [[ ! -d "${DUMP_SRC}" ]]; then
    echo "missing dump source: ${DUMP_SRC}" >&2
    exit 1
fi

echo "remote=${REMOTE}"
echo "remote_root=${REMOTE_ROOT}"
echo "dump_src=${DUMP_SRC}"

ssh "${REMOTE}" "mkdir -p ${REMOTE_ROOT}/dump/stage5_block/py_ref/latest"
rsync -avh --progress "${DUMP_SRC}/" "${REMOTE}:${REMOTE_ROOT}/dump/stage5_block/py_ref/latest/"

if [[ "${UPLOAD_WEIGHTS}" != "0" ]]; then
    for dirname in weights weights_f32; do
        src="${NOVA_ROOT}/${dirname}"
        if [[ -d "${src}" ]] && find "${src}" -type f -print -quit | grep -q .; then
            echo "uploading ${dirname}/"
            ssh "${REMOTE}" "mkdir -p ${REMOTE_ROOT}/${dirname}"
            rsync -avh --progress "${src}/" "${REMOTE}:${REMOTE_ROOT}/${dirname}/"
        else
            echo "skip ${dirname}/: not present or empty"
        fi
    done
    if [[ -f "${NOVA_ROOT}/weights_export_manifest.json" ]]; then
        rsync -avh --progress "${NOVA_ROOT}/weights_export_manifest.json" "${REMOTE}:${REMOTE_ROOT}/weights_export_manifest.json"
    fi
fi

echo "upload complete"
