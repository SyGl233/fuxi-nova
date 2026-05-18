#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  tools/upload_stage10_b_assets.sh [remote] [remote_root]

Defaults:
  remote       = 920F
  remote_root  = ~/shy/fuxi_nova

Environment overrides:
  FUXI_NOVA_REMOTE              default: 920F
  FUXI_NOVA_REMOTE_ROOT         default: ~/shy/fuxi_nova
  FUXI_NOVA_FUXI_PY_DIR         default: ../fuxi_py
  FUXI_NOVA_DIDA_INPUT_SRC      default: <fuxi_py>/data/fp32_input.bin
  FUXI_NOVA_FORCING_SRC         default: <fuxi_py>/data/fp32_forcing.bin
  FUXI_NOVA_STAGE10B_DUMP_SRC   default: <repo>/dump/stage10_b/py_ref/latest
  FUXI_NOVA_EXPORT_BUFFERS=0    skip local model buffer export
  FUXI_NOVA_UPLOAD_STAGE9=1     also upload reused Stage9-A/Stage9-B assets
  FUXI_NOVA_FORCE_STATIC_UPLOAD=1 re-upload input/forcing/model_buffers even if present remotely
  FUXI_NOVA_FORCE_DUMP_UPLOAD=1 re-upload Stage10-B final dump even if present remotely

The Stage10-B final dump is large. By default static assets and the final dump
use rsync --ignore-existing to avoid repeated uploads. Set the FORCE variables
when checkpoint/input changed and the target copy must be refreshed.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NOVA_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_DIR="$(cd "${NOVA_ROOT}/.." && pwd)"

REMOTE="${1:-${FUXI_NOVA_REMOTE:-920F}}"
REMOTE_ROOT="${2:-${FUXI_NOVA_REMOTE_ROOT:-~/shy/fuxi_nova}}"
FUXI_PY_DIR="${FUXI_NOVA_FUXI_PY_DIR:-${WORKSPACE_DIR}/fuxi_py}"
DIDA_INPUT_SRC="${FUXI_NOVA_DIDA_INPUT_SRC:-${FUXI_PY_DIR}/data/fp32_input.bin}"
FORCING_SRC="${FUXI_NOVA_FORCING_SRC:-${FUXI_PY_DIR}/data/fp32_forcing.bin}"
STAGE10B_DUMP_SRC="${FUXI_NOVA_STAGE10B_DUMP_SRC:-${NOVA_ROOT}/dump/stage10_b/py_ref/latest}"
EXPORT_BUFFERS="${FUXI_NOVA_EXPORT_BUFFERS:-1}"
UPLOAD_STAGE9="${FUXI_NOVA_UPLOAD_STAGE9:-0}"
FORCE_STATIC_UPLOAD="${FUXI_NOVA_FORCE_STATIC_UPLOAD:-0}"
FORCE_DUMP_UPLOAD="${FUXI_NOVA_FORCE_DUMP_UPLOAD:-0}"

require_file() {
    local path="$1"
    if [[ ! -f "${path}" ]]; then
        echo "missing required file: ${path}" >&2
        exit 1
    fi
}

find_dump_rank_dir() {
    local root="$1"
    if [[ -f "${root}/manifest.json" ]]; then
        printf '%s\n' "${root}"
        return 0
    fi
    if [[ -f "${root}/rank000/manifest.json" ]]; then
        printf '%s\n' "${root}/rank000"
        return 0
    fi

    shopt -s nullglob
    local manifests=("${root}"/rank*/manifest.json)
    shopt -u nullglob
    if [[ "${#manifests[@]}" -eq 1 ]]; then
        dirname "${manifests[0]}"
        return 0
    fi

    echo "dump source must contain manifest.json or exactly one rank*/manifest.json: ${root}" >&2
    exit 1
}

if [[ "${EXPORT_BUFFERS}" != "0" ]]; then
    python3 "${NOVA_ROOT}/tools/export_model_buffers.py" \
        --model-dir "${FUXI_PY_DIR}/model" \
        --out-root "${NOVA_ROOT}"
fi

require_file "${DIDA_INPUT_SRC}"
require_file "${FORCING_SRC}"
require_file "${NOVA_ROOT}/model_buffers/mean_f32_85.bin"
require_file "${NOVA_ROOT}/model_buffers/std_f32_85.bin"
require_file "${NOVA_ROOT}/model_buffers/const_f32_6x1801x3600.bin"
require_file "${NOVA_ROOT}/model_buffers/channel_mask_u8_85x1801x3600.bin"
require_file "${NOVA_ROOT}/model_buffers/manifest.json"

LOCAL_RANK_SRC="$(find_dump_rank_dir "${STAGE10B_DUMP_SRC}")"
LOCAL_RANK_NAME="$(basename "${LOCAL_RANK_SRC}")"
if [[ "${LOCAL_RANK_NAME}" == "$(basename "${STAGE10B_DUMP_SRC}")" ]]; then
    REMOTE_RANK_DST="${REMOTE_ROOT}/dump/stage10_b/py_ref/latest"
else
    REMOTE_RANK_DST="${REMOTE_ROOT}/dump/stage10_b/py_ref/latest/${LOCAL_RANK_NAME}"
fi

echo "remote=${REMOTE}"
echo "remote_root=${REMOTE_ROOT}"
echo "fuxi_py_dir=${FUXI_PY_DIR}"
echo "dida_input_src=${DIDA_INPUT_SRC}"
echo "forcing_src=${FORCING_SRC}"
echo "stage10b_dump_src=${STAGE10B_DUMP_SRC}"
echo "local_rank_src=${LOCAL_RANK_SRC}"
echo "remote_rank_dst=${REMOTE_RANK_DST}"
echo "force_static_upload=${FORCE_STATIC_UPLOAD}"
echo "force_dump_upload=${FORCE_DUMP_UPLOAD}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fuxi_nova_stage10b_upload.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

ssh "${REMOTE}" "mkdir -p ${REMOTE_ROOT}/data ${REMOTE_ROOT}/model_buffers ${REMOTE_RANK_DST}"

STATIC_LIST="${TMP_DIR}/static_files.txt"
: > "${STATIC_LIST}"
printf '%s\n' "model_buffers/mean_f32_85.bin" >> "${STATIC_LIST}"
printf '%s\n' "model_buffers/std_f32_85.bin" >> "${STATIC_LIST}"
printf '%s\n' "model_buffers/const_f32_6x1801x3600.bin" >> "${STATIC_LIST}"
printf '%s\n' "model_buffers/channel_mask_u8_85x1801x3600.bin" >> "${STATIC_LIST}"
printf '%s\n' "model_buffers/manifest.json" >> "${STATIC_LIST}"

static_rsync_args=(-avh --progress)
if [[ "${FORCE_STATIC_UPLOAD}" != "1" ]]; then
    static_rsync_args+=(--ignore-existing)
    echo "upload Stage10-B model_buffers with --ignore-existing"
else
    echo "upload Stage10-B model_buffers with force-refresh"
fi
rsync "${static_rsync_args[@]}" --files-from="${STATIC_LIST}" "${NOVA_ROOT}/" "${REMOTE}:${REMOTE_ROOT}/"

data_rsync_args=(-avh --progress)
if [[ "${FORCE_STATIC_UPLOAD}" != "1" ]]; then
    data_rsync_args+=(--ignore-existing)
fi
rsync "${data_rsync_args[@]}" "${DIDA_INPUT_SRC}" "${REMOTE}:${REMOTE_ROOT}/data/fp32_input.bin"
rsync "${data_rsync_args[@]}" "${FORCING_SRC}" "${REMOTE}:${REMOTE_ROOT}/data/fp32_forcing.bin"

DUMP_LIST="${TMP_DIR}/dump_files.txt"
: > "${DUMP_LIST}"
dump_files=(
    "manifest.json"
    "700_dida_output_f32_DidaNCHW_1x70x1801x3600.bin"
    "700_dida_output_f32_DidaNCHW_1x70x1801x3600.meta.json"
)
for filename in "${dump_files[@]}"; do
    require_file "${LOCAL_RANK_SRC}/${filename}"
    printf '%s\n' "${filename}" >> "${DUMP_LIST}"
done

dump_rsync_args=(-avh --progress)
if [[ "${FORCE_DUMP_UPLOAD}" != "1" ]]; then
    dump_rsync_args+=(--ignore-existing)
    echo "upload Stage10-B final dump with --ignore-existing"
else
    echo "upload Stage10-B final dump with force-refresh"
fi
rsync "${dump_rsync_args[@]}" --files-from="${DUMP_LIST}" "${LOCAL_RANK_SRC}/" "${REMOTE}:${REMOTE_RANK_DST}/"

if [[ "${UPLOAD_STAGE9}" == "1" ]]; then
    echo "uploading reused Stage9-A and Stage9-B assets"
    "${SCRIPT_DIR}/upload_stage9_a_assets.sh" "${REMOTE}" "${REMOTE_ROOT}"
    "${SCRIPT_DIR}/upload_stage9_b_assets.sh" "${REMOTE}" "${REMOTE_ROOT}"
else
    echo "skip Stage9 asset upload by default; set FUXI_NOVA_UPLOAD_STAGE9=1 if target is missing them"
fi

echo "Stage10-B minimal upload complete"
