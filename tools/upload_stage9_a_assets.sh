#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  tools/upload_stage9_a_assets.sh [remote] [remote_root]

Defaults:
  remote       = 920F
  remote_root  = ~/shy/fuxi_nova

Environment overrides:
  FUXI_NOVA_DUMP_SRC       local dump dir, default: <repo>/dump/stage9_a/py_ref/latest
  FUXI_NOVA_DUMP_DST       remote dump dir, default: <remote_root>/dump/stage9_a/py_ref/latest
  FUXI_NOVA_REMOTE         remote host alias, default: 920F
  FUXI_NOVA_REMOTE_ROOT    remote nova root, default: ~/shy/fuxi_nova
  FUXI_NOVA_UPLOAD_WEIGHTS=0 skips all weight upload
  FUXI_NOVA_UPLOAD_WEIGHT_MANIFEST=0 skips weights_export_manifest.json
  FUXI_NOVA_FORCE_WEIGHT_UPLOAD=1 re-uploads weights even if they already exist remotely

This script uploads the minimal Stage 9-A assets only:
  decoder reset input, const, h0 reference, h_start reference
  bf16 patch/const conv weights and bias
  f32 patch/const LayerNorm weights

Dump files are refreshed on every run. Weight files use rsync --ignore-existing
by default to avoid repeated large uploads.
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
DUMP_SRC="${FUXI_NOVA_DUMP_SRC:-${NOVA_ROOT}/dump/stage9_a/py_ref/latest}"
DUMP_DST="${FUXI_NOVA_DUMP_DST:-${REMOTE_ROOT}/dump/stage9_a/py_ref/latest}"
UPLOAD_WEIGHTS="${FUXI_NOVA_UPLOAD_WEIGHTS:-1}"
UPLOAD_WEIGHT_MANIFEST="${FUXI_NOVA_UPLOAD_WEIGHT_MANIFEST:-1}"
FORCE_WEIGHT_UPLOAD="${FUXI_NOVA_FORCE_WEIGHT_UPLOAD:-0}"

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

if [[ ! -d "${DUMP_SRC}" ]]; then
    echo "missing dump source: ${DUMP_SRC}" >&2
    exit 1
fi

LOCAL_RANK_SRC="$(find_dump_rank_dir "${DUMP_SRC}")"
LOCAL_RANK_NAME="$(basename "${LOCAL_RANK_SRC}")"
if [[ "${LOCAL_RANK_NAME}" == "$(basename "${DUMP_SRC}")" ]]; then
    REMOTE_RANK_DST="${DUMP_DST}"
else
    REMOTE_RANK_DST="${DUMP_DST}/${LOCAL_RANK_NAME}"
fi

echo "remote=${REMOTE}"
echo "remote_root=${REMOTE_ROOT}"
echo "dump_src=${DUMP_SRC}"
echo "local_rank_src=${LOCAL_RANK_SRC}"
echo "remote_rank_dst=${REMOTE_RANK_DST}"
echo "force_weight_upload=${FORCE_WEIGHT_UPLOAD}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fuxi_nova_stage9a_upload.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

mkdir_cmd="mkdir -p ${REMOTE_RANK_DST}"
if [[ "${UPLOAD_WEIGHTS}" != "0" ]]; then
    mkdir_cmd+=" ${REMOTE_ROOT}/weights ${REMOTE_ROOT}/weights_f32"
fi
ssh "${REMOTE}" "${mkdir_cmd}"

DUMP_LIST="${TMP_DIR}/dump_files.txt"
: > "${DUMP_LIST}"

add_dump_file() {
    local rel="$1"
    require_file "${LOCAL_RANK_SRC}/${rel}"
    printf '%s\n' "${rel}" >> "${DUMP_LIST}"
}

add_optional_dump_file() {
    local rel="$1"
    if [[ -f "${LOCAL_RANK_SRC}/${rel}" ]]; then
        printf '%s\n' "${rel}" >> "${DUMP_LIST}"
    else
        echo "skip optional file: ${LOCAL_RANK_SRC}/${rel}"
    fi
}

add_dump_file "manifest.json"
dump_files=(
    "001_decoder_input_reset_f32_InputNTCHW_1x1x85x1801x3600.bin"
    "002_const_f32_ConstNCHW_1x6x1801x3600.bin"
    "030_h0_f32_HiddenTokenMajor_80000x1536.bin"
    "040_h_start_f32_HiddenTokenMajor_80000x1536.bin"
)
for filename in "${dump_files[@]}"; do
    add_dump_file "${filename}"
    add_optional_dump_file "${filename%.bin}.meta.json"
done

echo "upload Stage9-A dump files in one rsync session"
rsync -avh --progress --files-from="${DUMP_LIST}" "${LOCAL_RANK_SRC}/" "${REMOTE}:${REMOTE_RANK_DST}/"

if [[ "${UPLOAD_WEIGHTS}" != "0" ]]; then
    WEIGHT_LIST="${TMP_DIR}/weight_files.txt"
    : > "${WEIGHT_LIST}"

    add_weight_file() {
        local rel="$1"
        require_file "${NOVA_ROOT}/${rel}"
        printf '%s\n' "${rel}" >> "${WEIGHT_LIST}"
    }

    add_optional_weight_file() {
        local rel="$1"
        if [[ -f "${NOVA_ROOT}/${rel}" ]]; then
            printf '%s\n' "${rel}" >> "${WEIGHT_LIST}"
        else
            echo "skip optional file: ${NOVA_ROOT}/${rel}"
        fi
    }

    weight_files=(
        "weights/decoder_patch_embed_input_proj_weight.bin"
        "weights/decoder_patch_embed_input_proj_bias.bin"
        "weights/decoder_const_embed_proj_weight.bin"
        "weights/decoder_const_embed_proj_bias.bin"
        "weights_f32/decoder_patch_embed_norm_weight.bin"
        "weights_f32/decoder_const_embed_norm_weight.bin"
    )
    for filename in "${weight_files[@]}"; do
        add_weight_file "${filename}"
    done
    if [[ "${UPLOAD_WEIGHT_MANIFEST}" != "0" ]]; then
        add_optional_weight_file "weights_export_manifest.json"
    fi

    weight_rsync_args=(-avh --progress)
    if [[ "${FORCE_WEIGHT_UPLOAD}" != "1" ]]; then
        weight_rsync_args+=(--ignore-existing)
        echo "upload Stage9-A weights in one rsync session, skipping remote existing files"
    else
        echo "upload Stage9-A weights in one rsync session, force-refresh enabled"
    fi
    rsync "${weight_rsync_args[@]}" --files-from="${WEIGHT_LIST}" "${NOVA_ROOT}/" "${REMOTE}:${REMOTE_ROOT}/"
fi

echo "Stage 9-A minimal upload complete"
