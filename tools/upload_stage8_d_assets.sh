#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  tools/upload_stage8_d_assets.sh [remote] [remote_root]

Defaults:
  remote       = 920F
  remote_root  = ~/shy/fuxi_nova

Environment overrides:
  FUXI_NOVA_DUMP_SRC       local dump dir, default: <repo>/dump/stage8_d/py_ref/latest
  FUXI_NOVA_DUMP_DST       remote dump dir, default: <remote_root>/dump/stage8_d/py_ref/latest
  FUXI_NOVA_REMOTE         remote host alias, default: 920F
  FUXI_NOVA_REMOTE_ROOT    remote nova root, default: ~/shy/fuxi_nova
  FUXI_NOVA_UPLOAD_WEIGHTS=0 skips all weight upload
  FUXI_NOVA_UPLOAD_F32_WEIGHTS=1 also uploads matching weights_f32/ files when present
  FUXI_NOVA_UPLOAD_WEIGHT_MANIFEST=0 skips weights_export_manifest.json
  FUXI_NOVA_FORCE_WEIGHT_UPLOAD=1 re-uploads weights even if they already exist remotely

This script uploads the minimal Stage 8-D assets only:
  dump/stage8_d/py_ref/latest[/rank000]/manifest.json
  020_embed_f32_Embed_1x1536.bin
  030_h0_f32_HiddenTokenMajor_80000x1536.bin
  200_block00_block_input_f32_BlockTokenMajor_80000x1536.bin
  500_final_h_f32_HiddenTokenMajor_80000x1536.bin
  matching *.meta.json files if present
  bf16 weights needed by 30-block Attention+FFN+AdaLN and final AdaLN

It intentionally does not upload per-block output references.
Use the full Stage7/Stage8B upload scripts only for per-block correctness curves.

Upload policy:
  dump files are refreshed on every run
  weight files use rsync --ignore-existing by default to avoid repeated large uploads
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
DUMP_SRC="${FUXI_NOVA_DUMP_SRC:-${NOVA_ROOT}/dump/stage8_d/py_ref/latest}"
DUMP_DST="${FUXI_NOVA_DUMP_DST:-${REMOTE_ROOT}/dump/stage8_d/py_ref/latest}"
UPLOAD_WEIGHTS="${FUXI_NOVA_UPLOAD_WEIGHTS:-1}"
UPLOAD_F32_WEIGHTS="${FUXI_NOVA_UPLOAD_F32_WEIGHTS:-0}"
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

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fuxi_nova_stage8d_upload.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

mkdir_cmd="mkdir -p ${REMOTE_RANK_DST}"
if [[ "${UPLOAD_WEIGHTS}" != "0" ]]; then
    mkdir_cmd+=" ${REMOTE_ROOT}/weights"
    if [[ "${UPLOAD_F32_WEIGHTS}" != "0" ]]; then
        mkdir_cmd+=" ${REMOTE_ROOT}/weights_f32"
    fi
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
    "020_embed_f32_Embed_1x1536.bin"
    "030_h0_f32_HiddenTokenMajor_80000x1536.bin"
    "200_block00_block_input_f32_BlockTokenMajor_80000x1536.bin"
    "500_final_h_f32_HiddenTokenMajor_80000x1536.bin"
)

for filename in "${dump_files[@]}"; do
    add_dump_file "${filename}"
    meta="${filename%.bin}.meta.json"
    add_optional_dump_file "${meta}"
done

echo "upload dump files in one rsync session"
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
        "decoder_norm_layer_scale_shift_1_weight.bin"
        "decoder_norm_layer_scale_shift_1_bias.bin"
    )
    for block in $(seq 0 29); do
        weight_files+=(
            "decoder_layers_${block}_attn_wq_weight.bin.transposed"
            "decoder_layers_${block}_attn_wk_weight.bin.transposed"
            "decoder_layers_${block}_attn_wv_weight.bin.transposed"
            "decoder_layers_${block}_attn_wo_weight.bin.transposed"
            "decoder_layers_${block}_mlp_w1_weight.bin.transposed"
            "decoder_layers_${block}_mlp_w2_weight.bin.transposed"
            "decoder_layers_${block}_mlp_w3_weight.bin.transposed"
            "decoder_layers_${block}_norm1_weight.bin"
            "decoder_layers_${block}_norm2_weight.bin"
            "decoder_layers_${block}_adaln_1_weight.bin"
            "decoder_layers_${block}_adaln_1_bias.bin"
        )
    done

    for filename in "${weight_files[@]}"; do
        add_weight_file "weights/${filename}"
        if [[ "${UPLOAD_F32_WEIGHTS}" != "0" ]]; then
            add_optional_weight_file "weights_f32/${filename}"
        fi
    done

    if [[ "${UPLOAD_WEIGHT_MANIFEST}" != "0" ]]; then
        add_optional_weight_file "weights_export_manifest.json"
    fi

    weight_rsync_args=(-avh --progress)
    if [[ "${FORCE_WEIGHT_UPLOAD}" != "1" ]]; then
        weight_rsync_args+=(--ignore-existing)
        echo "upload weights in one rsync session, skipping remote existing files"
    else
        echo "upload weights in one rsync session, force-refresh enabled"
    fi
    rsync "${weight_rsync_args[@]}" --files-from="${WEIGHT_LIST}" "${NOVA_ROOT}/" "${REMOTE}:${REMOTE_ROOT}/"
fi

echo "Stage 8-D minimal upload complete"
