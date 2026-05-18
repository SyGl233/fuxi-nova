#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  tools/upload_stage10_a_assets.sh [remote] [remote_root]

Stage10-A is designed to reuse existing target-machine assets:
  dump/stage9_a/py_ref/latest      input_reset, const, h0, h_start
  dump/stage9_b/py_ref/latest      final_h, pred_output
  dump/stage8_d/py_ref/latest      embed
  weights/ and weights_f32/

By default this script does not upload anything; it prints the required
remote paths so an existing target asset set can be reused.

Environment overrides:
  FUXI_NOVA_UPLOAD_REUSED_ASSETS=1  call Stage9-A, Stage9-B and Stage8-D upload scripts
  FUXI_NOVA_UPLOAD_TIMESTEP_WEIGHTS=1 upload only dynamic TimestepEmbed weights
  FUXI_NOVA_REMOTE                  default: 920F
  FUXI_NOVA_REMOTE_ROOT             default: ~/shy/fuxi_nova

Use FUXI_NOVA_UPLOAD_REUSED_ASSETS=1 only when the target machine is missing
one of the reused asset sets.

Stage10-A now generates timestep embed dynamically by default. If local
weights_f32/ lacks decoder_{step,hour,doy}_embed_* files, run:
  python3 tools/export_attn_weights.py --ckpt ../fuxi_py/model/fuxi.pt \
    --out-root . --blocks $(seq 0 29) --dtype both --include embed
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REMOTE="${1:-${FUXI_NOVA_REMOTE:-920F}}"
REMOTE_ROOT="${2:-${FUXI_NOVA_REMOTE_ROOT:-~/shy/fuxi_nova}}"
NOVA_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "Stage10-A reuses existing assets on ${REMOTE}:${REMOTE_ROOT}"
echo "required remote paths:"
echo "  ${REMOTE_ROOT}/dump/stage9_a/py_ref/latest"
echo "  ${REMOTE_ROOT}/dump/stage9_b/py_ref/latest"
echo "  ${REMOTE_ROOT}/dump/stage8_d/py_ref/latest"
echo "  ${REMOTE_ROOT}/weights"
echo "  ${REMOTE_ROOT}/weights_f32"
echo "  ${REMOTE_ROOT}/weights_f32/decoder_{step,hour,doy}_embed_mlp_{0,2}_{weight,bias}.bin"

UPLOAD_REUSED="${FUXI_NOVA_UPLOAD_REUSED_ASSETS:-0}"
UPLOAD_TIMESTEP="${FUXI_NOVA_UPLOAD_TIMESTEP_WEIGHTS:-${UPLOAD_REUSED}}"

if [[ "${UPLOAD_REUSED}" != "1" && "${UPLOAD_TIMESTEP}" != "1" ]]; then
    echo "skip upload by default; set FUXI_NOVA_UPLOAD_REUSED_ASSETS=1 or FUXI_NOVA_UPLOAD_TIMESTEP_WEIGHTS=1"
    exit 0
fi

if [[ "${UPLOAD_REUSED}" == "1" ]]; then
    echo "uploading reused Stage10-A assets via existing stage upload scripts"
    "${SCRIPT_DIR}/upload_stage9_a_assets.sh" "${REMOTE}" "${REMOTE_ROOT}"
    "${SCRIPT_DIR}/upload_stage9_b_assets.sh" "${REMOTE}" "${REMOTE_ROOT}"
    "${SCRIPT_DIR}/upload_stage8_d_assets.sh" "${REMOTE}" "${REMOTE_ROOT}"
fi

if [[ "${UPLOAD_TIMESTEP}" == "1" ]]; then
    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fuxi_nova_stage10a_timestep.XXXXXX")"
    trap 'rm -rf "${TMP_DIR}"' EXIT
    WEIGHT_LIST="${TMP_DIR}/timestep_weights.txt"
    : > "${WEIGHT_LIST}"

    require_file() {
        local path="$1"
        if [[ ! -f "${path}" ]]; then
            echo "missing required file: ${path}" >&2
            exit 1
        fi
    }

    for name in step hour doy; do
        for layer in 0 2; do
            for kind in weight bias; do
                rel="weights_f32/decoder_${name}_embed_mlp_${layer}_${kind}.bin"
                require_file "${NOVA_ROOT}/${rel}"
                printf '%s\n' "${rel}" >> "${WEIGHT_LIST}"
            done
        done
    done

    echo "upload Stage10-A dynamic timestep weights in one rsync session, skipping remote existing files"
    rsync -avh --progress --ignore-existing --files-from="${WEIGHT_LIST}" "${NOVA_ROOT}/" "${REMOTE}:${REMOTE_ROOT}/"
fi
