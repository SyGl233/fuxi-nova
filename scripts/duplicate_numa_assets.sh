#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  scripts/duplicate_numa_assets.sh

Environment overrides:
  FUXI_NOVA_NUMA_ASSET_ROOT    default: build-one-step-mpi/numa_assets
  FUXI_NOVA_TOTAL_NUMA         default: 16
  FUXI_NOVA_DUP_MODE           default: copy; one of copy, hardlink, symlink
  FUXI_NOVA_ASSET_DIRS         default: data weights weights_f32 model_buffers
  FUXI_NOVA_DUP_INCLUDE_DUMP=1 additionally duplicate dump/stage10_c
  FUXI_NOVA_DUP_STRICT=1       fail when an asset directory is missing
  FUXI_NOVA_DUP_DELETE=1       when using rsync copy mode, delete stale files

Target-machine recommendation:
  FUXI_NOVA_DUP_MODE=copy scripts/duplicate_numa_assets.sh

copy mode creates real per-NUMA file copies. hardlink/symlink are faster diagnostics
but do not isolate page cache in the same way.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ASSET_ROOT="${FUXI_NOVA_NUMA_ASSET_ROOT:-${PROJECT_DIR}/build-one-step-mpi/numa_assets}"
TOTAL_NUMA="${FUXI_NOVA_TOTAL_NUMA:-16}"
DUP_MODE="${FUXI_NOVA_DUP_MODE:-copy}"
DUP_STRICT="${FUXI_NOVA_DUP_STRICT:-0}"
DUP_DELETE="${FUXI_NOVA_DUP_DELETE:-0}"

ASSET_DIRS_STRING="${FUXI_NOVA_ASSET_DIRS:-data weights weights_f32 model_buffers}"
if [[ "${FUXI_NOVA_DUP_INCLUDE_DUMP:-0}" == "1" ]]; then
    ASSET_DIRS_STRING="${ASSET_DIRS_STRING} dump/stage10_c"
fi
read -r -a ASSET_DIRS <<< "${ASSET_DIRS_STRING}"

copy_tree() {
    local src="$1"
    local dst="$2"
    mkdir -p "$(dirname "${dst}")"
    case "${DUP_MODE}" in
        copy)
            mkdir -p "${dst}"
            if command -v rsync >/dev/null 2>&1; then
                local -a rsync_args=(-a)
                if [[ "${DUP_DELETE}" == "1" ]]; then
                    rsync_args+=(--delete)
                fi
                rsync "${rsync_args[@]}" "${src}/" "${dst}/"
            else
                cp -a "${src}/." "${dst}/"
            fi
            ;;
        hardlink)
            if [[ -e "${dst}" ]]; then
                echo "hardlink target already exists, leaving unchanged: ${dst}"
            else
                cp -al "${src}" "${dst}"
            fi
            ;;
        symlink)
            ln -sfn "${src}" "${dst}"
            ;;
        *)
            echo "invalid FUXI_NOVA_DUP_MODE=${DUP_MODE}; expected copy, hardlink, or symlink" >&2
            exit 1
            ;;
    esac
}

echo "FuxiNova NUMA asset duplication"
echo "project_dir=${PROJECT_DIR}"
echo "asset_root=${ASSET_ROOT}"
echo "total_numa=${TOTAL_NUMA} mode=${DUP_MODE} dirs=${ASSET_DIRS[*]}"

for i in $(seq 0 $((TOTAL_NUMA - 1))); do
    dst_numa="${ASSET_ROOT}/numa_${i}"
    mkdir -p "${dst_numa}"
    for rel in "${ASSET_DIRS[@]}"; do
        src="${PROJECT_DIR}/${rel}"
        dst="${dst_numa}/${rel}"
        if [[ ! -e "${src}" ]]; then
            msg="missing asset path: ${src}"
            if [[ "${DUP_STRICT}" == "1" ]]; then
                echo "${msg}" >&2
                exit 1
            fi
            echo "warn: ${msg}, skipped" >&2
            continue
        fi
        copy_tree "${src}" "${dst}"
    done
    echo "numa_${i}: ${dst_numa}"
done
