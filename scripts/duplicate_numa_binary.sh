#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  scripts/duplicate_numa_binary.sh /path/to/executable

Environment overrides:
  FUXI_NOVA_NUMA_BINARY_ROOT   default: <executable-dir>/noshared_libraries
  FUXI_NOVA_TOTAL_NUMA         default: 16
  FUXI_NOVA_DUP_MODE           default: copy; one of copy, hardlink, symlink
  FUXI_NOVA_DUP_COPY_LIBS      default: 0; set 1 to copy non-skipped shared-library deps
  FUXI_NOVA_DUP_PATCHELF       default: 0; set 1 to rewrite NEEDED to local lib copies
  FUXI_NOVA_DUP_INCLUDE_MPI_LIBS=1 copy/patch MPI runtime libraries too
  FUXI_NOVA_DUP_INCLUDE_SYSTEM_LIBS=1 copy/patch glibc/system runtime libraries too
  FUXI_NOVA_PATCHELF           default: first patchelf in PATH, or scripts/patchelf if present

This script follows the FuxiCpp NUMA duplication idea:
  - create one executable copy per NUMA under numa_<id>/
  - optionally copy transitive shared-library dependencies into numa_<id>/lib/
  - when explicitly enabled, replace NEEDED entries to point at local lib copies

The default copy mode creates real file copies. hardlink/symlink are useful only for
quick diagnostics and do not provide the same page-cache isolation.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ "$#" -lt 1 ]]; then
    usage >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BINARY="$(readlink -f "$1" 2>/dev/null || realpath "$1")"
BINARY_DIR="$(dirname "${BINARY}")"
BINARY_NAME="$(basename "${BINARY}")"
NUMA_ROOT="${FUXI_NOVA_NUMA_BINARY_ROOT:-${BINARY_DIR}/noshared_libraries}"
TOTAL_NUMA="${FUXI_NOVA_TOTAL_NUMA:-16}"
DUP_MODE="${FUXI_NOVA_DUP_MODE:-copy}"
COPY_LIBS="${FUXI_NOVA_DUP_COPY_LIBS:-0}"
DUP_PATCHELF="${FUXI_NOVA_DUP_PATCHELF:-0}"
INCLUDE_MPI_LIBS="${FUXI_NOVA_DUP_INCLUDE_MPI_LIBS:-0}"
INCLUDE_SYSTEM_LIBS="${FUXI_NOVA_DUP_INCLUDE_SYSTEM_LIBS:-0}"

detect_patchelf() {
    if [[ -n "${FUXI_NOVA_PATCHELF:-}" && -x "${FUXI_NOVA_PATCHELF}" ]]; then
        echo "${FUXI_NOVA_PATCHELF}"
        return 0
    fi
    if command -v patchelf >/dev/null 2>&1; then
        command -v patchelf
        return 0
    fi
    if [[ -x "${SCRIPT_DIR}/patchelf" ]]; then
        echo "${SCRIPT_DIR}/patchelf"
        return 0
    fi
    return 1
}

if [[ ! -x "${BINARY}" ]]; then
    echo "missing executable: ${BINARY}" >&2
    exit 1
fi
if ! command -v ldd >/dev/null 2>&1; then
    echo "ldd is required on the target machine for binary duplication" >&2
    exit 1
fi

copy_one_file() {
    local src="$1"
    local dst="$2"
    mkdir -p "$(dirname "${dst}")"
    case "${DUP_MODE}" in
        copy)
            cp -aL "${src}" "${dst}"
            ;;
        hardlink)
            ln -f "${src}" "${dst}"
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

declare -a DEPS=()
declare -A SEEN=()

collect_deps() {
    local elf="$1"
    while IFS= read -r dep; do
        [[ -n "${dep}" && -f "${dep}" ]] || continue
        local resolved
        resolved="$(readlink -f "${dep}" 2>/dev/null || realpath "${dep}")"
        if [[ -z "${SEEN[${resolved}]:-}" ]]; then
            SEEN["${resolved}"]=1
            DEPS+=("${dep}")
            collect_deps "${resolved}"
        fi
    done < <(
        ldd "${elf}" 2>/dev/null | awk '
            /not a dynamic executable/ { next }
            $2 == "=>" && $3 ~ /^\// { print $3; next }
            $1 ~ /^\// { print $1; next }
        '
    )
}

should_skip_dep() {
    local dep="$1"
    local base
    base="$(basename "${dep}")"
    if [[ "${INCLUDE_MPI_LIBS}" != "1" ]]; then
        case "${base}" in
            libmpi*|libopen-rte*|libopen-pal*|libhwloc*|libpmix*|libevent*|libucp*|libuct*|libucs*|libucc*|libmca*)
                return 0
                ;;
        esac
    fi
    if [[ "${INCLUDE_SYSTEM_LIBS}" != "1" ]]; then
        case "${base}" in
            ld-linux-*|libc.so*|libm.so*|libpthread.so*|libdl.so*|librt.so*|libresolv.so*|libnsl.so*|libutil.so*)
                return 0
                ;;
        esac
    fi
    return 1
}

patch_needed_to_local_libs() {
    local elf="$1"
    local lib_dir="$2"
    local patchelf="$3"
    [[ -x "${patchelf}" ]] || return 0
    [[ -f "${elf}" ]] || return 0

    local needed
    needed="$("${patchelf}" --print-needed "${elf}" 2>/dev/null || true)"
    [[ -n "${needed}" ]] || return 0

    local dep
    while IFS= read -r dep; do
        [[ -n "${dep}" ]] || continue
        local base
        base="$(basename "${dep}")"
        if [[ -f "${lib_dir}/${base}" ]]; then
            "${patchelf}" --replace-needed "${dep}" "${lib_dir}/${base}" "${elf}" 2>/dev/null || true
        fi
    done <<< "${needed}"
}

if [[ "${COPY_LIBS}" == "1" ]]; then
    collect_deps "${BINARY}"
fi
PATCHELF=""
if [[ "${COPY_LIBS}" == "1" && "${DUP_PATCHELF}" == "1" ]]; then
    PATCHELF="$(detect_patchelf || true)"
fi

echo "FuxiNova NUMA binary duplication"
echo "binary=${BINARY}"
echo "numa_root=${NUMA_ROOT}"
echo "total_numa=${TOTAL_NUMA} mode=${DUP_MODE}"
echo "copy_libs=${COPY_LIBS} dependency_count=${#DEPS[@]} patchelf=${PATCHELF:-<disabled>} include_mpi_libs=${INCLUDE_MPI_LIBS} include_system_libs=${INCLUDE_SYSTEM_LIBS}"

for i in $(seq 0 $((TOTAL_NUMA - 1))); do
    dst_dir="${NUMA_ROOT}/numa_${i}"
    lib_dir="${dst_dir}/lib"
    mkdir -p "${dst_dir}"
    rm -rf "${lib_dir}"
    if [[ "${COPY_LIBS}" == "1" ]]; then
        mkdir -p "${lib_dir}"
    fi

    copy_one_file "${BINARY}" "${dst_dir}/${BINARY_NAME}"
    chmod +x "${dst_dir}/${BINARY_NAME}" || true

    copied_count=0
    skipped_count=0
    if [[ "${COPY_LIBS}" == "1" ]]; then
        for dep in "${DEPS[@]}"; do
            if should_skip_dep "${dep}"; then
                skipped_count=$((skipped_count + 1))
                continue
            fi
            copy_one_file "${dep}" "${lib_dir}/$(basename "${dep}")"
            copied_count=$((copied_count + 1))
        done
    fi

    if [[ -n "${PATCHELF}" ]]; then
        patch_needed_to_local_libs "${dst_dir}/${BINARY_NAME}" "${lib_dir}" "${PATCHELF}"
        for dep_file in "${lib_dir}"/*; do
            [[ -f "${dep_file}" ]] || continue
            patch_needed_to_local_libs "${dep_file}" "${lib_dir}" "${PATCHELF}"
        done
    fi

    echo "numa_${i}: ${dst_dir}/${BINARY_NAME} copied_deps=${copied_count} skipped_deps=${skipped_count}"
done
