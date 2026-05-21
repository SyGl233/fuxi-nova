#!/usr/bin/env bash
set -euo pipefail

cpu_list_str=""
proc_line="$(grep '^Cpus_allowed_list:' /proc/self/status 2>/dev/null || true)"
cpu_list_str="$(echo "${proc_line}" | awk '{print $2}')"
if [[ -z "${cpu_list_str}" ]] && taskset_out="$(taskset -pc $$ 2>/dev/null)"; then
    # taskset 输出会随 locale 变化，优先使用 /proc；这里仅作为 fallback。
    cpu_list_str="$(echo "${taskset_out}" | sed 's/.*[:：][[:space:]]*//')"
fi

if [[ -z "${cpu_list_str}" ]]; then
    echo "[fuxi-nova-numa] failed to read CPU affinity" >&2
    exit 1
fi

min_cpu="$(echo "${cpu_list_str}" | grep -oE '[0-9]+' | sort -n | head -1)"
if [[ -z "${min_cpu}" ]]; then
    echo "[fuxi-nova-numa] failed to parse CPU affinity: ${cpu_list_str}" >&2
    exit 1
fi

cpu_stride="${FUXI_NOVA_CPU_STRIDE:-38}"
nu=$((min_cpu / cpu_stride))

project_dir="${FUXI_NOVA_PROJECT_DIR:?FUXI_NOVA_PROJECT_DIR is required}"
binary_root="${FUXI_NOVA_NUMA_BINARY_ROOT:?FUXI_NOVA_NUMA_BINARY_ROOT is required}"
binary_name="${FUXI_NOVA_BINARY_NAME:-fuxi_nova_one_step}"
asset_root="${FUXI_NOVA_NUMA_ASSET_ROOT:-}"
use_assets="${FUXI_NOVA_USE_NUMA_ASSETS:-0}"
chdir_assets="${FUXI_NOVA_NUMA_CHDIR_ASSETS:-0}"

exe="${binary_root}/numa_${nu}/${binary_name}"
if [[ ! -x "${exe}" ]]; then
    echo "[fuxi-nova-numa] missing executable for numa_${nu}: ${exe}" >&2
    exit 1
fi

lib_dir="${binary_root}/numa_${nu}/lib"
if [[ -d "${lib_dir}" ]] && compgen -G "${lib_dir}/*" >/dev/null; then
    export LD_LIBRARY_PATH="${lib_dir}:${LD_LIBRARY_PATH:-}"
fi

asset_dir="${project_dir}"
if [[ "${use_assets}" == "1" ]]; then
    asset_dir="${asset_root}/numa_${nu}"
    if [[ ! -d "${asset_dir}" ]]; then
        echo "[fuxi-nova-numa] missing asset directory for numa_${nu}: ${asset_dir}" >&2
        exit 1
    fi
    export FUXI_NOVA_RANK_ASSET_DIR="${asset_dir}"
fi

if [[ "${use_assets}" == "1" && "${chdir_assets}" == "1" ]]; then
    cd "${asset_dir}"
else
    cd "${project_dir}"
fi

echo "[fuxi-nova-numa] rank=${OMPI_COMM_WORLD_RANK:-} numa=${nu} cpu_affinity=${cpu_list_str} exe=${exe} asset_dir=${asset_dir} chdir_assets=${chdir_assets}" >&2
if [[ "${FUXI_NOVA_NUMA_LAUNCH_DEBUG:-0}" == "1" ]]; then
    echo "[fuxi-nova-numa] ldd ${exe}" >&2
    ldd "${exe}" >&2 || true
fi
exec "${exe}" "$@"
