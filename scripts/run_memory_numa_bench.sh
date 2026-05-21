#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  scripts/run_memory_numa_bench.sh

Purpose:
  Build and run memory_bandwidth_bench with explicit NUMA-backed allocation.
  This is intended for diagnosing per-NUMA DDR/HBM bandwidth anomalies such as
  die1 NUMA4/5 tail latency.

Environment overrides:
  FUXI_NOVA_BUILD_DIR          default: build-memory-numa
  FUXI_NOVA_NUMA_LIST          default: 4-7
  FUXI_NOVA_MEMORY_TIERS       default: ddr,hbm; valid: posix,ddr,hbm
  FUXI_NOVA_THREADS            default: 36
  FUXI_NOVA_CPUS_PER_RANK      default: 36
  FUXI_NOVA_CPU_STRIDE         default: 38
  FUXI_NOVA_PIN_CPU_OFFSET     default: 0
  FUXI_NOVA_STREAM_MIB         default: 512
  FUXI_NOVA_REPEAT             default: 10
  FUXI_NOVA_WARMUP             default: 2
  FUXI_NOVA_LAYOUT_WINDOWS     default: 128
  FUXI_NOVA_HBM_NODE_BASE      default: 16
  FUXI_NOVA_LOG_PATH           optional; tee all output to this file
  FUXI_NOVA_SKIP_BUILD=1       skip compile step and use existing executable
  FUXI_NOVA_CONTINUE_ON_ERROR  default: 1; continue after a NUMA/tier failure

Examples:
  # Diagnose die1 DDR/HBM, one process per NUMA run sequentially.
  FUXI_NOVA_NUMA_LIST=4-7 scripts/run_memory_numa_bench.sh

  # Compare healthy 12p NUMA set, still sequential by NUMA.
  FUXI_NOVA_NUMA_LIST=0-3,8-15 scripts/run_memory_numa_bench.sh

  # Reproduce production conservative thread layout.
  FUXI_NOVA_NUMA_LIST=4-7 FUXI_NOVA_THREADS=35 FUXI_NOVA_PIN_CPU_OFFSET=1 \
    scripts/run_memory_numa_bench.sh
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

BUILD_DIR="${FUXI_NOVA_BUILD_DIR:-build-memory-numa}"
NUMA_LIST_TEXT="${FUXI_NOVA_NUMA_LIST:-4-7}"
MEMORY_TIERS_TEXT="${FUXI_NOVA_MEMORY_TIERS:-ddr,hbm}"
THREADS="${FUXI_NOVA_THREADS:-36}"
CPUS_PER_RANK="${FUXI_NOVA_CPUS_PER_RANK:-36}"
CPU_STRIDE="${FUXI_NOVA_CPU_STRIDE:-38}"
PIN_CPU_OFFSET="${FUXI_NOVA_PIN_CPU_OFFSET:-0}"
STREAM_MIB="${FUXI_NOVA_STREAM_MIB:-512}"
REPEAT="${FUXI_NOVA_REPEAT:-10}"
WARMUP="${FUXI_NOVA_WARMUP:-2}"
LAYOUT_WINDOWS="${FUXI_NOVA_LAYOUT_WINDOWS:-128}"
HBM_NODE_BASE="${FUXI_NOVA_HBM_NODE_BASE:-16}"
CONTINUE_ON_ERROR="${FUXI_NOVA_CONTINUE_ON_ERROR:-1}"

if [[ -n "${FUXI_NOVA_LOG_PATH:-}" ]]; then
    mkdir -p "$(dirname "${FUXI_NOVA_LOG_PATH}")"
    exec > >(tee "${FUXI_NOVA_LOG_PATH}") 2>&1
fi

parse_numa_list() {
    local text="$1"
    local -a out=()
    local token start end i
    IFS=',' read -r -a tokens <<< "${text}"
    for token in "${tokens[@]}"; do
        token="${token//[[:space:]]/}"
        [[ -z "${token}" ]] && continue
        if [[ "${token}" =~ ^[0-9]+-[0-9]+$ ]]; then
            start="${token%-*}"
            end="${token#*-}"
            if (( start > end )); then
                echo "invalid NUMA range: ${token}" >&2
                return 1
            fi
            for ((i = start; i <= end; ++i)); do
                out+=("${i}")
            done
        elif [[ "${token}" =~ ^[0-9]+$ ]]; then
            out+=("${token}")
        else
            echo "invalid NUMA token: ${token}" >&2
            return 1
        fi
    done
    printf '%s\n' "${out[@]}"
}

parse_tiers() {
    local text="$1"
    local -a out=()
    local token
    IFS=',' read -r -a tokens <<< "${text}"
    for token in "${tokens[@]}"; do
        token="${token//[[:space:]]/}"
        [[ -z "${token}" ]] && continue
        case "${token}" in
            posix|ddr|hbm) out+=("${token}") ;;
            *)
                echo "invalid memory tier: ${token}; expected posix, ddr, or hbm" >&2
                return 1
                ;;
        esac
    done
    printf '%s\n' "${out[@]}"
}

mapfile -t NUMA_LIST < <(parse_numa_list "${NUMA_LIST_TEXT}")
mapfile -t MEMORY_TIERS < <(parse_tiers "${MEMORY_TIERS_TEXT}")

if [[ "${#NUMA_LIST[@]}" -eq 0 ]]; then
    echo "empty FUXI_NOVA_NUMA_LIST" >&2
    exit 1
fi
if [[ "${#MEMORY_TIERS[@]}" -eq 0 ]]; then
    echo "empty FUXI_NOVA_MEMORY_TIERS" >&2
    exit 1
fi

cd "${PROJECT_DIR}"

if [[ "${FUXI_NOVA_SKIP_BUILD:-0}" != "1" ]]; then
    FUXI_NOVA_BUILD_DIR="${BUILD_DIR}" \
    FUXI_NOVA_BUILD_APP=OFF \
    FUXI_NOVA_BUILD_BENCH=ON \
    FUXI_NOVA_ENABLE_SME=OFF \
    FUXI_NOVA_ENABLE_SVE=OFF \
    FUXI_NOVA_ENABLE_KBLAS=OFF \
    FUXI_NOVA_ENABLE_MPI=OFF \
    FUXI_NOVA_ENABLE_NUMA=ON \
        "${SCRIPT_DIR}/compile.sh" memory_bandwidth_bench
fi

EXE="${PROJECT_DIR}/${BUILD_DIR}/memory_bandwidth_bench"
if [[ ! -x "${EXE}" ]]; then
    echo "missing executable: ${EXE}" >&2
    exit 1
fi

echo "FuxiNova NUMA memory bench run"
echo "project_dir=${PROJECT_DIR}"
echo "exe=${EXE}"
echo "numa_list=${NUMA_LIST[*]}"
echo "memory_tiers=${MEMORY_TIERS[*]}"
echo "threads=${THREADS} cpus_per_rank=${CPUS_PER_RANK} cpu_stride=${CPU_STRIDE} pin_cpu_offset=${PIN_CPU_OFFSET}"
echo "stream_mib=${STREAM_MIB} repeat=${REPEAT} warmup=${WARMUP} layout_windows=${LAYOUT_WINDOWS}"
echo "continue_on_error=${CONTINUE_ON_ERROR}"
date

failures=0
for numa in "${NUMA_LIST[@]}"; do
    cpu_start=$((numa * CPU_STRIDE))
    cpu_end=$((cpu_start + CPUS_PER_RANK - 1))
    cpu_bind="${cpu_start}-${cpu_end}"
    for tier in "${MEMORY_TIERS[@]}"; do
        case "${tier}" in
            posix) alloc_node=-1 ;;
            ddr) alloc_node="${numa}" ;;
            hbm) alloc_node=$((HBM_NODE_BASE + numa)) ;;
        esac
        echo
        echo "=== memory_bench numa=${numa} cpu_bind=${cpu_bind} tier=${tier} alloc_node=${alloc_node} ==="
        set +e
        if command -v numactl >/dev/null 2>&1; then
            FUXI_NOVA_PIN_WORKERS=1 \
            FUXI_NOVA_PIN_CPU_OFFSET="${PIN_CPU_OFFSET}" \
            FUXI_NOVA_THREAD_TIMING=1 \
                numactl --physcpubind="${cpu_bind}" \
                "${EXE}" "${STREAM_MIB}" "${THREADS}" "${REPEAT}" "${WARMUP}" "${LAYOUT_WINDOWS}" "${tier}" "${alloc_node}"
            status=$?
        else
            echo "warning: numactl not found; running without CPU binding" >&2
            FUXI_NOVA_PIN_WORKERS=1 \
            FUXI_NOVA_PIN_CPU_OFFSET="${PIN_CPU_OFFSET}" \
            FUXI_NOVA_THREAD_TIMING=1 \
                "${EXE}" "${STREAM_MIB}" "${THREADS}" "${REPEAT}" "${WARMUP}" "${LAYOUT_WINDOWS}" "${tier}" "${alloc_node}"
            status=$?
        fi
        set -e
        echo "=== memory_bench_done numa=${numa} tier=${tier} status=${status} ==="
        if [[ "${status}" -ne 0 ]]; then
            failures=$((failures + 1))
            if [[ "${CONTINUE_ON_ERROR}" != "1" && "${CONTINUE_ON_ERROR}" != "ON" && "${CONTINUE_ON_ERROR}" != "on" && "${CONTINUE_ON_ERROR}" != "true" ]]; then
                exit "${status}"
            fi
        fi
    done
done

date
echo "memory_bench_failures=${failures}"
if [[ "${failures}" -ne 0 ]]; then
    exit 1
fi
