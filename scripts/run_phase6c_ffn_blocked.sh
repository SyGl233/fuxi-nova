#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_phase6c_ffn_blocked.sh

Phase 6C-A runs ffn_dump_flow_bench with the blocked FFN prototype:
  W1/W3 produce a FFN-hidden slice -> gate in the slice -> W2 accumulates into
  FP32 C_accum -> final bf16 output.

By default it also runs the Phase 6C-B fused4za worker:
  compile-selected W1/W3 strategy -> compile-selected streaming-safe SVE gate
  directly into W2 A-pack -> W2 FP32 C_accum.

Environment overrides:
  FUXI_NOVA_PHASE6C_LOG_DIR      default: <repo>/../logs_nova/phase6-c
  FUXI_NOVA_PHASE6C_K_TILES      default: "256 512 1024"
  FUXI_NOVA_DUMP_ROOT           default: dump/stage4_a/py_ref/latest
  FUXI_NOVA_WEIGHT_ROOT         default: .
  FUXI_NOVA_BLOCK               default: 0
  FUXI_NOVA_REPEAT              default: 1
  FUXI_NOVA_WARMUP              default: 0
  FUXI_NOVA_THREADS             default: 36
  FUXI_NOVA_M_BLOCK             default: 64
  FUXI_NOVA_FFN_MEMORY          default: ddr; ddr|hbm_w1|hbm_w3|hbm_w1w3|hbm_output|hbm_all
  FUXI_NOVA_NUMA_DOMAIN         default: 8
  FUXI_NOVA_CPU_BIND            default: 304-339
  FUXI_NOVA_ENABLE_NUMA         default: ON; required for explicit DDR/HBM NUMA allocation
  FUXI_NOVA_PHASE6C_FUSED_MODE  default: fused4za; set none to disable fused worker
  FUXI_NOVA_FUSED_FFN_GATE      default: fast_rational; fast_rational|poly5
  FUXI_NOVA_FUSED_FFN_ZA        default: 4za_alt; 4za_alt|2za_pair
  FUXI_NOVA_USE_NUMACTL         default: 1
  FUXI_NOVA_SKIP_BUILD          default: 0

Generated logs:
  <log_dir>/blocked-k256-<za>-<gate>.log when fused_mode=fused4za
  <log_dir>/blocked-k256.log when fused_mode=none
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

LOG_DIR="${FUXI_NOVA_PHASE6C_LOG_DIR:-${PROJECT_DIR}/../logs_nova/phase6-c}"
K_TILES_RAW="${FUXI_NOVA_PHASE6C_K_TILES:-256 512 1024}"
K_TILES_RAW="${K_TILES_RAW//,/ }"
DUMP_ROOT="${FUXI_NOVA_DUMP_ROOT:-dump/stage4_a/py_ref/latest}"
WEIGHT_ROOT="${FUXI_NOVA_WEIGHT_ROOT:-.}"
BLOCK="${FUXI_NOVA_BLOCK:-0}"
REPEAT="${FUXI_NOVA_REPEAT:-1}"
WARMUP="${FUXI_NOVA_WARMUP:-0}"
THREADS="${FUXI_NOVA_THREADS:-36}"
M_BLOCK="${FUXI_NOVA_M_BLOCK:-64}"
MEMORY="${FUXI_NOVA_FFN_MEMORY:-ddr}"
NUMA_DOMAIN="${FUXI_NOVA_NUMA_DOMAIN:-8}"
CPU_BIND="${FUXI_NOVA_CPU_BIND:-304-339}"
FUSED_MODE="${FUXI_NOVA_PHASE6C_FUSED_MODE:-fused4za}"
FUSED_FFN_GATE="${FUXI_NOVA_FUSED_FFN_GATE:-fast_rational}"
FUSED_FFN_ZA="${FUXI_NOVA_FUSED_FFN_ZA:-4za_alt}"
USE_NUMACTL="${FUXI_NOVA_USE_NUMACTL:-1}"

mkdir -p "${LOG_DIR}"

if [[ "${FUXI_NOVA_SKIP_BUILD:-0}" != "1" ]]; then
    local_enable_numa="${FUXI_NOVA_ENABLE_NUMA:-ON}"
    case "${MEMORY}" in
        hbm*) local_enable_numa="ON" ;;
    esac
    FUXI_NOVA_BUILD_APP=OFF \
    FUXI_NOVA_BUILD_BENCH=ON \
    FUXI_NOVA_ENABLE_SME=ON \
    FUXI_NOVA_ENABLE_NUMA="${local_enable_numa}" \
    FUXI_NOVA_FUSED_FFN_GATE="${FUSED_FFN_GATE}" \
    FUXI_NOVA_FUSED_FFN_ZA="${FUSED_FFN_ZA}" \
        "${PROJECT_DIR}/scripts/compile.sh" ffn_dump_flow_bench
fi

BINARY="${PROJECT_DIR}/${FUXI_NOVA_BUILD_DIR:-build-one-step}/ffn_dump_flow_bench"
if [[ ! -x "${BINARY}" ]]; then
    BINARY="${PROJECT_DIR}/${FUXI_NOVA_BUILD_DIR:-build}/ffn_dump_flow_bench"
fi
if [[ ! -x "${BINARY}" ]]; then
    echo "missing executable: ${BINARY}" >&2
    echo "Set FUXI_NOVA_BUILD_DIR to the build directory containing ffn_dump_flow_bench." >&2
    exit 1
fi

declare -a K_TILES=()
read -r -a K_TILES <<< "${K_TILES_RAW}"

run_case() {
    local k_tile="$1"
    if ! [[ "${k_tile}" =~ ^[0-9]+$ ]]; then
        echo "invalid k_tile: ${k_tile}" >&2
        exit 2
    fi
    local log_suffix=""
    if [[ "${FUSED_MODE}" == "fused4za" ]]; then
        log_suffix="-${FUSED_FFN_ZA}-${FUSED_FFN_GATE}"
    fi
    local log_path="${LOG_DIR}/blocked-k${k_tile}${log_suffix}.log"
    echo "Phase6C blocked FFN k_tile=${k_tile} log=${log_path}"
    {
        echo "FuxiNova Phase6C blocked FFN prototype"
        echo "project_dir=${PROJECT_DIR}"
        echo "binary=${BINARY}"
        echo "dump_root=${DUMP_ROOT} weight_root=${WEIGHT_ROOT} block=${BLOCK}"
        echo "repeat=${REPEAT} warmup=${WARMUP} threads=${THREADS} m_block=${M_BLOCK} memory=${MEMORY} numa_domain=${NUMA_DOMAIN} k_tile=${k_tile} fused_mode=${FUSED_MODE} fused_gate=${FUSED_FFN_GATE} fused_za=${FUSED_FFN_ZA}"
        date
        if [[ "${USE_NUMACTL}" != "0" ]] && command -v numactl >/dev/null 2>&1; then
            numactl --physcpubind="${CPU_BIND}" --localalloc \
                "${BINARY}" dump "${DUMP_ROOT}" "${WEIGHT_ROOT}" "${BLOCK}" "${REPEAT}" "${WARMUP}" "${THREADS}" "${M_BLOCK}" scalar "${MEMORY}" "${NUMA_DOMAIN}" "${k_tile}" "${FUSED_MODE}"
        else
            "${BINARY}" dump "${DUMP_ROOT}" "${WEIGHT_ROOT}" "${BLOCK}" "${REPEAT}" "${WARMUP}" "${THREADS}" "${M_BLOCK}" scalar "${MEMORY}" "${NUMA_DOMAIN}" "${k_tile}" "${FUSED_MODE}"
        fi
    } 2>&1 | tee "${log_path}"
}

for k_tile in "${K_TILES[@]}"; do
    run_case "${k_tile}"
done

echo "Phase6C blocked FFN sweep complete: ${LOG_DIR}"
