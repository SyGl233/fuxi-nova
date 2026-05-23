#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_phase6c_fused_ablation.sh

Run Phase6C-C fused FFN ablation:
  ZA strategy: 4za_alt, 2za_pair
  gate impl:   fast_rational, poly5

Each combination is a separate SME-kernel compile because these options are
compile-time definitions inside src/kernels/sme/sme_kernel.cpp.

Environment overrides:
  FUXI_NOVA_PHASE6C_LOG_DIR          default: <repo>/../logs_nova/phase6-c-fused-ablation
  FUXI_NOVA_PHASE6C_K_TILES          default: "1024"
  FUXI_NOVA_PHASE6C_ABLATION_ZAS     default: "4za_alt 2za_pair"
  FUXI_NOVA_PHASE6C_ABLATION_GATES   default: "fast_rational poly5"
  FUXI_NOVA_BUILD_DIR                default: build-phase6c-fused-ablation

All normal run_phase6c_ffn_blocked.sh environment variables are forwarded, for
example FUXI_NOVA_DUMP_ROOT, FUXI_NOVA_WEIGHT_ROOT, FUXI_NOVA_CPU_BIND,
FUXI_NOVA_NUMA_DOMAIN, FUXI_NOVA_THREADS, and FUXI_NOVA_M_BLOCK.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ "${FUXI_NOVA_SKIP_BUILD:-0}" == "1" ]]; then
    cat >&2 <<'EOF'
error: FUXI_NOVA_SKIP_BUILD=1 is incompatible with the fused FFN ablation sweep.
Each ZA/gate combination requires a separate SME kernel compile.
EOF
    exit 2
fi

LOG_DIR="${FUXI_NOVA_PHASE6C_LOG_DIR:-${PROJECT_DIR}/../logs_nova/phase6-c-fused-ablation}"
K_TILES="${FUXI_NOVA_PHASE6C_K_TILES:-1024}"
ZAS_RAW="${FUXI_NOVA_PHASE6C_ABLATION_ZAS:-4za_alt 2za_pair}"
GATES_RAW="${FUXI_NOVA_PHASE6C_ABLATION_GATES:-fast_rational poly5}"
ZAS_RAW="${ZAS_RAW//,/ }"
GATES_RAW="${GATES_RAW//,/ }"

declare -a ZAS=()
declare -a GATES=()
read -r -a ZAS <<< "${ZAS_RAW}"
read -r -a GATES <<< "${GATES_RAW}"

mkdir -p "${LOG_DIR}"

for za in "${ZAS[@]}"; do
    for gate in "${GATES[@]}"; do
        echo "Phase6C-C fused FFN ablation: za=${za} gate=${gate}"
        FUXI_NOVA_BUILD_DIR="${FUXI_NOVA_BUILD_DIR:-build-phase6c-fused-ablation}" \
        FUXI_NOVA_PHASE6C_LOG_DIR="${LOG_DIR}" \
        FUXI_NOVA_PHASE6C_K_TILES="${K_TILES}" \
        FUXI_NOVA_PHASE6C_FUSED_MODE=fused4za \
        FUXI_NOVA_FUSED_FFN_ZA="${za}" \
        FUXI_NOVA_FUSED_FFN_GATE="${gate}" \
            "${PROJECT_DIR}/scripts/run_phase6c_ffn_blocked.sh"
    done
done

echo "Phase6C-C fused FFN ablation complete: ${LOG_DIR}"
