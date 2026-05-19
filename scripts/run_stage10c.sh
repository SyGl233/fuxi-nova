#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export FUXI_NOVA_BUILD_DIR="${FUXI_NOVA_BUILD_DIR:-build-stage10-decoder}"
export FUXI_NOVA_LOG_DIR="${FUXI_NOVA_LOG_DIR:-${PROJECT_DIR}/../logs_nova/stage10-c}"
export FUXI_NOVA_LOG_NAME="${FUXI_NOVA_LOG_NAME:-v1.log}"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_stage10c.sh

Environment overrides:
  FUXI_NOVA_BUILD_DIR        default: build-stage10-decoder
  FUXI_NOVA_SKIP_BUILD=1     skip scripts/compile.sh
  FUXI_NOVA_DIDA_INPUT       default: data/fp32_input.bin
  FUXI_NOVA_FORCING          default: data/fp32_forcing.bin
  FUXI_NOVA_BUFFER_ROOT      default: model_buffers
  FUXI_NOVA_STAGE9A_DUMP     default: dump/stage9_a/py_ref/latest
  FUXI_NOVA_STAGE9B_DUMP     default: dump/stage9_b/py_ref/latest
  FUXI_NOVA_STAGE10B_DUMP    default: dump/stage10_b/py_ref/latest
  FUXI_NOVA_EMBED_DUMP       default: dump/stage8_d/py_ref/latest
  FUXI_NOVA_WEIGHT_ROOT      default: .
  FUXI_NOVA_REPEAT           default: 1
  FUXI_NOVA_WARMUP           default: 0
  FUXI_NOVA_THREADS          default: 36
  FUXI_NOVA_M_BLOCK          default: 64
  FUXI_NOVA_POST             default: scalar
  FUXI_NOVA_CHECK            default: check; use perf for no reference I/O
  FUXI_NOVA_HOUR             default: 0.0
  FUXI_NOVA_DOY              default: 256/365 for 2024-09-12
  FUXI_NOVA_STEP             default: 0.0
  FUXI_NOVA_DUMP_DIDA_OUTPUT default: none; set to a .bin path to dump final f32 DIDA tensor
  FUXI_NOVA_CPU_BIND         default: 0-35
  FUXI_NOVA_USE_NUMACTL=0    run without numactl binding
  FUXI_NOVA_LOG_DIR          default: <repo>/../logs_nova/stage10-c
  FUXI_NOVA_LOG_NAME         default: v1.log

Stage10-C runs the DIDA-direct single-step full flow:
  raw DIDA70 + forcing -> direct normalized/reset patch im2col
  -> patch/const embed -> dynamic timestep embed -> 30 Swin blocks
  -> final AdaLN+h0 -> selected deconv channels -> direct DIDA70 output.
It does not materialize Fuxi85 input/output buffers and does not write SST back
to the final output because DIDA70 has no SST channel.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

DIDA_INPUT="${FUXI_NOVA_DIDA_INPUT:-data/fp32_input.bin}"
FORCING="${FUXI_NOVA_FORCING:-data/fp32_forcing.bin}"
BUFFER_ROOT="${FUXI_NOVA_BUFFER_ROOT:-model_buffers}"
STAGE9A_DUMP="${FUXI_NOVA_STAGE9A_DUMP:-dump/stage9_a/py_ref/latest}"
STAGE9B_DUMP="${FUXI_NOVA_STAGE9B_DUMP:-dump/stage9_b/py_ref/latest}"
STAGE10B_DUMP="${FUXI_NOVA_STAGE10B_DUMP:-dump/stage10_b/py_ref/latest}"
EMBED_DUMP="${FUXI_NOVA_EMBED_DUMP:-dump/stage8_d/py_ref/latest}"
WEIGHT_ROOT="${FUXI_NOVA_WEIGHT_ROOT:-.}"
REPEAT="${FUXI_NOVA_REPEAT:-1}"
WARMUP="${FUXI_NOVA_WARMUP:-0}"
THREADS="${FUXI_NOVA_THREADS:-36}"
M_BLOCK="${FUXI_NOVA_M_BLOCK:-64}"
POST="${FUXI_NOVA_POST:-scalar}"
CHECK="${FUXI_NOVA_CHECK:-check}"
HOUR="${FUXI_NOVA_HOUR:-0.0}"
DOY="${FUXI_NOVA_DOY:-0.7013698630136986}"
STEP="${FUXI_NOVA_STEP:-0.0}"
DUMP_DIDA_OUTPUT="${FUXI_NOVA_DUMP_DIDA_OUTPUT:-none}"
CPU_BIND="${FUXI_NOVA_CPU_BIND:-0-35}"
USE_NUMACTL="${FUXI_NOVA_USE_NUMACTL:-1}"
LOG_PATH="${FUXI_NOVA_LOG_DIR}/${FUXI_NOVA_LOG_NAME}"

mkdir -p "${FUXI_NOVA_LOG_DIR}"

run_stage10c() {
    cd "${PROJECT_DIR}"

    echo "FuxiNova Stage10-C run"
    echo "project_dir=${PROJECT_DIR}"
    echo "build_dir=${FUXI_NOVA_BUILD_DIR}"
    echo "dida_input=${DIDA_INPUT}"
    echo "forcing=${FORCING}"
    echo "buffer_root=${BUFFER_ROOT}"
    echo "stage9a_dump=${STAGE9A_DUMP}"
    echo "stage9b_dump=${STAGE9B_DUMP}"
    echo "stage10b_dump=${STAGE10B_DUMP}"
    echo "embed_dump=${EMBED_DUMP}"
    echo "weight_root=${WEIGHT_ROOT}"
    echo "repeat=${REPEAT} warmup=${WARMUP} threads=${THREADS} m_block=${M_BLOCK} post=${POST} check=${CHECK}"
    echo "hour=${HOUR} doy=${DOY} step=${STEP}"
    echo "dump_dida_output=${DUMP_DIDA_OUTPUT}"
    echo "cpu_bind=${CPU_BIND} use_numactl=${USE_NUMACTL}"
    echo "log_path=${LOG_PATH}"
    date

    if [[ "${FUXI_NOVA_SKIP_BUILD:-0}" != "1" ]]; then
        "${PROJECT_DIR}/scripts/compile.sh" decoder_full_flow_bench
    fi

    local binary="${PROJECT_DIR}/${FUXI_NOVA_BUILD_DIR}/decoder_full_flow_bench"
    if [[ ! -x "${binary}" ]]; then
        echo "missing executable: ${binary}" >&2
        return 1
    fi

    local -a run_prefix
    if [[ "${USE_NUMACTL}" != "0" ]] && command -v numactl >/dev/null 2>&1; then
        run_prefix=(numactl "--physcpubind=${CPU_BIND}" --localalloc)
    else
        run_prefix=()
    fi

    local prefix_text=""
    if ((${#run_prefix[@]} > 0)); then
        prefix_text="${run_prefix[*]} "
    fi
    local -a args=(
        "stage10c"
        "${DIDA_INPUT}"
        "${FORCING}"
        "${BUFFER_ROOT}"
        "${STAGE9A_DUMP}"
        "${STAGE9B_DUMP}"
        "${STAGE10B_DUMP}"
        "${EMBED_DUMP}"
        "${WEIGHT_ROOT}"
        "${REPEAT}"
        "${WARMUP}"
        "${THREADS}"
        "${M_BLOCK}"
        "${POST}"
        "${CHECK}"
        "${HOUR}"
        "${DOY}"
        "${STEP}"
        "${DUMP_DIDA_OUTPUT}"
    )

    echo "${prefix_text}${binary} ${args[*]}"
    if ((${#run_prefix[@]} > 0)); then
        "${run_prefix[@]}" "${binary}" "${args[@]}"
    else
        "${binary}" "${args[@]}"
    fi

    echo
    echo "FuxiNova Stage10-C run complete"
    date
}

set +e
run_stage10c 2>&1 | tee "${LOG_PATH}"
status=${PIPESTATUS[0]}
set -e
exit "${status}"
