#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export FUXI_NOVA_BUILD_DIR="${FUXI_NOVA_BUILD_DIR:-build-one-step}"
export FUXI_NOVA_LOG_DIR="${FUXI_NOVA_LOG_DIR:-${PROJECT_DIR}/../logs_nova/one-step}"
export FUXI_NOVA_LOG_NAME="${FUXI_NOVA_LOG_NAME:-v1.log}"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_one_step.sh

Environment overrides:
  FUXI_NOVA_SKIP_BUILD=1       skip scripts/compile.sh
  FUXI_NOVA_DIDA_INPUT         default: data/fp32_input.bin
  FUXI_NOVA_FORCING            default: data/fp32_forcing.bin
  FUXI_NOVA_BUFFER_ROOT        default: model_buffers
  FUXI_NOVA_WEIGHT_ROOT        default: .
  FUXI_NOVA_OUTPUT             default: none; set to .bin path to dump DIDA70 output
  FUXI_NOVA_REFERENCE_OUTPUT   default: dump/stage10_c/nova_dida_output_f32_DidaNCHW_1x70x1801x3600.bin
  FUXI_NOVA_CHECK              default: 1; final DIDA70 check against Stage10-C dump
  FUXI_NOVA_CHECK_ALL_RANKS    default: 0
  FUXI_NOVA_PROGRESS           default: 1
  FUXI_NOVA_BLOCK_SUMMARY      default: 0
  FUXI_NOVA_BLOCK_DETAIL       default: 0
  FUXI_NOVA_PATCH_EMBED_DETAIL default: 0; Phase4B split Patch/Const Embed timing
  FUXI_NOVA_PRINT_AFFINITY     default: 1
  FUXI_NOVA_PIN_WORKERS        default: 1; pin persistent worker threads inside current CPU affinity
  FUXI_NOVA_PIN_CPU_OFFSET     default: 0; offset inside current affinity, e.g. 1 with 35 threads skips first CPU
  FUXI_NOVA_THREAD_TIMING      default: 0; print ThreadTeam per-thread aggregate diagnostics
  FUXI_NOVA_REPEAT             default: 1
  FUXI_NOVA_WARMUP             default: 0
  FUXI_NOVA_THREADS            default: 36
  FUXI_NOVA_M_BLOCK            default: 64
  FUXI_NOVA_FFN_TILED          default: 1; Phase2A tiled FFN
  FUXI_NOVA_FFN_TILE_ROWS      default: 512
  FUXI_NOVA_FFN_W2_TILE_ROWS   default: 0; Phase6B W2-only row blocking, 0 means FFN_TILE_ROWS
  FUXI_NOVA_FFN_FUSED          default: 0; Phase6C-C fused streaming FFN worker
  FUXI_NOVA_FFN_FUSED_K_TILE   default: 1024
  FUXI_NOVA_SMALL_OP_SVE       default: 0; Phase8A SVE residual-gate small operator path
  FUXI_NOVA_FFN_RESIDUAL2_FUSION default: 0; Phase8A fuse residual2 into fused FFN output
  FUXI_NOVA_FUSED_FFN_GATE     default: poly5 when FFN_FUSED=1, else fast_rational; fast_rational|poly5
  FUXI_NOVA_FUSED_FFN_ZA       default: 4za_alt; 4za_alt|2za_pair
  FUXI_NOVA_FFN_GATE_PACK      default: 0; Phase3B direct SiLU gate -> W2 A-pack scratch
  FUXI_NOVA_FFN_GATE_IMPL      default: scalar_selected; scalar_selected|fast_rational|sve_fast_rational|sve_fexpa
  FUXI_NOVA_FFN_WEIGHT_STAGE   default: 0; Phase3C copy current block packed FFN weights to HBM
  FUXI_NOVA_FFN_WEIGHT_PREFETCH default: 0; Phase3D-A double-buffer prefetch mock for staged FFN weights
  FUXI_NOVA_FFN_WEIGHT_PREFETCH_ASYNC default: 0; Phase3D-B async worker backend for FFN weight prefetch
  FUXI_NOVA_ATTENTION_WEIGHT_STAGE default: 0; Phase3E-A copy current block packed QKV/Wo weights to HBM
  FUXI_NOVA_FLASH_ATTENTION    default: 0; Phase2D FlashAttention core, auto-enables build option
  FUXI_NOVA_FLASH_QKV_PREPACK  default: 0; Phase2D-B2 RoPE emits Flash-packed Q/K/V
  FUXI_NOVA_FLASH_KV_CACHE     default: 0; Phase2D-B3 cache packed K/V tiles inside Flash core
  FUXI_NOVA_FLASH_KV_TILE      default: 128; Phase7A FlashAttention KV tile, one of 64 128 256 320 640
  FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING default: 0; Phase4A split Flash core timing
  FUXI_NOVA_ATTENTION_SOFTMAX_IMPL default: prod_double; prod_double|sve_poly_exp5|sve_poly_exp7|sve_fexpa_exp2
  FUXI_NOVA_PATCH_GEMM_KBLOCKED default: 0; Phase4C-A K-blocked Patch Embed GEMM
  FUXI_NOVA_PATCH_GEMM_K_TILE  default: 1536
  FUXI_NOVA_PATCH_IM2COL_PACK_FUSION default: 0; Phase9A direct patch producer -> SME A-pack
  FUXI_NOVA_PATCH_IM2COL_PACK_GROUP_BLOCKS default: 1; Phase9B grouped m-blocks per fused Patch GEMM call
  FUXI_NOVA_HBM_WORKSPACE      default: 0; Phase2B HBM workspace slots
  FUXI_NOVA_HBM_NODE           default: -1; auto from current CPU affinity
  FUXI_NOVA_HBM_NODE_BASE      default: 16
  FUXI_NOVA_HBM_NODE_MAP       default: empty; cpu_numa:hbm_node overrides, e.g. 0:17,1:16
  FUXI_NOVA_CPU_STRIDE         default: 38
  FUXI_NOVA_MEMORY_REPORT      default: 1; print RSS and workspace accounting
  FUXI_NOVA_MEMORY_DETAIL      default: 0; print every workspace buffer
  FUXI_NOVA_HOUR               default: 0.0
  FUXI_NOVA_DOY                default: 0.7013698630136986
  FUXI_NOVA_STEP               default: 0.0
  FUXI_NOVA_CPU_BIND           default: 304-339; NUMA8 first 36 CPUs
  FUXI_NOVA_USE_NUMACTL=0      run without numactl binding
  FUXI_NOVA_LOG_PATH           optional full log path; overrides LOG_DIR/LOG_NAME
  FUXI_NOVA_LOG_DIR            default: <repo>/../logs_nova/one-step
  FUXI_NOVA_LOG_NAME           default: v1.log

This script runs the new production entrypoint fuxi_nova_one_step.
It does not use the long decoder_full_flow_bench source file.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

DIDA_INPUT="${FUXI_NOVA_DIDA_INPUT:-data/fp32_input.bin}"
FORCING="${FUXI_NOVA_FORCING:-data/fp32_forcing.bin}"
BUFFER_ROOT="${FUXI_NOVA_BUFFER_ROOT:-model_buffers}"
WEIGHT_ROOT="${FUXI_NOVA_WEIGHT_ROOT:-.}"
OUTPUT="${FUXI_NOVA_OUTPUT:-none}"
REFERENCE_OUTPUT="${FUXI_NOVA_REFERENCE_OUTPUT:-dump/stage10_c/nova_dida_output_f32_DidaNCHW_1x70x1801x3600.bin}"
CHECK="${FUXI_NOVA_CHECK:-1}"
CHECK_ALL_RANKS="${FUXI_NOVA_CHECK_ALL_RANKS:-0}"
PROGRESS="${FUXI_NOVA_PROGRESS:-1}"
BLOCK_SUMMARY="${FUXI_NOVA_BLOCK_SUMMARY:-0}"
BLOCK_DETAIL="${FUXI_NOVA_BLOCK_DETAIL:-0}"
PATCH_EMBED_DETAIL="${FUXI_NOVA_PATCH_EMBED_DETAIL:-0}"
PRINT_AFFINITY="${FUXI_NOVA_PRINT_AFFINITY:-1}"
PIN_WORKERS="${FUXI_NOVA_PIN_WORKERS:-1}"
PIN_CPU_OFFSET="${FUXI_NOVA_PIN_CPU_OFFSET:-0}"
THREAD_TIMING="${FUXI_NOVA_THREAD_TIMING:-0}"
REPEAT="${FUXI_NOVA_REPEAT:-1}"
WARMUP="${FUXI_NOVA_WARMUP:-0}"
THREADS="${FUXI_NOVA_THREADS:-36}"
M_BLOCK="${FUXI_NOVA_M_BLOCK:-64}"
FFN_TILED="${FUXI_NOVA_FFN_TILED:-1}"
FFN_TILE_ROWS="${FUXI_NOVA_FFN_TILE_ROWS:-512}"
FFN_W2_TILE_ROWS="${FUXI_NOVA_FFN_W2_TILE_ROWS:-0}"
FFN_FUSED="${FUXI_NOVA_FFN_FUSED:-0}"
FFN_FUSED_K_TILE="${FUXI_NOVA_FFN_FUSED_K_TILE:-1024}"
SMALL_OP_SVE="${FUXI_NOVA_SMALL_OP_SVE:-0}"
FFN_RESIDUAL2_FUSION="${FUXI_NOVA_FFN_RESIDUAL2_FUSION:-0}"
FUSED_FFN_GATE="${FUXI_NOVA_FUSED_FFN_GATE:-}"
FUSED_FFN_ZA="${FUXI_NOVA_FUSED_FFN_ZA:-}"
FFN_GATE_PACK="${FUXI_NOVA_FFN_GATE_PACK:-0}"
FFN_GATE_IMPL="${FUXI_NOVA_FFN_GATE_IMPL:-scalar_selected}"
FFN_WEIGHT_STAGE="${FUXI_NOVA_FFN_WEIGHT_STAGE:-0}"
FFN_WEIGHT_PREFETCH="${FUXI_NOVA_FFN_WEIGHT_PREFETCH:-0}"
FFN_WEIGHT_PREFETCH_ASYNC="${FUXI_NOVA_FFN_WEIGHT_PREFETCH_ASYNC:-0}"
ATTENTION_WEIGHT_STAGE="${FUXI_NOVA_ATTENTION_WEIGHT_STAGE:-0}"
FLASH_ATTENTION="${FUXI_NOVA_FLASH_ATTENTION:-0}"
FLASH_QKV_PREPACK="${FUXI_NOVA_FLASH_QKV_PREPACK:-0}"
FLASH_KV_CACHE="${FUXI_NOVA_FLASH_KV_CACHE:-0}"
FLASH_KV_TILE="${FUXI_NOVA_FLASH_KV_TILE:-128}"
ATTENTION_CORE_DETAIL_TIMING="${FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING:-0}"
ATTENTION_SOFTMAX_IMPL="${FUXI_NOVA_ATTENTION_SOFTMAX_IMPL:-prod_double}"
PATCH_GEMM_KBLOCKED="${FUXI_NOVA_PATCH_GEMM_KBLOCKED:-0}"
PATCH_GEMM_K_TILE="${FUXI_NOVA_PATCH_GEMM_K_TILE:-1536}"
PATCH_IM2COL_PACK_FUSION="${FUXI_NOVA_PATCH_IM2COL_PACK_FUSION:-0}"
PATCH_IM2COL_PACK_GROUP_BLOCKS="${FUXI_NOVA_PATCH_IM2COL_PACK_GROUP_BLOCKS:-1}"
HBM_WORKSPACE="${FUXI_NOVA_HBM_WORKSPACE:-0}"
HBM_NODE="${FUXI_NOVA_HBM_NODE:--1}"
HBM_NODE_BASE="${FUXI_NOVA_HBM_NODE_BASE:-16}"
HBM_NODE_MAP="${FUXI_NOVA_HBM_NODE_MAP:-}"
CPU_STRIDE="${FUXI_NOVA_CPU_STRIDE:-38}"
MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-1}"
MEMORY_DETAIL="${FUXI_NOVA_MEMORY_DETAIL:-0}"
HOUR="${FUXI_NOVA_HOUR:-0.0}"
DOY="${FUXI_NOVA_DOY:-0.7013698630136986}"
STEP="${FUXI_NOVA_STEP:-0.0}"
CPU_BIND="${FUXI_NOVA_CPU_BIND:-304-339}"
USE_NUMACTL="${FUXI_NOVA_USE_NUMACTL:-1}"
LOG_PATH="${FUXI_NOVA_LOG_PATH:-${FUXI_NOVA_LOG_DIR}/${FUXI_NOVA_LOG_NAME}}"

normalize_flag() {
    case "$1" in
        1|ON|on|true|TRUE|yes|YES) echo 1 ;;
        0|OFF|off|false|FALSE|no|NO) echo 0 ;;
        *) echo "$1" ;;
    esac
}

HBM_WORKSPACE="$(normalize_flag "${HBM_WORKSPACE}")"
FLASH_ATTENTION="$(normalize_flag "${FLASH_ATTENTION}")"
FLASH_QKV_PREPACK="$(normalize_flag "${FLASH_QKV_PREPACK}")"
FLASH_KV_CACHE="$(normalize_flag "${FLASH_KV_CACHE}")"
ATTENTION_CORE_DETAIL_TIMING="$(normalize_flag "${ATTENTION_CORE_DETAIL_TIMING}")"
PATCH_GEMM_KBLOCKED="$(normalize_flag "${PATCH_GEMM_KBLOCKED}")"
PATCH_IM2COL_PACK_FUSION="$(normalize_flag "${PATCH_IM2COL_PACK_FUSION}")"
FFN_FUSED="$(normalize_flag "${FFN_FUSED}")"
FFN_GATE_PACK="$(normalize_flag "${FFN_GATE_PACK}")"
FFN_WEIGHT_STAGE="$(normalize_flag "${FFN_WEIGHT_STAGE}")"
FFN_WEIGHT_PREFETCH="$(normalize_flag "${FFN_WEIGHT_PREFETCH}")"
FFN_WEIGHT_PREFETCH_ASYNC="$(normalize_flag "${FFN_WEIGHT_PREFETCH_ASYNC}")"
ATTENTION_WEIGHT_STAGE="$(normalize_flag "${ATTENTION_WEIGHT_STAGE}")"
MEMORY_REPORT="$(normalize_flag "${MEMORY_REPORT}")"
MEMORY_DETAIL="$(normalize_flag "${MEMORY_DETAIL}")"
PATCH_EMBED_DETAIL="$(normalize_flag "${PATCH_EMBED_DETAIL}")"

if [[ -z "${FUSED_FFN_GATE}" ]]; then
    if [[ "${FFN_FUSED}" == "1" ]]; then
        FUSED_FFN_GATE="poly5"
    else
        FUSED_FFN_GATE="fast_rational"
    fi
fi
if [[ -z "${FUSED_FFN_ZA}" ]]; then
    FUSED_FFN_ZA="4za_alt"
fi

mkdir -p "$(dirname "${LOG_PATH}")"

run_one_step() {
    cd "${PROJECT_DIR}"

    echo "FuxiNova one-step run"
    echo "project_dir=${PROJECT_DIR}"
    echo "build_dir=${FUXI_NOVA_BUILD_DIR}"
    echo "dida_input=${DIDA_INPUT}"
    echo "forcing=${FORCING}"
    echo "buffer_root=${BUFFER_ROOT}"
    echo "weight_root=${WEIGHT_ROOT}"
    echo "output=${OUTPUT}"
    echo "reference_output=${REFERENCE_OUTPUT} check=${CHECK} check_all_ranks=${CHECK_ALL_RANKS} progress=${PROGRESS}"
    echo "block_summary=${BLOCK_SUMMARY} block_detail=${BLOCK_DETAIL} patch_embed_detail=${PATCH_EMBED_DETAIL} print_affinity=${PRINT_AFFINITY} pin_workers=${PIN_WORKERS} pin_cpu_offset=${PIN_CPU_OFFSET} thread_timing=${THREAD_TIMING}"
    echo "repeat=${REPEAT} warmup=${WARMUP} threads=${THREADS} m_block=${M_BLOCK} ffn_tiled=${FFN_TILED} ffn_tile_rows=${FFN_TILE_ROWS} ffn_w2_tile_rows=${FFN_W2_TILE_ROWS} ffn_fused=${FFN_FUSED} ffn_fused_k_tile=${FFN_FUSED_K_TILE} small_op_sve=${SMALL_OP_SVE} ffn_residual2_fusion=${FFN_RESIDUAL2_FUSION} fused_ffn_gate=${FUSED_FFN_GATE} fused_ffn_za=${FUSED_FFN_ZA} ffn_gate_pack=${FFN_GATE_PACK} ffn_gate_impl=${FFN_GATE_IMPL} ffn_weight_stage=${FFN_WEIGHT_STAGE} ffn_weight_prefetch=${FFN_WEIGHT_PREFETCH} ffn_weight_prefetch_async=${FFN_WEIGHT_PREFETCH_ASYNC} attention_weight_stage=${ATTENTION_WEIGHT_STAGE} flash_attention=${FLASH_ATTENTION} flash_qkv_prepack=${FLASH_QKV_PREPACK} flash_kv_cache=${FLASH_KV_CACHE} flash_kv_tile=${FLASH_KV_TILE} attention_core_detail_timing=${ATTENTION_CORE_DETAIL_TIMING} attention_softmax_impl=${ATTENTION_SOFTMAX_IMPL} patch_gemm_kblocked=${PATCH_GEMM_KBLOCKED} patch_gemm_k_tile=${PATCH_GEMM_K_TILE} patch_im2col_pack_fusion=${PATCH_IM2COL_PACK_FUSION} patch_im2col_pack_group_blocks=${PATCH_IM2COL_PACK_GROUP_BLOCKS}"
    echo "hbm_workspace=${HBM_WORKSPACE} hbm_node=${HBM_NODE} hbm_node_base=${HBM_NODE_BASE} hbm_node_map=${HBM_NODE_MAP:-<none>} cpu_stride=${CPU_STRIDE} memory_report=${MEMORY_REPORT} memory_detail=${MEMORY_DETAIL}"
    echo "hour=${HOUR} doy=${DOY} step=${STEP}"
    echo "cpu_bind=${CPU_BIND} use_numactl=${USE_NUMACTL}"
    echo "log_path=${LOG_PATH}"
    date

    if [[ "${FUXI_NOVA_SKIP_BUILD:-0}" != "1" ]]; then
        local enable_numa_for_build="${FUXI_NOVA_ENABLE_NUMA:-OFF}"
        case "${HBM_WORKSPACE}" in
            1|ON|on|true|TRUE|yes|YES) enable_numa_for_build="ON" ;;
        esac
        local enable_flash_for_build="${FUXI_NOVA_ENABLE_FLASH_ATTENTION:-OFF}"
        case "${FLASH_ATTENTION}" in
            1|ON|on|true|TRUE|yes|YES) enable_flash_for_build="ON" ;;
        esac
        local enable_sve_for_build="${FUXI_NOVA_ENABLE_SVE:-OFF}"
        case "${ATTENTION_SOFTMAX_IMPL}" in
            *sve*|*SVE*) enable_sve_for_build="ON" ;;
        esac
        case "${FFN_GATE_IMPL}" in
            *sve*|*SVE*) enable_sve_for_build="ON" ;;
        esac
        case "${SMALL_OP_SVE}" in
            1|ON|on|true|TRUE|yes|YES) enable_sve_for_build="ON" ;;
        esac
        FUXI_NOVA_BUILD_APP=ON \
        FUXI_NOVA_BUILD_BENCH=OFF \
        FUXI_NOVA_ENABLE_MPI=OFF \
        FUXI_NOVA_ENABLE_NUMA="${enable_numa_for_build}" \
        FUXI_NOVA_ENABLE_FLASH_ATTENTION="${enable_flash_for_build}" \
        FUXI_NOVA_ENABLE_SVE="${enable_sve_for_build}" \
        FUXI_NOVA_FUSED_FFN_GATE="${FUSED_FFN_GATE}" \
        FUXI_NOVA_FUSED_FFN_ZA="${FUSED_FFN_ZA}" \
            "${PROJECT_DIR}/scripts/compile.sh" fuxi_nova_one_step
    fi

    local binary="${PROJECT_DIR}/${FUXI_NOVA_BUILD_DIR}/fuxi_nova_one_step"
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

    local -a args=(
        --dida-input "${DIDA_INPUT}"
        --forcing "${FORCING}"
        --buffer-root "${BUFFER_ROOT}"
        --weight-root "${WEIGHT_ROOT}"
        --output "${OUTPUT}"
        --reference-output "${REFERENCE_OUTPUT}"
        --check-reference "${CHECK}"
        --check-all-ranks "${CHECK_ALL_RANKS}"
        --progress "${PROGRESS}"
        --block-summary "${BLOCK_SUMMARY}"
        --block-detail "${BLOCK_DETAIL}"
        --patch-embed-detail "${PATCH_EMBED_DETAIL}"
        --print-affinity "${PRINT_AFFINITY}"
        --repeat "${REPEAT}"
        --warmup "${WARMUP}"
        --threads "${THREADS}"
        --m-block "${M_BLOCK}"
        --ffn-tiled "${FFN_TILED}"
        --ffn-tile-rows "${FFN_TILE_ROWS}"
        --ffn-w2-tile-rows "${FFN_W2_TILE_ROWS}"
        --ffn-fused "${FFN_FUSED}"
        --ffn-fused-k-tile "${FFN_FUSED_K_TILE}"
        --small-op-sve "${SMALL_OP_SVE}"
        --ffn-residual2-fusion "${FFN_RESIDUAL2_FUSION}"
        --ffn-gate-pack "${FFN_GATE_PACK}"
        --ffn-gate-impl "${FFN_GATE_IMPL}"
        --ffn-weight-stage "${FFN_WEIGHT_STAGE}"
        --ffn-weight-prefetch "${FFN_WEIGHT_PREFETCH}"
        --ffn-weight-prefetch-async "${FFN_WEIGHT_PREFETCH_ASYNC}"
        --attention-weight-stage "${ATTENTION_WEIGHT_STAGE}"
        --flash-attention "${FLASH_ATTENTION}"
        --flash-qkv-prepack "${FLASH_QKV_PREPACK}"
        --flash-kv-cache "${FLASH_KV_CACHE}"
        --flash-kv-tile "${FLASH_KV_TILE}"
        --attention-core-detail-timing "${ATTENTION_CORE_DETAIL_TIMING}"
        --attention-softmax-impl "${ATTENTION_SOFTMAX_IMPL}"
        --patch-gemm-kblocked "${PATCH_GEMM_KBLOCKED}"
        --patch-gemm-k-tile "${PATCH_GEMM_K_TILE}"
        --patch-im2col-pack-fusion "${PATCH_IM2COL_PACK_FUSION}"
        --patch-im2col-pack-group-blocks "${PATCH_IM2COL_PACK_GROUP_BLOCKS}"
        --hbm-workspace "${HBM_WORKSPACE}"
        --hbm-node "${HBM_NODE}"
        --hbm-node-base "${HBM_NODE_BASE}"
        --hbm-node-map "${HBM_NODE_MAP}"
        --cpu-stride "${CPU_STRIDE}"
        --memory-report "${MEMORY_REPORT}"
        --memory-detail "${MEMORY_DETAIL}"
        --hour "${HOUR}"
        --doy "${DOY}"
        --step "${STEP}"
    )

    echo "${run_prefix[*]:-} ${binary} ${args[*]}"
    export FUXI_NOVA_PIN_WORKERS="${PIN_WORKERS}"
    export FUXI_NOVA_PIN_CPU_OFFSET="${PIN_CPU_OFFSET}"
    export FUXI_NOVA_THREAD_TIMING="${THREAD_TIMING}"
    if ((${#run_prefix[@]} > 0)); then
        "${run_prefix[@]}" "${binary}" "${args[@]}"
    else
        "${binary}" "${args[@]}"
    fi
}

set +e
run_one_step 2>&1 | tee "${LOG_PATH}"
status=${PIPESTATUS[0]}
set -e
exit "${status}"
