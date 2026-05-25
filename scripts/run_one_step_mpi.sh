#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export FUXI_NOVA_BUILD_DIR="${FUXI_NOVA_BUILD_DIR:-build-one-step-mpi}"
export FUXI_NOVA_LOG_DIR="${FUXI_NOVA_LOG_DIR:-${PROJECT_DIR}/../logs_nova/one-step-mpi}"
export FUXI_NOVA_LOG_NAME="${FUXI_NOVA_LOG_NAME:-v1.log}"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_one_step_mpi.sh

Environment overrides:
  FUXI_NOVA_SKIP_BUILD=1       skip scripts/compile.sh
  FUXI_NOVA_MPI_NP             default: FUXI_NOVA_NUMA_LIST length
  FUXI_NOVA_RANKFILE           default: scripts/rankfile-nova
  FUXI_NOVA_RANK_NUMA_OFFSET   default: 0; rotate rank->NUMA mapping for diagnostics
  FUXI_NOVA_NUMA_LIST          default: 8-15; comma/range list, e.g. 1-3,5-7,9-11,13-15
  FUXI_NOVA_TOTAL_NUMA         default: 16
  FUXI_NOVA_THREADS            default: 36
  FUXI_NOVA_CPUS_PER_RANK      default: FUXI_NOVA_THREADS; rankfile CPU span
  FUXI_NOVA_DIDA_INPUT         default: data/fp32_input.bin
  FUXI_NOVA_FORCING            default: data/fp32_forcing.bin
  FUXI_NOVA_BUFFER_ROOT        default: model_buffers
  FUXI_NOVA_WEIGHT_ROOT        default: .
  FUXI_NOVA_OUTPUT             default: none; multi-rank appends .rankXXX
  FUXI_NOVA_REFERENCE_OUTPUT   default: dump/stage10_c/nova_dida_output_f32_DidaNCHW_1x70x1801x3600.bin
  FUXI_NOVA_CHECK              default: 0; use 1p script for final correctness
  FUXI_NOVA_CHECK_ALL_RANKS    default: 0
  FUXI_NOVA_PROGRESS           default: 1
  FUXI_NOVA_BLOCK_SUMMARY      default: 1
  FUXI_NOVA_BLOCK_DETAIL       default: 0
  FUXI_NOVA_PATCH_EMBED_DETAIL default: 0; Phase4B split Patch/Const Embed timing
  FUXI_NOVA_PRINT_AFFINITY     default: 1
  FUXI_NOVA_PIN_WORKERS        default: 1; pin persistent worker threads inside each rank affinity
  FUXI_NOVA_PIN_CPU_OFFSET     default: 0; offset inside rank affinity, e.g. 1 with 35 threads skips first CPU
  FUXI_NOVA_THREAD_TIMING      default: 0; print ThreadTeam per-thread aggregate diagnostics
  FUXI_NOVA_MPI_PASSIVE_WAIT   default: 1; post-iteration MPI wait uses sleep/poll instead of active Barrier
  FUXI_NOVA_MPI_POLL_US        default: 1000; sleep interval for passive MPI wait
  FUXI_NOVA_ENABLE_NUMA_DUPLICATION default: 1; run per-NUMA executable/shared-library copies
  FUXI_NOVA_USE_NUMA_ASSETS    default: FUXI_NOVA_ENABLE_NUMA_DUPLICATION
  FUXI_NOVA_PREPARE_NUMA_ASSETS=1 run scripts/duplicate_numa_assets.sh before launch
  FUXI_NOVA_NUMA_BINARY_ROOT   default: <build-dir>/noshared_libraries
  FUXI_NOVA_NUMA_ASSET_ROOT    default: <build-dir>/numa_assets
  FUXI_NOVA_DUP_MODE           default: copy
  FUXI_NOVA_DUP_COPY_LIBS      default: 0
  FUXI_NOVA_DUP_PATCHELF       default: 0
  FUXI_NOVA_DUP_INCLUDE_MPI_LIBS default: 0
  FUXI_NOVA_DUP_INCLUDE_SYSTEM_LIBS default: 0
  FUXI_NOVA_NUMA_CHDIR_ASSETS  default: 0; keep MPI_Init cwd at project root, pass asset dir by env
  FUXI_NOVA_CPU_STRIDE         default: 38
  FUXI_NOVA_NUMA_LAUNCH_DEBUG  default: 0; print ldd output before exec
  FUXI_NOVA_MPI_INIT_DEBUG     default: 1; print pre/post MPI_Init diagnostics
  OMP_PROC_BIND                default: close; kept aligned with FuxiCpp/HPC runtime environment
  OMP_PLACES                   default: cores
  OMP_DYNAMIC                  default: false
  OMP_MAX_ACTIVE_LEVELS        default: 1
  FUXI_NOVA_MPI_EXTRA_ARGS     optional extra mpirun args, e.g. "--mca pml ob1 --mca btl self,vader"
  FUXI_NOVA_REPEAT             default: 1
  FUXI_NOVA_WARMUP             default: 0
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
  FUXI_NOVA_HBM_NODE           default: -1; auto from each rank CPU affinity
  FUXI_NOVA_HBM_NODE_BASE      default: 16
  FUXI_NOVA_HBM_NODE_MAP       default: empty; cpu_numa:hbm_node overrides, e.g. 0:17,1:16
  FUXI_NOVA_MEMORY_REPORT      default: 1; print RSS and workspace accounting
  FUXI_NOVA_MEMORY_DETAIL      default: 0; print every workspace buffer
  FUXI_NOVA_HOUR               default: 0.0
  FUXI_NOVA_DOY                default: 0.7013698630136986
  FUXI_NOVA_STEP               default: 0.0
  FUXI_NOVA_LOG_PATH           optional full log path; overrides LOG_DIR/LOG_NAME
  FUXI_NOVA_LOG_DIR            default: <repo>/../logs_nova/one-step-mpi
  FUXI_NOVA_LOG_NAME           default: v1.log

The generated rankfile follows the known 920F layout:
  rank i -> physical CPU slot FUXI_NOVA_CPU_STRIDE*NUMA .. +FUXI_NOVA_CPUS_PER_RANK-1
If FUXI_NOVA_NUMA_LIST is set, rank i uses NUMA_LIST[(i+FUXI_NOVA_RANK_NUMA_OFFSET)%len].
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

NP="${FUXI_NOVA_MPI_NP:-}"
THREADS="${FUXI_NOVA_THREADS:-36}"
CPUS_PER_RANK="${FUXI_NOVA_CPUS_PER_RANK:-${THREADS}}"
RANKFILE="${FUXI_NOVA_RANKFILE:-${SCRIPT_DIR}/rankfile-nova}"
RANK_NUMA_OFFSET="${FUXI_NOVA_RANK_NUMA_OFFSET:-0}"
TOTAL_NUMA="${FUXI_NOVA_TOTAL_NUMA:-16}"
NUMA_LIST_RAW="${FUXI_NOVA_NUMA_LIST:-8-15}"
LOG_PATH="${FUXI_NOVA_LOG_PATH:-${FUXI_NOVA_LOG_DIR}/${FUXI_NOVA_LOG_NAME}}"

DIDA_INPUT="${FUXI_NOVA_DIDA_INPUT:-data/fp32_input.bin}"
FORCING="${FUXI_NOVA_FORCING:-data/fp32_forcing.bin}"
BUFFER_ROOT="${FUXI_NOVA_BUFFER_ROOT:-model_buffers}"
WEIGHT_ROOT="${FUXI_NOVA_WEIGHT_ROOT:-.}"
OUTPUT="${FUXI_NOVA_OUTPUT:-none}"
REFERENCE_OUTPUT="${FUXI_NOVA_REFERENCE_OUTPUT:-dump/stage10_c/nova_dida_output_f32_DidaNCHW_1x70x1801x3600.bin}"
CHECK="${FUXI_NOVA_CHECK:-0}"
CHECK_ALL_RANKS="${FUXI_NOVA_CHECK_ALL_RANKS:-0}"
PROGRESS="${FUXI_NOVA_PROGRESS:-1}"
BLOCK_SUMMARY="${FUXI_NOVA_BLOCK_SUMMARY:-1}"
BLOCK_DETAIL="${FUXI_NOVA_BLOCK_DETAIL:-0}"
PATCH_EMBED_DETAIL="${FUXI_NOVA_PATCH_EMBED_DETAIL:-0}"
PRINT_AFFINITY="${FUXI_NOVA_PRINT_AFFINITY:-1}"
PIN_WORKERS="${FUXI_NOVA_PIN_WORKERS:-1}"
PIN_CPU_OFFSET="${FUXI_NOVA_PIN_CPU_OFFSET:-0}"
THREAD_TIMING="${FUXI_NOVA_THREAD_TIMING:-0}"
MPI_PASSIVE_WAIT="${FUXI_NOVA_MPI_PASSIVE_WAIT:-1}"
MPI_POLL_US="${FUXI_NOVA_MPI_POLL_US:-1000}"
ENABLE_NUMA_DUPLICATION="${FUXI_NOVA_ENABLE_NUMA_DUPLICATION:-1}"
USE_NUMA_ASSETS="${FUXI_NOVA_USE_NUMA_ASSETS:-${ENABLE_NUMA_DUPLICATION}}"
PREPARE_NUMA_ASSETS="${FUXI_NOVA_PREPARE_NUMA_ASSETS:-0}"
NUMA_BINARY_ROOT="${FUXI_NOVA_NUMA_BINARY_ROOT:-${PROJECT_DIR}/${FUXI_NOVA_BUILD_DIR}/noshared_libraries}"
NUMA_ASSET_ROOT="${FUXI_NOVA_NUMA_ASSET_ROOT:-${PROJECT_DIR}/${FUXI_NOVA_BUILD_DIR}/numa_assets}"
DUP_MODE="${FUXI_NOVA_DUP_MODE:-copy}"
CPU_STRIDE="${FUXI_NOVA_CPU_STRIDE:-38}"
NUMA_LAUNCH_DEBUG="${FUXI_NOVA_NUMA_LAUNCH_DEBUG:-0}"
NUMA_CHDIR_ASSETS="${FUXI_NOVA_NUMA_CHDIR_ASSETS:-0}"
MPI_INIT_DEBUG="${FUXI_NOVA_MPI_INIT_DEBUG:-1}"
MPI_EXTRA_ARGS_STRING="${FUXI_NOVA_MPI_EXTRA_ARGS:-}"
REPEAT="${FUXI_NOVA_REPEAT:-1}"
WARMUP="${FUXI_NOVA_WARMUP:-0}"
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
MEMORY_REPORT="${FUXI_NOVA_MEMORY_REPORT:-1}"
MEMORY_DETAIL="${FUXI_NOVA_MEMORY_DETAIL:-0}"
HOUR="${FUXI_NOVA_HOUR:-0.0}"
DOY="${FUXI_NOVA_DOY:-0.7013698630136986}"
STEP="${FUXI_NOVA_STEP:-0.0}"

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

declare -a NUMA_LIST=()
NUMA_LIST_DISPLAY="<contiguous>"

add_numa_to_list() {
    local numa="$1"
    if ((numa < 0 || numa >= TOTAL_NUMA)); then
        echo "invalid NUMA id ${numa}; expected 0..$((TOTAL_NUMA - 1))" >&2
        exit 2
    fi
    local existing
    if ((${#NUMA_LIST[@]} > 0)); then
        for existing in "${NUMA_LIST[@]}"; do
            if [[ "${existing}" == "${numa}" ]]; then
                echo "duplicate NUMA id in FUXI_NOVA_NUMA_LIST: ${numa}" >&2
                exit 2
            fi
        done
    fi
    NUMA_LIST+=("${numa}")
}

parse_numa_list() {
    local raw="${1// /}"
    if [[ -z "${raw}" ]]; then
        return
    fi

    local -a tokens=()
    local token
    IFS=',' read -r -a tokens <<< "${raw}"
    for token in "${tokens[@]}"; do
        if [[ -z "${token}" ]]; then
            echo "empty token in FUXI_NOVA_NUMA_LIST=${1}" >&2
            exit 2
        fi
        if [[ "${token}" =~ ^([0-9]+)-([0-9]+)$ ]]; then
            local start="${BASH_REMATCH[1]}"
            local end="${BASH_REMATCH[2]}"
            if ((start > end)); then
                echo "invalid descending range in FUXI_NOVA_NUMA_LIST: ${token}" >&2
                exit 2
            fi
            local numa
            for ((numa = start; numa <= end; ++numa)); do
                add_numa_to_list "${numa}"
            done
        elif [[ "${token}" =~ ^[0-9]+$ ]]; then
            add_numa_to_list "${token}"
        else
            echo "invalid token in FUXI_NOVA_NUMA_LIST: ${token}" >&2
            exit 2
        fi
    done
}

parse_numa_list "${NUMA_LIST_RAW}"
if ((${#NUMA_LIST[@]} > 0)); then
    NUMA_LIST_DISPLAY="$(IFS=,; echo "${NUMA_LIST[*]}")"
    if [[ -z "${NP}" ]]; then
        NP="${#NUMA_LIST[@]}"
    elif ! [[ "${NP}" =~ ^[0-9]+$ ]]; then
        echo "invalid FUXI_NOVA_MPI_NP: ${NP}" >&2
        exit 2
    elif ((NP > ${#NUMA_LIST[@]})); then
        echo "FUXI_NOVA_MPI_NP=${NP} exceeds FUXI_NOVA_NUMA_LIST length=${#NUMA_LIST[@]}" >&2
        echo "reduce FUXI_NOVA_MPI_NP or extend FUXI_NOVA_NUMA_LIST to avoid NUMA reuse" >&2
        exit 2
    fi
fi
NP="${NP:-16}"
if ! [[ "${NP}" =~ ^[0-9]+$ ]] || ((NP <= 0)); then
    echo "invalid FUXI_NOVA_MPI_NP: ${NP}" >&2
    exit 2
fi

numa_for_rank() {
    local rank="$1"
    if ((${#NUMA_LIST[@]} > 0)); then
        local count="${#NUMA_LIST[@]}"
        local index=$(((rank + RANK_NUMA_OFFSET) % count))
        if ((index < 0)); then
            index=$((index + count))
        fi
        echo "${NUMA_LIST[${index}]}"
        return
    fi

    local numa=$(((rank + RANK_NUMA_OFFSET) % TOTAL_NUMA))
    if ((numa < 0)); then
        numa=$((numa + TOTAL_NUMA))
    fi
    echo "${numa}"
}

case "${ENABLE_NUMA_DUPLICATION}" in
    ON|on|true|TRUE|yes|YES) ENABLE_NUMA_DUPLICATION=1 ;;
esac
case "${USE_NUMA_ASSETS}" in
    ON|on|true|TRUE|yes|YES) USE_NUMA_ASSETS=1 ;;
esac
case "${PREPARE_NUMA_ASSETS}" in
    ON|on|true|TRUE|yes|YES) PREPARE_NUMA_ASSETS=1 ;;
esac

mkdir -p "$(dirname "${LOG_PATH}")"

write_rankfile() {
    local host
    host="$(hostname)"
    : > "${RANKFILE}"
    local slot_span=$((CPUS_PER_RANK - 1))
    local i
    for i in $(seq 0 $((NP - 1))); do
        local numa
        numa="$(numa_for_rank "${i}")"
        local start=$((numa * CPU_STRIDE))
        local end=$((start + slot_span))
        echo "rank ${i}=${host} slot=${start}-${end}" >> "${RANKFILE}"
    done
}

run_one_step_mpi() {
    cd "${PROJECT_DIR}"

    echo "FuxiNova one-step MPI run"
    echo "project_dir=${PROJECT_DIR}"
    echo "build_dir=${FUXI_NOVA_BUILD_DIR}"
    echo "np=${NP} threads=${THREADS} cpus_per_rank=${CPUS_PER_RANK} rankfile=${RANKFILE} rank_numa_offset=${RANK_NUMA_OFFSET} numa_list=${NUMA_LIST_DISPLAY} total_numa=${TOTAL_NUMA}"
    echo "dida_input=${DIDA_INPUT}"
    echo "forcing=${FORCING}"
    echo "buffer_root=${BUFFER_ROOT}"
    echo "weight_root=${WEIGHT_ROOT}"
    echo "output=${OUTPUT}"
    echo "reference_output=${REFERENCE_OUTPUT} check=${CHECK} check_all_ranks=${CHECK_ALL_RANKS} progress=${PROGRESS}"
    echo "block_summary=${BLOCK_SUMMARY} block_detail=${BLOCK_DETAIL} patch_embed_detail=${PATCH_EMBED_DETAIL} print_affinity=${PRINT_AFFINITY} pin_workers=${PIN_WORKERS} pin_cpu_offset=${PIN_CPU_OFFSET} thread_timing=${THREAD_TIMING}"
    echo "mpi_passive_wait=${MPI_PASSIVE_WAIT} mpi_poll_us=${MPI_POLL_US}"
    echo "numa_duplication=${ENABLE_NUMA_DUPLICATION} use_numa_assets=${USE_NUMA_ASSETS} prepare_numa_assets=${PREPARE_NUMA_ASSETS}"
    echo "numa_binary_root=${NUMA_BINARY_ROOT}"
    echo "numa_asset_root=${NUMA_ASSET_ROOT} dup_mode=${DUP_MODE} cpu_stride=${CPU_STRIDE} launch_debug=${NUMA_LAUNCH_DEBUG} chdir_assets=${NUMA_CHDIR_ASSETS}"
    echo "dup_copy_libs=${FUXI_NOVA_DUP_COPY_LIBS:-0} dup_patchelf=${FUXI_NOVA_DUP_PATCHELF:-0} dup_include_mpi_libs=${FUXI_NOVA_DUP_INCLUDE_MPI_LIBS:-0} dup_include_system_libs=${FUXI_NOVA_DUP_INCLUDE_SYSTEM_LIBS:-0}"
    echo "mpi_init_debug=${MPI_INIT_DEBUG}"
    echo "omp_proc_bind=${OMP_PROC_BIND:-close} omp_places=${OMP_PLACES:-cores} omp_dynamic=${OMP_DYNAMIC:-false} omp_max_active_levels=${OMP_MAX_ACTIVE_LEVELS:-1}"
    echo "mpi_extra_args=${MPI_EXTRA_ARGS_STRING:-<none>}"
    echo "repeat=${REPEAT} warmup=${WARMUP} m_block=${M_BLOCK} ffn_tiled=${FFN_TILED} ffn_tile_rows=${FFN_TILE_ROWS} ffn_w2_tile_rows=${FFN_W2_TILE_ROWS} ffn_fused=${FFN_FUSED} ffn_fused_k_tile=${FFN_FUSED_K_TILE} small_op_sve=${SMALL_OP_SVE} ffn_residual2_fusion=${FFN_RESIDUAL2_FUSION} fused_ffn_gate=${FUSED_FFN_GATE} fused_ffn_za=${FUSED_FFN_ZA} ffn_gate_pack=${FFN_GATE_PACK} ffn_gate_impl=${FFN_GATE_IMPL} ffn_weight_stage=${FFN_WEIGHT_STAGE} ffn_weight_prefetch=${FFN_WEIGHT_PREFETCH} ffn_weight_prefetch_async=${FFN_WEIGHT_PREFETCH_ASYNC} attention_weight_stage=${ATTENTION_WEIGHT_STAGE} flash_attention=${FLASH_ATTENTION} flash_qkv_prepack=${FLASH_QKV_PREPACK} flash_kv_cache=${FLASH_KV_CACHE} flash_kv_tile=${FLASH_KV_TILE} attention_core_detail_timing=${ATTENTION_CORE_DETAIL_TIMING} attention_softmax_impl=${ATTENTION_SOFTMAX_IMPL} patch_gemm_kblocked=${PATCH_GEMM_KBLOCKED} patch_gemm_k_tile=${PATCH_GEMM_K_TILE} patch_im2col_pack_fusion=${PATCH_IM2COL_PACK_FUSION} patch_im2col_pack_group_blocks=${PATCH_IM2COL_PACK_GROUP_BLOCKS}"
    echo "hbm_workspace=${HBM_WORKSPACE} hbm_node=${HBM_NODE} hbm_node_base=${HBM_NODE_BASE} hbm_node_map=${HBM_NODE_MAP:-<none>} cpu_stride=${CPU_STRIDE} memory_report=${MEMORY_REPORT} memory_detail=${MEMORY_DETAIL}"
    echo "hour=${HOUR} doy=${DOY} step=${STEP}"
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
        FUXI_NOVA_ENABLE_MPI=ON \
        FUXI_NOVA_USE_MPI_CXX=1 \
        FUXI_NOVA_ENABLE_NUMA="${enable_numa_for_build}" \
        FUXI_NOVA_ENABLE_FLASH_ATTENTION="${enable_flash_for_build}" \
        FUXI_NOVA_ENABLE_SVE="${enable_sve_for_build}" \
        FUXI_NOVA_FUSED_FFN_GATE="${FUSED_FFN_GATE}" \
        FUXI_NOVA_FUSED_FFN_ZA="${FUSED_FFN_ZA}" \
        FUXI_NOVA_ENABLE_NUMA_DUPLICATION="${ENABLE_NUMA_DUPLICATION}" \
        FUXI_NOVA_NUMA_BINARY_ROOT="${NUMA_BINARY_ROOT}" \
        FUXI_NOVA_TOTAL_NUMA="${TOTAL_NUMA}" \
        FUXI_NOVA_DUP_MODE="${DUP_MODE}" \
        FUXI_NOVA_DUP_COPY_LIBS="${FUXI_NOVA_DUP_COPY_LIBS:-0}" \
        FUXI_NOVA_DUP_PATCHELF="${FUXI_NOVA_DUP_PATCHELF:-0}" \
        FUXI_NOVA_DUP_INCLUDE_MPI_LIBS="${FUXI_NOVA_DUP_INCLUDE_MPI_LIBS:-0}" \
        FUXI_NOVA_DUP_INCLUDE_SYSTEM_LIBS="${FUXI_NOVA_DUP_INCLUDE_SYSTEM_LIBS:-0}" \
            "${PROJECT_DIR}/scripts/compile.sh" fuxi_nova_one_step
    fi

    if [[ "${PREPARE_NUMA_ASSETS}" == "1" ]]; then
        FUXI_NOVA_NUMA_ASSET_ROOT="${NUMA_ASSET_ROOT}" \
        FUXI_NOVA_TOTAL_NUMA="${TOTAL_NUMA}" \
        FUXI_NOVA_DUP_MODE="${DUP_MODE}" \
            "${PROJECT_DIR}/scripts/duplicate_numa_assets.sh"
    fi

    local binary="${PROJECT_DIR}/${FUXI_NOVA_BUILD_DIR}/fuxi_nova_one_step"
    if [[ "${ENABLE_NUMA_DUPLICATION}" == "1" || "${ENABLE_NUMA_DUPLICATION}" == "ON" ]]; then
        binary="${PROJECT_DIR}/scripts/fuxi-nova-numa-launch.sh"
    fi
    if [[ ! -x "${binary}" ]]; then
        echo "missing executable: ${binary}" >&2
        return 1
    fi
    if [[ "${ENABLE_NUMA_DUPLICATION}" == "1" || "${ENABLE_NUMA_DUPLICATION}" == "ON" ]]; then
        local i
        for i in $(seq 0 $((NP - 1))); do
            local numa
            numa="$(numa_for_rank "${i}")"
            local numa_binary="${NUMA_BINARY_ROOT}/numa_${numa}/fuxi_nova_one_step"
            if [[ ! -x "${numa_binary}" ]]; then
                echo "missing NUMA duplicated binary for rank ${i} numa ${numa}: ${numa_binary}" >&2
                echo "rerun without FUXI_NOVA_SKIP_BUILD=1 or run scripts/duplicate_numa_binary.sh manually" >&2
                return 1
            fi
            if [[ "${USE_NUMA_ASSETS}" == "1" && ! -d "${NUMA_ASSET_ROOT}/numa_${numa}" ]]; then
                echo "missing NUMA duplicated assets for rank ${i} numa ${numa}: ${NUMA_ASSET_ROOT}/numa_${numa}" >&2
                echo "run: FUXI_NOVA_DUP_MODE=${DUP_MODE} FUXI_NOVA_NUMA_ASSET_ROOT=${NUMA_ASSET_ROOT} scripts/duplicate_numa_assets.sh" >&2
                return 1
            fi
        done
    fi

    write_rankfile
    echo "Generated rankfile:"
    cat "${RANKFILE}"

    export OMP_NUM_THREADS="${THREADS}"
    export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-active}"
    export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
    export OMP_PLACES="${OMP_PLACES:-cores}"
    export OMP_DYNAMIC="${OMP_DYNAMIC:-false}"
    export OMP_MAX_ACTIVE_LEVELS="${OMP_MAX_ACTIVE_LEVELS:-1}"
    export OMP_SCHEDULE="${OMP_SCHEDULE:-static}"
    export FUXI_NOVA_PIN_WORKERS="${PIN_WORKERS}"
    export FUXI_NOVA_PIN_CPU_OFFSET="${PIN_CPU_OFFSET}"
    export FUXI_NOVA_THREAD_TIMING="${THREAD_TIMING}"
    export FUXI_NOVA_MPI_PASSIVE_WAIT="${MPI_PASSIVE_WAIT}"
    export FUXI_NOVA_MPI_POLL_US="${MPI_POLL_US}"
    export FUXI_NOVA_PROJECT_DIR="${PROJECT_DIR}"
    export FUXI_NOVA_NUMA_BINARY_ROOT="${NUMA_BINARY_ROOT}"
    export FUXI_NOVA_NUMA_ASSET_ROOT="${NUMA_ASSET_ROOT}"
    export FUXI_NOVA_USE_NUMA_ASSETS="${USE_NUMA_ASSETS}"
    export FUXI_NOVA_BINARY_NAME="fuxi_nova_one_step"
    export FUXI_NOVA_CPU_STRIDE="${CPU_STRIDE}"
    export FUXI_NOVA_NUMA_LAUNCH_DEBUG="${NUMA_LAUNCH_DEBUG}"
    export FUXI_NOVA_NUMA_CHDIR_ASSETS="${NUMA_CHDIR_ASSETS}"
    export FUXI_NOVA_MPI_INIT_DEBUG="${MPI_INIT_DEBUG}"

    local -a mpi_extra_args=()
    if [[ -n "${MPI_EXTRA_ARGS_STRING}" ]]; then
        read -r -a mpi_extra_args <<< "${MPI_EXTRA_ARGS_STRING}"
    fi

    mpirun \
        "${mpi_extra_args[@]}" \
        --mca rmaps_rank_file_physical true \
        --rankfile "${RANKFILE}" \
        -x OMP_NUM_THREADS \
        -x OMP_WAIT_POLICY \
        -x OMP_PROC_BIND \
        -x OMP_PLACES \
        -x OMP_DYNAMIC \
        -x OMP_MAX_ACTIVE_LEVELS \
        -x OMP_SCHEDULE \
        -x FUXI_NOVA_PIN_WORKERS \
        -x FUXI_NOVA_PIN_CPU_OFFSET \
        -x FUXI_NOVA_THREAD_TIMING \
        -x FUXI_NOVA_MPI_PASSIVE_WAIT \
        -x FUXI_NOVA_MPI_POLL_US \
        -x FUXI_NOVA_PROJECT_DIR \
        -x FUXI_NOVA_NUMA_BINARY_ROOT \
        -x FUXI_NOVA_NUMA_ASSET_ROOT \
        -x FUXI_NOVA_USE_NUMA_ASSETS \
        -x FUXI_NOVA_BINARY_NAME \
        -x FUXI_NOVA_CPU_STRIDE \
        -x FUXI_NOVA_NUMA_LAUNCH_DEBUG \
        -x FUXI_NOVA_NUMA_CHDIR_ASSETS \
        -x FUXI_NOVA_MPI_INIT_DEBUG \
        -np "${NP}" \
        "${binary}" \
        --dida-input "${DIDA_INPUT}" \
        --forcing "${FORCING}" \
        --buffer-root "${BUFFER_ROOT}" \
        --weight-root "${WEIGHT_ROOT}" \
        --output "${OUTPUT}" \
        --reference-output "${REFERENCE_OUTPUT}" \
        --check-reference "${CHECK}" \
        --check-all-ranks "${CHECK_ALL_RANKS}" \
        --progress "${PROGRESS}" \
        --block-summary "${BLOCK_SUMMARY}" \
        --block-detail "${BLOCK_DETAIL}" \
        --patch-embed-detail "${PATCH_EMBED_DETAIL}" \
        --print-affinity "${PRINT_AFFINITY}" \
        --repeat "${REPEAT}" \
        --warmup "${WARMUP}" \
        --threads "${THREADS}" \
        --m-block "${M_BLOCK}" \
        --ffn-tiled "${FFN_TILED}" \
        --ffn-tile-rows "${FFN_TILE_ROWS}" \
        --ffn-w2-tile-rows "${FFN_W2_TILE_ROWS}" \
        --ffn-fused "${FFN_FUSED}" \
        --ffn-fused-k-tile "${FFN_FUSED_K_TILE}" \
        --small-op-sve "${SMALL_OP_SVE}" \
        --ffn-residual2-fusion "${FFN_RESIDUAL2_FUSION}" \
        --ffn-gate-pack "${FFN_GATE_PACK}" \
        --ffn-gate-impl "${FFN_GATE_IMPL}" \
        --ffn-weight-stage "${FFN_WEIGHT_STAGE}" \
        --ffn-weight-prefetch "${FFN_WEIGHT_PREFETCH}" \
        --ffn-weight-prefetch-async "${FFN_WEIGHT_PREFETCH_ASYNC}" \
        --attention-weight-stage "${ATTENTION_WEIGHT_STAGE}" \
        --flash-attention "${FLASH_ATTENTION}" \
        --flash-qkv-prepack "${FLASH_QKV_PREPACK}" \
        --flash-kv-cache "${FLASH_KV_CACHE}" \
        --flash-kv-tile "${FLASH_KV_TILE}" \
        --attention-core-detail-timing "${ATTENTION_CORE_DETAIL_TIMING}" \
        --attention-softmax-impl "${ATTENTION_SOFTMAX_IMPL}" \
        --patch-gemm-kblocked "${PATCH_GEMM_KBLOCKED}" \
        --patch-gemm-k-tile "${PATCH_GEMM_K_TILE}" \
        --patch-im2col-pack-fusion "${PATCH_IM2COL_PACK_FUSION}" \
        --patch-im2col-pack-group-blocks "${PATCH_IM2COL_PACK_GROUP_BLOCKS}" \
        --hbm-workspace "${HBM_WORKSPACE}" \
        --hbm-node "${HBM_NODE}" \
        --hbm-node-base "${HBM_NODE_BASE}" \
        --hbm-node-map "${HBM_NODE_MAP}" \
        --cpu-stride "${CPU_STRIDE}" \
        --memory-report "${MEMORY_REPORT}" \
        --memory-detail "${MEMORY_DETAIL}" \
        --hour "${HOUR}" \
        --doy "${DOY}" \
        --step "${STEP}"
}

set +e
run_one_step_mpi 2>&1 | tee "${LOG_PATH}"
status=${PIPESTATUS[0]}
set -e
exit "${status}"
