#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  scripts/compile.sh [target ...]

Default target:
  fuxi_nova_one_step

Common examples:
  scripts/compile.sh
  scripts/compile.sh attention_dump_flow_bench
  scripts/compile.sh block_dump_flow_bench ffn_dump_flow_bench
  FUXI_NOVA_TARGETS=all scripts/compile.sh

Environment overrides:
  FUXI_NOVA_BUILD_DIR              default: build-one-step
  FUXI_NOVA_BUILD_TYPE             default: Release
  FUXI_NOVA_TARGETS                default: fuxi_nova_one_step
  FUXI_NOVA_CXX_COMPILER           default: auto-detect HPCKit g++
  FUXI_NOVA_USE_MPI_CXX=1          use mpicxx instead of auto-detected HPCKit g++
  FUXI_NOVA_BUILD_APP              default: ON
  FUXI_NOVA_BUILD_BENCH            default: ON
  FUXI_NOVA_ENABLE_SME             default: ON
  FUXI_NOVA_ENABLE_MPI             default: OFF
  FUXI_NOVA_ENABLE_SVE             default: OFF
  FUXI_NOVA_ENABLE_KBLAS           default: OFF
  FUXI_NOVA_ENABLE_NUMA            default: OFF
  FUXI_NOVA_ENABLE_FAST_SILU       default: OFF
  FUXI_NOVA_ENABLE_FLASH_ATTENTION default: OFF; build optional Phase2D FlashAttention core
  FUXI_NOVA_ENABLE_NUMA_DUPLICATION=1 duplicate executable and shared-library deps after build
  FUXI_NOVA_NUMA_BINARY_ROOT       default: <build-dir>/noshared_libraries
  FUXI_NOVA_TOTAL_NUMA             default: 16
  FUXI_NOVA_DUP_MODE               default: copy; for NUMA duplication
  FUXI_NOVA_DUP_COPY_LIBS          default: 0
  FUXI_NOVA_DUP_PATCHELF           default: 0
  FUXI_NOVA_DUP_INCLUDE_MPI_LIBS   default: 0
  FUXI_NOVA_DUP_INCLUDE_SYSTEM_LIBS default: 0
  FUXI_NOVA_SME_MARCH              default: armv9-a+sme
  FUXI_NOVA_SVE_MARCH              default: armv8.6-a+sve+bf16
  FUXI_NOVA_FUSED_FFN_GATE         default: fast_rational; fast_rational|poly5
  FUXI_NOVA_FUSED_FFN_ZA           default: 4za_alt; 4za_alt|2za_pair
  FUXI_NOVA_CMAKE_EXTRA_ARGS       appended to cmake configure command
  FUXI_NOVA_CLEAN=1                remove build dir before configure

Notes:
  - NUMA binary duplication is opt-in via FUXI_NOVA_ENABLE_NUMA_DUPLICATION=1.
  - Current Nova 1p bench path does not need KBLAS, MPI, OpenMP bench workers, or NUMA/HBM.
  - For future 16p/MPI tests, prefer enabling MPI explicitly via FUXI_NOVA_USE_MPI_CXX=1
    after confirming mpicxx accepts the SME march flag.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

BUILD_DIR="${FUXI_NOVA_BUILD_DIR:-build-one-step}"
BUILD_TYPE="${FUXI_NOVA_BUILD_TYPE:-Release}"
BUILD_APP="${FUXI_NOVA_BUILD_APP:-ON}"
BUILD_BENCH="${FUXI_NOVA_BUILD_BENCH:-ON}"
ENABLE_SME="${FUXI_NOVA_ENABLE_SME:-ON}"
ENABLE_MPI="${FUXI_NOVA_ENABLE_MPI:-OFF}"
ENABLE_SVE="${FUXI_NOVA_ENABLE_SVE:-OFF}"
ENABLE_KBLAS="${FUXI_NOVA_ENABLE_KBLAS:-OFF}"
ENABLE_NUMA="${FUXI_NOVA_ENABLE_NUMA:-OFF}"
ENABLE_FAST_SILU="${FUXI_NOVA_ENABLE_FAST_SILU:-OFF}"
ENABLE_FLASH_ATTENTION="${FUXI_NOVA_ENABLE_FLASH_ATTENTION:-OFF}"
ENABLE_NUMA_DUPLICATION="${FUXI_NOVA_ENABLE_NUMA_DUPLICATION:-0}"
SME_MARCH="${FUXI_NOVA_SME_MARCH:-armv9-a+sme}"
SVE_MARCH="${FUXI_NOVA_SVE_MARCH:-armv8.6-a+sve+bf16}"
FUSED_FFN_GATE="${FUXI_NOVA_FUSED_FFN_GATE:-fast_rational}"
FUSED_FFN_ZA="${FUXI_NOVA_FUSED_FFN_ZA:-4za_alt}"

detect_hpckit_gxx() {
    local candidates=(
        "/root/HPCKit/25.2.0/compiler/gcc/bin/g++"
        "/root/HPCKit/25.2.1/compiler/gcc/bin/g++"
        "/work_ssd/software/HPCKit/25.2.1/compiler/gcc/bin/g++"
        "/work_ssd/software/HPCKit/25.2.0/compiler/gcc/bin/g++"
    )
    local path
    for path in "${candidates[@]}"; do
        if [[ -x "${path}" ]]; then
            echo "${path}"
            return 0
        fi
    done
    return 1
}

detect_mpicxx() {
    local candidates=(
        "/root/HPCKit/25.2.0/hmpi/gcc/release/hmpi/bin/mpicxx"
        "/root/HPCKit/25.2.1/hmpi/gcc/release/hmpi/bin/mpicxx"
        "/work_ssd/software/HPCKit/25.2.1/hmpi/gcc/release/hmpi/bin/mpicxx"
        "/work_ssd/software/HPCKit/25.2.0/hmpi/gcc/release/hmpi/bin/mpicxx"
    )
    local path
    for path in "${candidates[@]}"; do
        if [[ -x "${path}" ]]; then
            echo "${path}"
            return 0
        fi
    done
    command -v mpicxx 2>/dev/null || return 1
}

build_jobs() {
    if command -v nproc >/dev/null 2>&1; then
        nproc
        return 0
    fi
    getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1
}

if [[ -n "${FUXI_NOVA_CXX_COMPILER:-}" ]]; then
    CXX_COMPILER="${FUXI_NOVA_CXX_COMPILER}"
elif [[ "${FUXI_NOVA_USE_MPI_CXX:-0}" == "1" ]]; then
    CXX_COMPILER="$(detect_mpicxx)"
elif CXX_COMPILER="$(detect_hpckit_gxx)"; then
    :
else
    CXX_COMPILER="${CXX:-g++}"
fi

if [[ "${ENABLE_SME}" == "ON" ]]; then
    if ! "${CXX_COMPILER}" -march="${SME_MARCH}" -x c++ -E - < /dev/null > /dev/null; then
        cat >&2 <<EOF
error: selected C++ compiler does not accept -march=${SME_MARCH}
compiler: ${CXX_COMPILER}

Fix suggestions:
  1. source the HPCKit environment again, then rerun this script.
  2. set FUXI_NOVA_CXX_COMPILER=/path/to/HPCKit/compiler/gcc/bin/g++
  3. if using MPI later, set FUXI_NOVA_USE_MPI_CXX=1 only after mpicxx passes:
       mpicxx -march=${SME_MARCH} -x c++ -E - < /dev/null >/dev/null
EOF
        exit 1
    fi
fi

if [[ "${ENABLE_SVE}" == "ON" ]]; then
    if ! "${CXX_COMPILER}" -march="${SVE_MARCH}" -x c++ -E - < /dev/null > /dev/null; then
        cat >&2 <<EOF
error: selected C++ compiler does not accept -march=${SVE_MARCH}
compiler: ${CXX_COMPILER}

Fix suggestions:
  1. source the HPCKit environment again, then rerun this script.
  2. set FUXI_NOVA_CXX_COMPILER=/path/to/HPCKit/compiler/gcc/bin/g++
  3. if using MPI, set FUXI_NOVA_USE_MPI_CXX=1 only after mpicxx passes:
       mpicxx -march=${SVE_MARCH} -x c++ -E - < /dev/null >/dev/null
EOF
        exit 1
    fi
fi

if [[ "$#" -gt 0 ]]; then
    TARGETS=("$@")
elif [[ -n "${FUXI_NOVA_TARGETS:-}" ]]; then
    read -r -a TARGETS <<< "${FUXI_NOVA_TARGETS}"
else
    TARGETS=("fuxi_nova_one_step")
fi

BUILD_PATH="${PROJECT_DIR}/${BUILD_DIR}"
if [[ "${FUXI_NOVA_CLEAN:-0}" == "1" ]]; then
    rm -rf "${BUILD_PATH}"
fi
mkdir -p "${BUILD_PATH}"

echo "project_dir=${PROJECT_DIR}"
echo "build_dir=${BUILD_PATH}"
echo "compiler=${CXX_COMPILER}"
echo "targets=${TARGETS[*]}"
echo "options: APP=${BUILD_APP} BENCH=${BUILD_BENCH} SME=${ENABLE_SME} MPI=${ENABLE_MPI} SVE=${ENABLE_SVE} KBLAS=${ENABLE_KBLAS} NUMA=${ENABLE_NUMA} FAST_SILU=${ENABLE_FAST_SILU} FLASH_ATTENTION=${ENABLE_FLASH_ATTENTION} NUMA_DUP=${ENABLE_NUMA_DUPLICATION} FUSED_FFN_GATE=${FUSED_FFN_GATE} FUSED_FFN_ZA=${FUSED_FFN_ZA}"

cmake -S "${PROJECT_DIR}" -B "${BUILD_PATH}" \
    -DCMAKE_CXX_COMPILER="${CXX_COMPILER}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DFUXI_NOVA_BUILD_APP="${BUILD_APP}" \
    -DFUXI_NOVA_BUILD_BENCH="${BUILD_BENCH}" \
    -DFUXI_NOVA_BUILD_SMOKE=OFF \
    -DFUXI_NOVA_ENABLE_SME="${ENABLE_SME}" \
    -DFUXI_NOVA_ENABLE_MPI="${ENABLE_MPI}" \
    -DFUXI_NOVA_ENABLE_SVE="${ENABLE_SVE}" \
    -DFUXI_NOVA_ENABLE_KBLAS="${ENABLE_KBLAS}" \
    -DFUXI_NOVA_ENABLE_NUMA="${ENABLE_NUMA}" \
    -DFUXI_NOVA_ENABLE_FAST_SILU="${ENABLE_FAST_SILU}" \
    -DFUXI_NOVA_ENABLE_FLASH_ATTENTION="${ENABLE_FLASH_ATTENTION}" \
    -DFUXI_NOVA_ENABLE_OPENMP_BENCH=OFF \
    -DFUXI_NOVA_ENABLE_SME_OPENMP_KERNELS=OFF \
    -DFUXI_NOVA_SME_MARCH="${SME_MARCH}" \
    -DFUXI_NOVA_SVE_MARCH="${SVE_MARCH}" \
    -DFUXI_NOVA_FUSED_FFN_GATE="${FUSED_FFN_GATE}" \
    -DFUXI_NOVA_FUSED_FFN_ZA="${FUSED_FFN_ZA}" \
    ${FUXI_NOVA_CMAKE_EXTRA_ARGS:-}

if [[ "${TARGETS[0]}" == "all" ]]; then
    cmake --build "${BUILD_PATH}" -j "$(build_jobs)"
else
    for target in "${TARGETS[@]}"; do
        cmake --build "${BUILD_PATH}" --target "${target}" -j "$(build_jobs)"
    done
fi

if [[ "${ENABLE_NUMA_DUPLICATION}" == "1" || "${ENABLE_NUMA_DUPLICATION}" == "ON" ]]; then
    NUMA_BINARY_ROOT="${FUXI_NOVA_NUMA_BINARY_ROOT:-${BUILD_PATH}/noshared_libraries}"
    echo "NUMA duplication begin: root=${NUMA_BINARY_ROOT}"
    for target in "${TARGETS[@]}"; do
        if [[ "${target}" == "all" ]]; then
            continue
        fi
        binary_path="${BUILD_PATH}/${target}"
        if [[ -x "${binary_path}" ]]; then
            FUXI_NOVA_NUMA_BINARY_ROOT="${NUMA_BINARY_ROOT}" \
            FUXI_NOVA_TOTAL_NUMA="${FUXI_NOVA_TOTAL_NUMA:-16}" \
            FUXI_NOVA_DUP_MODE="${FUXI_NOVA_DUP_MODE:-copy}" \
            FUXI_NOVA_DUP_COPY_LIBS="${FUXI_NOVA_DUP_COPY_LIBS:-0}" \
            FUXI_NOVA_DUP_PATCHELF="${FUXI_NOVA_DUP_PATCHELF:-0}" \
            FUXI_NOVA_DUP_INCLUDE_MPI_LIBS="${FUXI_NOVA_DUP_INCLUDE_MPI_LIBS:-0}" \
            FUXI_NOVA_DUP_INCLUDE_SYSTEM_LIBS="${FUXI_NOVA_DUP_INCLUDE_SYSTEM_LIBS:-0}" \
                "${PROJECT_DIR}/scripts/duplicate_numa_binary.sh" "${binary_path}"
        else
            echo "skip NUMA duplication for non-executable target: ${target}"
        fi
    done
    echo "NUMA duplication end: root=${NUMA_BINARY_ROOT}"
fi

echo "build complete: ${BUILD_PATH}"
