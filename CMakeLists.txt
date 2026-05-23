cmake_minimum_required(VERSION 3.20)

project(fuxi_nova LANGUAGES CXX)

find_package(Threads REQUIRED)

option(FUXI_NOVA_BUILD_SMOKE "Build the FuxiNova infrastructure smoke executable" ON)
option(FUXI_NOVA_BUILD_BENCH "Build FuxiNova benchmark executables" OFF)
option(FUXI_NOVA_BUILD_APP "Build FuxiNova production runner executables" ON)
option(FUXI_NOVA_ENABLE_SME "Enable Arm SME benchmark kernels; requires target compiler and CPU support" OFF)
option(FUXI_NOVA_ENABLE_SVE "Enable Arm SVE benchmark kernels; requires target compiler and CPU support" OFF)
option(FUXI_NOVA_ENABLE_KBLAS "Enable KBLAS benchmark paths; requires target KML installation" OFF)
option(FUXI_NOVA_ENABLE_NUMA "Enable libnuma-backed DDR/HBM runtime allocation hooks" OFF)
option(FUXI_NOVA_ENABLE_MPI "Enable MPI entrypoints for production runner executables" OFF)
option(FUXI_NOVA_ENABLE_FAST_SILU "Use fast polynomial-exp SiLU approximation in FuxiNova elementwise paths" OFF)
option(FUXI_NOVA_ENABLE_FLASH_ATTENTION "Enable optional Phase2D FlashAttention core path in SME model runtime" OFF)
option(FUXI_NOVA_ENABLE_OPENMP_BENCH "Deprecated compatibility option; FuxiNova benchmark kernels use internal persistent workers by default" OFF)
option(FUXI_NOVA_ENABLE_SME_OPENMP_KERNELS "Experimental: build SME kernel wrappers with OpenMP worker scheduling; may perturb non-OpenMP benchmark timing" OFF)
set(FUXI_NOVA_SME_MARCH "armv9-a+sme" CACHE STRING "Architecture flag used when FUXI_NOVA_ENABLE_SME=ON")
set(FUXI_NOVA_SVE_MARCH "armv8.6-a+sve+bf16" CACHE STRING "Architecture flag used when FUXI_NOVA_ENABLE_SVE=ON without SME")
set(FUXI_NOVA_FUSED_FFN_GATE "fast_rational" CACHE STRING "Phase6C fused FFN streaming gate implementation: fast_rational or poly5")
set_property(CACHE FUXI_NOVA_FUSED_FFN_GATE PROPERTY STRINGS fast_rational poly5)
set(FUXI_NOVA_FUSED_FFN_ZA "4za_alt" CACHE STRING "Phase6C fused FFN ZA strategy: 4za_alt or 2za_pair")
set_property(CACHE FUXI_NOVA_FUSED_FFN_ZA PROPERTY STRINGS 4za_alt 2za_pair)
set(FUXI_NOVA_HPCKIT_ROOT "/root/HPCKit/25.2.0" CACHE PATH "HPCKit root used for target-machine library dependency hints")
set(FUXI_NOVA_GCC_ROOT "/root/HPCKit/25.2.0/compiler/gcc" CACHE PATH "HPCKit GCC root used to resolve the KBLAS OpenMP runtime")
set(FUXI_NOVA_KML_ROOT "/root/HPCKit/25.2.0/kml/gcc" CACHE PATH "KML root used when FUXI_NOVA_ENABLE_KBLAS=ON")
set(FUXI_NOVA_HMPI_ROOT "/root/HPCKit/25.2.0/hmpi/gcc/release/hmpi" CACHE PATH "HMPI root used to resolve optional HPCKit KBLAS transitive dependencies")
if(CMAKE_BUILD_TYPE)
    set(FUXI_NOVA_BUILD_TYPE_LABEL "${CMAKE_BUILD_TYPE}")
else()
    set(FUXI_NOVA_BUILD_TYPE_LABEL "unset")
endif()

if(FUXI_NOVA_ENABLE_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
endif()

if((FUXI_NOVA_ENABLE_SME AND FUXI_NOVA_ENABLE_SME_OPENMP_KERNELS) OR FUXI_NOVA_ENABLE_KBLAS)
    if(FUXI_NOVA_ENABLE_KBLAS)
        find_package(OpenMP REQUIRED)
    else()
        find_package(OpenMP)
    endif()
endif()

if(FUXI_NOVA_ENABLE_SME AND FUXI_NOVA_ENABLE_SME_OPENMP_KERNELS)
    if(OpenMP_CXX_FOUND)
        message(STATUS "FuxiNova SME OpenMP kernels: ON")
    else()
        message(WARNING "FuxiNova SME OpenMP kernels requested but OpenMP_CXX was not found; falling back to internal workers")
    endif()
endif()
if(FUXI_NOVA_ENABLE_OPENMP_BENCH)
    message(WARNING "FUXI_NOVA_ENABLE_OPENMP_BENCH is deprecated and no longer enables SME OpenMP kernels. Use FUXI_NOVA_ENABLE_SME_OPENMP_KERNELS=ON only for explicit OpenMP-link diagnostics.")
endif()

if(FUXI_NOVA_ENABLE_KBLAS)
    find_path(FUXI_NOVA_KML_INCLUDE_DIRS NAMES kblas.h PATHS ${FUXI_NOVA_KML_ROOT}/include NO_DEFAULT_PATH REQUIRED)
    find_library(FUXI_NOVA_KBLAS_LIBRARY NAMES kblas PATHS ${FUXI_NOVA_KML_ROOT}/lib/sme/kblas/multi NO_DEFAULT_PATH REQUIRED)
    set(FUXI_NOVA_KBLAS_LIB_DIR "${FUXI_NOVA_KML_ROOT}/lib/sme/kblas/multi")
    set(FUXI_NOVA_HMPI_LIB_DIR "${FUXI_NOVA_HMPI_ROOT}/lib")
    find_library(FUXI_NOVA_HMPI_MPI_LIBRARY NAMES mpi PATHS ${FUXI_NOVA_HMPI_LIB_DIR} NO_DEFAULT_PATH)
    find_library(FUXI_NOVA_HMPI_OPENRTE_LIBRARY NAMES open-rte PATHS ${FUXI_NOVA_HMPI_LIB_DIR} NO_DEFAULT_PATH)
    find_library(FUXI_NOVA_HMPI_OPENPAL_LIBRARY NAMES open-pal PATHS ${FUXI_NOVA_HMPI_LIB_DIR} NO_DEFAULT_PATH)
    find_library(FUXI_NOVA_HMPI_HWLOC_LIBRARY NAMES hwloc PATHS ${FUXI_NOVA_HMPI_LIB_DIR} NO_DEFAULT_PATH)
    find_library(FUXI_NOVA_GOMP_LIBRARY
        NAMES gomp
        PATHS
            ${FUXI_NOVA_GCC_ROOT}/lib64
            ${FUXI_NOVA_GCC_ROOT}/lib
            ${FUXI_NOVA_GCC_ROOT}/lib/gcc/aarch64-linux-gnu/12.3.1
        NO_DEFAULT_PATH
    )
    if(FUXI_NOVA_GOMP_LIBRARY)
        get_filename_component(FUXI_NOVA_GOMP_LIB_DIR "${FUXI_NOVA_GOMP_LIBRARY}" DIRECTORY)
    else()
        message(WARNING "FUXI_NOVA_ENABLE_KBLAS=ON but HPCKit libgomp was not found under ${FUXI_NOVA_GCC_ROOT}; falling back to OpenMP::OpenMP_CXX only")
    endif()
endif()

if(FUXI_NOVA_ENABLE_NUMA)
    find_path(FUXI_NOVA_NUMA_INCLUDE_DIR NAMES numa.h REQUIRED)
    find_library(FUXI_NOVA_NUMA_LIBRARY NAMES numa REQUIRED)
endif()

add_library(fuxi_nova_core
    src/debug_dump.cpp
    src/model/attention_ops.cpp
    src/model/block_ops.cpp
    src/model/channel_mapping.cpp
    src/model/conditioning.cpp
    src/model/deconv.cpp
    src/model/dida_io.cpp
    src/model/fuxi_nova_model.cpp
    src/model/layout_ops.cpp
    src/model/patch_embed.cpp
    src/memory_plan.cpp
    src/runtime_allocator.cpp
    src/thread_team.cpp
    src/weight_store.cpp
)

target_include_directories(fuxi_nova_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(fuxi_nova_core PUBLIC cxx_std_17)
target_link_libraries(fuxi_nova_core PUBLIC Threads::Threads)

target_compile_options(fuxi_nova_core PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
)

if(FUXI_NOVA_ENABLE_NUMA)
    target_include_directories(fuxi_nova_core PUBLIC ${FUXI_NOVA_NUMA_INCLUDE_DIR})
    target_link_libraries(fuxi_nova_core PUBLIC ${FUXI_NOVA_NUMA_LIBRARY})
    target_compile_definitions(fuxi_nova_core PUBLIC FUXI_NOVA_ENABLE_NUMA=1)
else()
    target_compile_definitions(fuxi_nova_core PUBLIC FUXI_NOVA_ENABLE_NUMA=0)
endif()

if(FUXI_NOVA_ENABLE_FAST_SILU)
    target_compile_definitions(fuxi_nova_core PUBLIC FUXI_NOVA_ENABLE_FAST_SILU=1)
else()
    target_compile_definitions(fuxi_nova_core PUBLIC FUXI_NOVA_ENABLE_FAST_SILU=0)
endif()

if(FUXI_NOVA_ENABLE_SME)
    if(NOT (FUXI_NOVA_FUSED_FFN_GATE STREQUAL "fast_rational" OR FUXI_NOVA_FUSED_FFN_GATE STREQUAL "poly5"))
        message(FATAL_ERROR "FUXI_NOVA_FUSED_FFN_GATE must be fast_rational or poly5, got ${FUXI_NOVA_FUSED_FFN_GATE}")
    endif()
    if(NOT (FUXI_NOVA_FUSED_FFN_ZA STREQUAL "4za_alt" OR FUXI_NOVA_FUSED_FFN_ZA STREQUAL "2za_pair"))
        message(FATAL_ERROR "FUXI_NOVA_FUSED_FFN_ZA must be 4za_alt or 2za_pair, got ${FUXI_NOVA_FUSED_FFN_ZA}")
    endif()

    add_library(fuxi_nova_sme_kernels STATIC
        src/kernels/sme/sme_kernel.cpp
    )
    target_include_directories(fuxi_nova_sme_kernels
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_compile_features(fuxi_nova_sme_kernels PUBLIC cxx_std_17)
    target_link_libraries(fuxi_nova_sme_kernels PRIVATE Threads::Threads)
    target_compile_options(fuxi_nova_sme_kernels PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-O3>
        $<$<CXX_COMPILER_ID:GNU,Clang>:-march=${FUXI_NOVA_SME_MARCH}>
    )
    if(FUXI_NOVA_ENABLE_SME_OPENMP_KERNELS AND OpenMP_CXX_FOUND)
        target_compile_definitions(fuxi_nova_sme_kernels PRIVATE FUXI_NOVA_SME_USE_OPENMP=1)
        target_link_libraries(fuxi_nova_sme_kernels PRIVATE OpenMP::OpenMP_CXX)
    else()
        target_compile_definitions(fuxi_nova_sme_kernels PRIVATE FUXI_NOVA_SME_USE_OPENMP=0)
    endif()
    if(FUXI_NOVA_FUSED_FFN_GATE STREQUAL "poly5")
        target_compile_definitions(fuxi_nova_sme_kernels PRIVATE FUXI_NOVA_FUSED_FFN_GATE_POLY5=1)
    else()
        target_compile_definitions(fuxi_nova_sme_kernels PRIVATE FUXI_NOVA_FUSED_FFN_GATE_POLY5=0)
    endif()
    if(FUXI_NOVA_FUSED_FFN_ZA STREQUAL "2za_pair")
        target_compile_definitions(fuxi_nova_sme_kernels PRIVATE FUXI_NOVA_FUSED_FFN_ZA_2ZA_PAIR=1)
    else()
        target_compile_definitions(fuxi_nova_sme_kernels PRIVATE FUXI_NOVA_FUSED_FFN_ZA_2ZA_PAIR=0)
    endif()

    add_library(fuxi_nova_model_sme STATIC
        src/model/sme_model.cpp
    )
    target_include_directories(fuxi_nova_model_sme
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_compile_features(fuxi_nova_model_sme PUBLIC cxx_std_17)
    target_compile_options(fuxi_nova_model_sme PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    )
    if(FUXI_NOVA_ENABLE_FLASH_ATTENTION)
        target_compile_definitions(fuxi_nova_model_sme PUBLIC FUXI_NOVA_ENABLE_FLASH_ATTENTION=1)
    else()
        target_compile_definitions(fuxi_nova_model_sme PUBLIC FUXI_NOVA_ENABLE_FLASH_ATTENTION=0)
    endif()
    if(FUXI_NOVA_ENABLE_SVE)
        target_compile_definitions(fuxi_nova_model_sme PUBLIC FUXI_NOVA_ENABLE_SVE=1)
        target_compile_options(fuxi_nova_model_sme PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang>:-march=${FUXI_NOVA_SVE_MARCH}>
        )
    else()
        target_compile_definitions(fuxi_nova_model_sme PUBLIC FUXI_NOVA_ENABLE_SVE=0)
    endif()
    target_link_libraries(fuxi_nova_model_sme
        PUBLIC
            fuxi_nova_core
        PRIVATE
            fuxi_nova_sme_kernels
    )
endif()

if(FUXI_NOVA_BUILD_SMOKE)
    add_executable(fuxi_nova_smoke src/main.cpp)
    target_link_libraries(fuxi_nova_smoke PRIVATE fuxi_nova_core)

    add_executable(fuxi_nova_weight_smoke src/weight_smoke.cpp)
    target_link_libraries(fuxi_nova_weight_smoke PRIVATE fuxi_nova_core)

    add_executable(fuxi_nova_phase1_smoke src/app/fuxi_nova_phase1_smoke.cpp)
    target_link_libraries(fuxi_nova_phase1_smoke PRIVATE fuxi_nova_core)
endif()

function(configure_fuxi_nova_bench target_name)
    target_link_libraries(${target_name} PRIVATE fuxi_nova_core Threads::Threads)
    target_compile_definitions(${target_name} PRIVATE
        FUXI_NOVA_CMAKE_BUILD_TYPE="${FUXI_NOVA_BUILD_TYPE_LABEL}"
        FUXI_NOVA_CXX_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
        FUXI_NOVA_CXX_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
    )
    target_compile_options(${target_name} PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-O3>
    )

    if(FUXI_NOVA_ENABLE_SVE)
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_SVE=1)
        target_compile_options(${target_name} PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang>:-march=${FUXI_NOVA_SVE_MARCH}>
        )
    else()
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_SVE=0)
    endif()

    if(FUXI_NOVA_ENABLE_SME)
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_SME=1)
        if(FUXI_NOVA_ENABLE_SVE)
            target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_SVE=1)
        else()
            target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_SVE=0)
        endif()
        if(FUXI_NOVA_ENABLE_FLASH_ATTENTION)
            target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_FLASH_ATTENTION=1)
        else()
            target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_FLASH_ATTENTION=0)
        endif()
        target_link_libraries(${target_name} PRIVATE fuxi_nova_model_sme fuxi_nova_sme_kernels)
        if(FUXI_NOVA_ENABLE_SME_OPENMP_KERNELS AND OpenMP_CXX_FOUND)
            target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_USE_OPENMP=1)
        else()
            target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_USE_OPENMP=0)
        endif()
    else()
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_SME=0 FUXI_NOVA_ENABLE_FLASH_ATTENTION=0)
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_USE_OPENMP=0)
    endif()

    if(FUXI_NOVA_ENABLE_KBLAS)
        target_include_directories(${target_name} PRIVATE ${FUXI_NOVA_KML_INCLUDE_DIRS})
        target_link_options(${target_name} PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang>:-Wl,-rpath-link,${FUXI_NOVA_KBLAS_LIB_DIR}>
            $<$<CXX_COMPILER_ID:GNU,Clang>:-Wl,-rpath-link,${FUXI_NOVA_HMPI_LIB_DIR}>
        )
        if(FUXI_NOVA_GOMP_LIBRARY)
            target_link_options(${target_name} PRIVATE
                $<$<CXX_COMPILER_ID:GNU,Clang>:-Wl,-rpath-link,${FUXI_NOVA_GOMP_LIB_DIR}>
            )
        endif()
        target_link_libraries(${target_name} PRIVATE ${FUXI_NOVA_KBLAS_LIBRARY})
        if(FUXI_NOVA_HMPI_MPI_LIBRARY)
            target_link_libraries(${target_name} PRIVATE ${FUXI_NOVA_HMPI_MPI_LIBRARY})
        endif()
        if(FUXI_NOVA_HMPI_OPENRTE_LIBRARY)
            target_link_libraries(${target_name} PRIVATE ${FUXI_NOVA_HMPI_OPENRTE_LIBRARY})
        endif()
        if(FUXI_NOVA_HMPI_OPENPAL_LIBRARY)
            target_link_libraries(${target_name} PRIVATE ${FUXI_NOVA_HMPI_OPENPAL_LIBRARY})
        endif()
        if(FUXI_NOVA_HMPI_HWLOC_LIBRARY)
            target_link_libraries(${target_name} PRIVATE ${FUXI_NOVA_HMPI_HWLOC_LIBRARY})
        endif()
        if(FUXI_NOVA_GOMP_LIBRARY)
            target_link_libraries(${target_name} PRIVATE ${FUXI_NOVA_GOMP_LIBRARY})
        else()
            target_link_libraries(${target_name} PRIVATE OpenMP::OpenMP_CXX)
        endif()
        target_link_libraries(${target_name} PRIVATE m)
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_KBLAS=1 BGEMM)
        if(NOT FUXI_NOVA_ENABLE_SVE)
            target_compile_options(${target_name} PRIVATE
                $<$<CXX_COMPILER_ID:GNU,Clang>:-march=${FUXI_NOVA_SVE_MARCH}>
            )
        endif()
    else()
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_KBLAS=0)
    endif()
endfunction()

function(configure_fuxi_nova_portable_bench target_name)
    target_link_libraries(${target_name} PRIVATE fuxi_nova_core Threads::Threads)
    target_compile_definitions(${target_name} PRIVATE
        FUXI_NOVA_CMAKE_BUILD_TYPE="${FUXI_NOVA_BUILD_TYPE_LABEL}"
        FUXI_NOVA_CXX_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
        FUXI_NOVA_CXX_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
    )
    target_compile_options(${target_name} PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-O3>
    )
    if(FUXI_NOVA_ENABLE_SVE)
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_SVE=1)
        target_compile_options(${target_name} PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang>:-march=${FUXI_NOVA_SVE_MARCH}>
        )
    else()
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_SVE=0)
    endif()
endfunction()

function(configure_fuxi_nova_app target_name)
    target_link_libraries(${target_name} PRIVATE fuxi_nova_core Threads::Threads)
    target_compile_definitions(${target_name} PRIVATE
        FUXI_NOVA_CMAKE_BUILD_TYPE="${FUXI_NOVA_BUILD_TYPE_LABEL}"
        FUXI_NOVA_CXX_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
        FUXI_NOVA_CXX_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
    )
    target_compile_options(${target_name} PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-O3>
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    )

    if(FUXI_NOVA_ENABLE_SME)
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_SME=1)
        if(FUXI_NOVA_ENABLE_SVE)
            target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_SVE=1)
        else()
            target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_SVE=0)
        endif()
        if(FUXI_NOVA_ENABLE_FLASH_ATTENTION)
            target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_FLASH_ATTENTION=1)
        else()
            target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_FLASH_ATTENTION=0)
        endif()
        target_link_libraries(${target_name} PRIVATE fuxi_nova_model_sme fuxi_nova_sme_kernels)
        if(FUXI_NOVA_ENABLE_SME_OPENMP_KERNELS AND OpenMP_CXX_FOUND)
            target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_USE_OPENMP=1)
        else()
            target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_USE_OPENMP=0)
        endif()
    else()
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_SME=0 FUXI_NOVA_ENABLE_SVE=0 FUXI_NOVA_ENABLE_FLASH_ATTENTION=0 FUXI_NOVA_USE_OPENMP=0)
    endif()

    if(FUXI_NOVA_ENABLE_MPI)
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_MPI=1)
        target_link_libraries(${target_name} PRIVATE MPI::MPI_CXX)
    else()
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_MPI=0)
    endif()
endfunction()

function(configure_fuxi_nova_qkv_projection_layout_isolation_bench target_name)
    target_link_libraries(${target_name} PRIVATE fuxi_nova_core Threads::Threads)
    target_compile_definitions(${target_name} PRIVATE
        FUXI_NOVA_CMAKE_BUILD_TYPE="${FUXI_NOVA_BUILD_TYPE_LABEL}"
        FUXI_NOVA_CXX_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
        FUXI_NOVA_CXX_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
        FUXI_NOVA_ENABLE_SME=0
        FUXI_NOVA_USE_OPENMP=0
        FUXI_NOVA_ENABLE_KBLAS=0
    )
    target_compile_options(${target_name} PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-O3>
    )

    if(FUXI_NOVA_ENABLE_SVE)
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_SVE=1)
        target_compile_options(${target_name} PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang>:-march=${FUXI_NOVA_SVE_MARCH}>
        )
    else()
        target_compile_definitions(${target_name} PRIVATE FUXI_NOVA_ENABLE_SVE=0)
    endif()
endfunction()

if(FUXI_NOVA_BUILD_APP)
    add_executable(fuxi_nova_one_step src/app/fuxi_nova_one_step.cpp)
    configure_fuxi_nova_app(fuxi_nova_one_step)
endif()

if(FUXI_NOVA_BUILD_BENCH)
    add_executable(memory_bandwidth_bench bench/memory_bandwidth_bench.cpp)
    configure_fuxi_nova_portable_bench(memory_bandwidth_bench)

    add_executable(attention_softmax_bench bench/attention_softmax_bench.cpp)
    configure_fuxi_nova_portable_bench(attention_softmax_bench)

    add_executable(sme_tail_padding_bench bench/sme_tail_padding_bench.cpp)
    configure_fuxi_nova_bench(sme_tail_padding_bench)

    add_executable(sme_attention_slice_bench bench/sme_attention_slice_bench.cpp)
    configure_fuxi_nova_bench(sme_attention_slice_bench)

    add_executable(qkv_flow_bench bench/qkv_flow_bench.cpp)
    configure_fuxi_nova_bench(qkv_flow_bench)

    add_executable(qkv_projection_flow_bench bench/qkv_projection_flow_bench.cpp)
    configure_fuxi_nova_bench(qkv_projection_flow_bench)

    add_executable(sme_attention_full_flow_bench bench/sme_attention_full_flow_bench.cpp)
    configure_fuxi_nova_bench(sme_attention_full_flow_bench)

    add_executable(attention_dump_flow_bench bench/sme_attention_full_flow_bench.cpp)
    configure_fuxi_nova_bench(attention_dump_flow_bench)

    add_executable(ffn_dump_flow_bench bench/ffn_dump_flow_bench.cpp)
    configure_fuxi_nova_bench(ffn_dump_flow_bench)

    add_executable(block_dump_flow_bench bench/sme_attention_full_flow_bench.cpp)
    configure_fuxi_nova_bench(block_dump_flow_bench)

    add_executable(decoder_full_flow_bench bench/sme_attention_full_flow_bench.cpp)
    configure_fuxi_nova_bench(decoder_full_flow_bench)

    add_executable(adaln_flow_bench bench/adaln_flow_bench.cpp)
    configure_fuxi_nova_portable_bench(adaln_flow_bench)

    add_executable(conv_deconv_flow_bench bench/conv_deconv_flow_bench.cpp)
    configure_fuxi_nova_bench(conv_deconv_flow_bench)

    add_executable(qkv_projection_layout_isolation_bench bench/qkv_projection_flow_bench.cpp)
    configure_fuxi_nova_qkv_projection_layout_isolation_bench(qkv_projection_layout_isolation_bench)
endif()
