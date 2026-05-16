cmake_minimum_required(VERSION 3.20)

project(fuxi_nova LANGUAGES CXX)

option(FUXI_NOVA_BUILD_SMOKE "Build the FuxiNova infrastructure smoke executable" ON)
option(FUXI_NOVA_BUILD_BENCH "Build FuxiNova benchmark executables" OFF)

add_library(fuxi_nova_core
    src/debug_dump.cpp
    src/memory_plan.cpp
    src/weight_store.cpp
)

target_include_directories(fuxi_nova_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(fuxi_nova_core PUBLIC cxx_std_17)

target_compile_options(fuxi_nova_core PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
)

if(FUXI_NOVA_BUILD_SMOKE)
    add_executable(fuxi_nova_smoke src/main.cpp)
    target_link_libraries(fuxi_nova_smoke PRIVATE fuxi_nova_core)

    add_executable(fuxi_nova_weight_smoke src/weight_smoke.cpp)
    target_link_libraries(fuxi_nova_weight_smoke PRIVATE fuxi_nova_core)
endif()
