#pragma once

#include "fuxi_nova/thread_team.h"

#include <cstddef>
#include <cstdint>

namespace fuxi_nova {

// Hidden tensor 的两种生产 layout：
// - TokenMajor:  [grid_h * grid_w, hidden]，对应 patch/conv 后的自然 token 顺序。
// - WindowMajor: [windows, window_tokens, hidden]，对应 Swin attention 的热路径顺序。
//
// 这些 layout 操作不依赖 SME，应保持在普通 C++ 编译单元中，避免 -march=sme
// 污染全工程。函数返回 wall time，方便 bench 继续复用同一份生产实现做计时。
std::size_t hidden_window_major_row_from_hw(int h, int w);

double hidden_token_major_to_window_major_bytes(
    const void* token_major,
    void* window_major,
    std::size_t element_size,
    ThreadTeam& team);

double hidden_window_major_to_token_major_bytes(
    const void* window_major,
    void* token_major,
    std::size_t element_size,
    ThreadTeam& team);

inline double hidden_token_major_to_window_major_bf16(
    const std::uint16_t* token_major,
    std::uint16_t* window_major,
    ThreadTeam& team) {
    return hidden_token_major_to_window_major_bytes(
        token_major,
        window_major,
        sizeof(std::uint16_t),
        team);
}

inline double hidden_window_major_to_token_major_bf16(
    const std::uint16_t* window_major,
    std::uint16_t* token_major,
    ThreadTeam& team) {
    return hidden_window_major_to_token_major_bytes(
        window_major,
        token_major,
        sizeof(std::uint16_t),
        team);
}

inline double hidden_token_major_to_window_major_f32(
    const float* token_major,
    float* window_major,
    ThreadTeam& team) {
    return hidden_token_major_to_window_major_bytes(
        token_major,
        window_major,
        sizeof(float),
        team);
}

inline double hidden_window_major_to_token_major_f32(
    const float* window_major,
    float* token_major,
    ThreadTeam& team) {
    return hidden_window_major_to_token_major_bytes(
        window_major,
        token_major,
        sizeof(float),
        team);
}

// 奇数 SwinBlock 使用 cyclic shift 后的 window-major attention。经度方向自然
// 回绕，纬度边界的 mask 由 attention/softmax 阶段处理；这里仅做数据重排。
double hidden_window_major_to_shifted_window_major_bf16(
    const std::uint16_t* canonical_window_major,
    std::uint16_t* shifted_window_major,
    ThreadTeam& team);

double hidden_shifted_window_major_to_window_major_bf16(
    const std::uint16_t* shifted_window_major,
    std::uint16_t* canonical_window_major,
    ThreadTeam& team);

}  // namespace fuxi_nova
