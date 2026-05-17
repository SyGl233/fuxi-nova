#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef FUXI_NOVA_ENABLE_FAST_SILU
#define FUXI_NOVA_ENABLE_FAST_SILU 0
#endif

namespace fuxi_nova {

inline float exp_reference(float x) {
    return std::exp(x);
}

inline float exp_fast_poly5(float x) {
    if (x <= -20.0f) {
        return 0.0f;
    }
    if (x >= 20.0f) {
        x = 20.0f;
    }

    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const int n = static_cast<int>(std::floor(x * kInvLn2 + 0.5f));
    const float r = x - static_cast<float>(n) * kLn2;
    const float r2 = r * r;
    const float r3 = r2 * r;
    const float r4 = r2 * r2;
    const float r5 = r4 * r;
    const float poly =
        1.0f + r + 0.5f * r2 + (1.0f / 6.0f) * r3 + (1.0f / 24.0f) * r4 + (1.0f / 120.0f) * r5;
    return std::ldexp(poly, n);
}

inline float silu_reference(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + exp_reference(-x));
    }
    const float exp_x = exp_reference(x);
    return x * exp_x / (1.0f + exp_x);
}

inline float silu_fast(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + exp_fast_poly5(-x));
    }
    const float exp_x = exp_fast_poly5(x);
    return x * exp_x / (1.0f + exp_x);
}

inline float silu_selected(float x) {
#if FUXI_NOVA_ENABLE_FAST_SILU
    return silu_fast(x);
#else
    return silu_reference(x);
#endif
}

inline const char* silu_selected_name() {
#if FUXI_NOVA_ENABLE_FAST_SILU
    return "fast_poly5";
#else
    return "reference_exp";
#endif
}

}  // namespace fuxi_nova
