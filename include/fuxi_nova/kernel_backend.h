#pragma once

#include <string_view>

namespace fuxi_nova {

enum class KernelBackend {
    Reference,
    KBLAS,
    SME,
};

struct BackendConfig {
    KernelBackend qkv = KernelBackend::Reference;
    KernelBackend attention = KernelBackend::Reference;
    KernelBackend ffn = KernelBackend::Reference;
    KernelBackend deconv = KernelBackend::Reference;
};

constexpr std::string_view to_string(KernelBackend backend) {
    switch (backend) {
        case KernelBackend::Reference:
            return "Reference";
        case KernelBackend::KBLAS:
            return "KBLAS";
        case KernelBackend::SME:
            return "SME";
    }
    return "UnknownBackend";
}

}  // namespace fuxi_nova

