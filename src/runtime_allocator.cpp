#include "fuxi_nova/runtime_allocator.h"

#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#ifndef FUXI_NOVA_ENABLE_NUMA
#define FUXI_NOVA_ENABLE_NUMA 0
#endif

#if FUXI_NOVA_ENABLE_NUMA
#include <numa.h>
#endif

namespace fuxi_nova {

const char* to_string(RuntimeMemoryTier tier) {
    switch (tier) {
        case RuntimeMemoryTier::DDR:
            return "DDR";
        case RuntimeMemoryTier::HBM:
            return "HBM";
    }
    return "Unknown";
}

bool runtime_numa_enabled() {
#if FUXI_NOVA_ENABLE_NUMA
    return true;
#else
    return false;
#endif
}

RuntimeAllocation::RuntimeAllocation(
    void* ptr_in,
    std::size_t bytes_in,
    std::size_t alignment_in,
    RuntimeMemoryTier tier_in,
    int numa_node_in,
    bool numa_backed_in)
    : ptr(ptr_in),
      bytes(bytes_in),
      alignment(alignment_in),
      tier(tier_in),
      numa_node(numa_node_in),
      numa_backed(numa_backed_in) {}

RuntimeAllocation::RuntimeAllocation(RuntimeAllocation&& other) noexcept
    : ptr(other.ptr),
      bytes(other.bytes),
      alignment(other.alignment),
      tier(other.tier),
      numa_node(other.numa_node),
      numa_backed(other.numa_backed) {
    other.ptr = nullptr;
    other.bytes = 0;
    other.numa_node = -1;
    other.numa_backed = false;
}

RuntimeAllocation& RuntimeAllocation::operator=(RuntimeAllocation&& other) noexcept {
    if (this != &other) {
        reset();
        ptr = other.ptr;
        bytes = other.bytes;
        alignment = other.alignment;
        tier = other.tier;
        numa_node = other.numa_node;
        numa_backed = other.numa_backed;
        other.ptr = nullptr;
        other.bytes = 0;
        other.numa_node = -1;
        other.numa_backed = false;
    }
    return *this;
}

RuntimeAllocation::~RuntimeAllocation() {
    reset();
}

void RuntimeAllocation::reset() {
    if (ptr == nullptr) {
        return;
    }
    if (numa_backed) {
#if FUXI_NOVA_ENABLE_NUMA
        numa_free(ptr, bytes);
#else
        std::abort();
#endif
    } else {
        std::free(ptr);
    }
    ptr = nullptr;
    bytes = 0;
    numa_node = -1;
    numa_backed = false;
}

RuntimeAllocation allocate_runtime_bytes(
    std::size_t bytes,
    std::size_t alignment,
    RuntimeMemoryTier tier,
    int numa_node) {
    if (bytes == 0) {
        throw std::invalid_argument("cannot allocate zero bytes");
    }
    if (alignment < sizeof(void*)) {
        alignment = sizeof(void*);
    }

    if (tier == RuntimeMemoryTier::HBM) {
#if FUXI_NOVA_ENABLE_NUMA
        if (numa_node < 0) {
            throw std::invalid_argument("HBM allocation requires an explicit NUMA node");
        }
        if (numa_available() < 0) {
            throw std::runtime_error("libnuma reports NUMA is unavailable");
        }
        void* ptr = numa_alloc_onnode(bytes, numa_node);
        if (ptr == nullptr) {
            throw std::bad_alloc();
        }
        return RuntimeAllocation(ptr, bytes, alignment, tier, numa_node, true);
#else
        (void)numa_node;
        throw std::runtime_error(
            "HBM allocation requested but FUXI_NOVA_ENABLE_NUMA=OFF; "
            "reconfigure with -DFUXI_NOVA_ENABLE_NUMA=ON");
#endif
    }

#if FUXI_NOVA_ENABLE_NUMA
    if (numa_node >= 0) {
        if (numa_available() < 0) {
            throw std::runtime_error("libnuma reports NUMA is unavailable");
        }
        void* ptr = numa_alloc_onnode(bytes, numa_node);
        if (ptr == nullptr) {
            throw std::bad_alloc();
        }
        return RuntimeAllocation(ptr, bytes, alignment, tier, numa_node, true);
    }
#else
    if (numa_node >= 0) {
        throw std::runtime_error(
            "explicit DDR NUMA allocation requested but FUXI_NOVA_ENABLE_NUMA=OFF; "
            "reconfigure with -DFUXI_NOVA_ENABLE_NUMA=ON");
    }
#endif

    void* ptr = nullptr;
    const int rc = posix_memalign(&ptr, alignment, bytes);
    if (rc != 0 || ptr == nullptr) {
        throw std::bad_alloc();
    }
    return RuntimeAllocation(ptr, bytes, alignment, tier, numa_node, false);
}

}  // namespace fuxi_nova
