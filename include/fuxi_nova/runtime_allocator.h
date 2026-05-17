#pragma once

#include <cstddef>

namespace fuxi_nova {

enum class RuntimeMemoryTier {
    DDR,
    HBM,
};

const char* to_string(RuntimeMemoryTier tier);
bool runtime_numa_enabled();

struct RuntimeAllocation {
    void* ptr = nullptr;
    std::size_t bytes = 0;
    std::size_t alignment = 64;
    RuntimeMemoryTier tier = RuntimeMemoryTier::DDR;
    int numa_node = -1;
    bool numa_backed = false;

    RuntimeAllocation() = default;
    RuntimeAllocation(
        void* ptr_in,
        std::size_t bytes_in,
        std::size_t alignment_in,
        RuntimeMemoryTier tier_in,
        int numa_node_in,
        bool numa_backed_in);
    RuntimeAllocation(const RuntimeAllocation&) = delete;
    RuntimeAllocation& operator=(const RuntimeAllocation&) = delete;
    RuntimeAllocation(RuntimeAllocation&& other) noexcept;
    RuntimeAllocation& operator=(RuntimeAllocation&& other) noexcept;
    ~RuntimeAllocation();

    void reset();
};

RuntimeAllocation allocate_runtime_bytes(
    std::size_t bytes,
    std::size_t alignment,
    RuntimeMemoryTier tier,
    int numa_node = -1);

template <typename T>
class RuntimeBuffer {
public:
    RuntimeBuffer() = default;

    RuntimeBuffer(
        std::size_t count,
        RuntimeMemoryTier tier = RuntimeMemoryTier::DDR,
        int numa_node = -1,
        std::size_t alignment = 64)
        : allocation_(allocate_runtime_bytes(count * sizeof(T), alignment, tier, numa_node)),
          count_(count) {}

    RuntimeBuffer(const RuntimeBuffer&) = delete;
    RuntimeBuffer& operator=(const RuntimeBuffer&) = delete;
    RuntimeBuffer(RuntimeBuffer&&) noexcept = default;
    RuntimeBuffer& operator=(RuntimeBuffer&&) noexcept = default;

    T* data() {
        return static_cast<T*>(allocation_.ptr);
    }

    const T* data() const {
        return static_cast<const T*>(allocation_.ptr);
    }

    std::size_t size() const {
        return count_;
    }

    std::size_t bytes() const {
        return allocation_.bytes;
    }

    RuntimeMemoryTier tier() const {
        return allocation_.tier;
    }

    int numa_node() const {
        return allocation_.numa_node;
    }

    bool numa_backed() const {
        return allocation_.numa_backed;
    }

private:
    RuntimeAllocation allocation_;
    std::size_t count_ = 0;
};

}  // namespace fuxi_nova
