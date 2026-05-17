#pragma once

#include "fuxi_nova/layout.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace fuxi_nova {

struct BufferSpec {
    BufferId id = BufferId::SmallScratch;
    std::string name;
    DType dtype = DType::BF16;
    Layout layout = Layout::Unknown;
    MemoryTier tier = MemoryTier::DDR;
    std::vector<std::int64_t> shape;
    std::size_t bytes = 0;
    std::size_t alignment = 64;
};

struct BufferAllocation {
    BufferSpec spec;
    void* data = nullptr;
};

struct HbmLease {
    void* ptr = nullptr;
    std::size_t bytes = 0;
    int slot = -1;
};

enum class MemoryPlacementPolicy {
    DdrOnly,
    HbmAblation,
};

class MemoryPlan {
public:
    MemoryPlan() = default;
    MemoryPlan(const MemoryPlan&) = delete;
    MemoryPlan& operator=(const MemoryPlan&) = delete;
    MemoryPlan(MemoryPlan&&) noexcept = default;
    MemoryPlan& operator=(MemoryPlan&&) noexcept = default;
    ~MemoryPlan() = default;

    void add_buffer(BufferSpec spec);
    void allocate_all();
    bool allocated() const noexcept { return allocated_; }

    void* get(BufferId id);
    const void* get(BufferId id) const;
    TensorView view(BufferId id) const;
    const BufferAllocation& allocation(BufferId id) const;

    std::size_t total_bytes(MemoryTier tier) const;
    std::size_t total_bytes() const;
    const std::vector<BufferAllocation>& allocations() const noexcept { return allocations_; }

    HbmLease acquire_hbm_scratch(std::size_t bytes, const char* purpose);
    void release_hbm_scratch(HbmLease lease);

private:
    struct OwnedBlock {
        void* ptr = nullptr;
        void (*deleter)(void*) = nullptr;

        OwnedBlock() = default;
        OwnedBlock(void* ptr_in, void (*deleter_in)(void*)) : ptr(ptr_in), deleter(deleter_in) {}
        OwnedBlock(const OwnedBlock&) = delete;
        OwnedBlock& operator=(const OwnedBlock&) = delete;
        OwnedBlock(OwnedBlock&& other) noexcept : ptr(other.ptr), deleter(other.deleter) {
            other.ptr = nullptr;
            other.deleter = nullptr;
        }
        OwnedBlock& operator=(OwnedBlock&& other) noexcept {
            if (this != &other) {
                reset();
                ptr = other.ptr;
                deleter = other.deleter;
                other.ptr = nullptr;
                other.deleter = nullptr;
            }
            return *this;
        }
        ~OwnedBlock() { reset(); }

        void reset() {
            if (ptr && deleter) {
                deleter(ptr);
            }
            ptr = nullptr;
            deleter = nullptr;
        }
    };

    static std::size_t compute_bytes(DType dtype, const std::vector<std::int64_t>& shape);
    static void* allocate_aligned(std::size_t bytes, std::size_t alignment);
    static std::vector<std::int64_t> default_stride(const std::vector<std::int64_t>& shape);

    std::vector<BufferAllocation> allocations_;
    std::vector<OwnedBlock> owned_blocks_;
    std::unordered_map<BufferId, std::size_t> index_by_id_;
    bool allocated_ = false;
};

MemoryPlan make_stage1_default_memory_plan(
    bool include_large_buffers = false,
    MemoryPlacementPolicy policy = MemoryPlacementPolicy::DdrOnly);

}  // namespace fuxi_nova
