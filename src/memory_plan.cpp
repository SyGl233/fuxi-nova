#include "fuxi_nova/memory_plan.h"

#include "fuxi_nova/static_config.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

namespace fuxi_nova {
namespace {

void free_aligned(void* ptr) {
    std::free(ptr);
}

std::vector<std::int64_t> fixed_shape(std::initializer_list<std::int64_t> dims) {
    return std::vector<std::int64_t>(dims);
}

}  // namespace

void MemoryPlan::add_buffer(BufferSpec spec) {
    if (allocated_) {
        throw std::logic_error("cannot add buffer after allocation");
    }
    if (spec.name.empty()) {
        spec.name = std::string(to_string(spec.id));
    }
    if (spec.bytes == 0) {
        spec.bytes = compute_bytes(spec.dtype, spec.shape);
    }
    if (spec.bytes == 0) {
        throw std::invalid_argument("buffer size is zero for " + spec.name);
    }
    if (index_by_id_.find(spec.id) != index_by_id_.end()) {
        throw std::invalid_argument("duplicate buffer id " + std::string(to_string(spec.id)));
    }
    index_by_id_[spec.id] = allocations_.size();
    allocations_.push_back(BufferAllocation{std::move(spec), nullptr});
}

void MemoryPlan::allocate_all() {
    if (allocated_) {
        return;
    }
    owned_blocks_.reserve(allocations_.size());
    for (auto& allocation : allocations_) {
        void* ptr = allocate_aligned(allocation.spec.bytes, allocation.spec.alignment);
        std::memset(ptr, 0, allocation.spec.bytes);
        allocation.data = ptr;
        owned_blocks_.emplace_back(ptr, free_aligned);
    }
    allocated_ = true;
}

void* MemoryPlan::get(BufferId id) {
    return const_cast<void*>(static_cast<const MemoryPlan*>(this)->get(id));
}

const void* MemoryPlan::get(BufferId id) const {
    return allocation(id).data;
}

TensorView MemoryPlan::view(BufferId id) const {
    const auto& alloc = allocation(id);
    TensorView result;
    result.data = alloc.data;
    result.dtype = alloc.spec.dtype;
    result.layout = alloc.spec.layout;
    result.tier = alloc.spec.tier;
    result.rank = static_cast<int>(std::min<std::size_t>(alloc.spec.shape.size(), result.shape.size()));
    const auto strides = default_stride(alloc.spec.shape);
    for (int i = 0; i < result.rank; ++i) {
        result.shape[static_cast<std::size_t>(i)] = alloc.spec.shape[static_cast<std::size_t>(i)];
        result.stride[static_cast<std::size_t>(i)] = strides[static_cast<std::size_t>(i)];
    }
    return result;
}

const BufferAllocation& MemoryPlan::allocation(BufferId id) const {
    const auto it = index_by_id_.find(id);
    if (it == index_by_id_.end()) {
        throw std::out_of_range("unknown buffer id " + std::string(to_string(id)));
    }
    return allocations_.at(it->second);
}

std::size_t MemoryPlan::total_bytes(MemoryTier tier) const {
    std::size_t total = 0;
    for (const auto& allocation : allocations_) {
        if (allocation.spec.tier == tier) {
            total += allocation.spec.bytes;
        }
    }
    return total;
}

std::size_t MemoryPlan::total_bytes() const {
    std::size_t total = 0;
    for (const auto& allocation : allocations_) {
        total += allocation.spec.bytes;
    }
    return total;
}

HbmLease MemoryPlan::acquire_hbm_scratch(std::size_t bytes, const char* /*purpose*/) {
    void* ptr = allocate_aligned(bytes, 64);
    owned_blocks_.emplace_back(ptr, free_aligned);
    return HbmLease{ptr, bytes, static_cast<int>(owned_blocks_.size() - 1)};
}

void MemoryPlan::release_hbm_scratch(HbmLease lease) {
    if (lease.slot < 0 || static_cast<std::size_t>(lease.slot) >= owned_blocks_.size()) {
        throw std::out_of_range("invalid HBM lease slot");
    }
    owned_blocks_[static_cast<std::size_t>(lease.slot)].reset();
}

std::size_t MemoryPlan::compute_bytes(DType dtype, const std::vector<std::int64_t>& shape) {
    if (shape.empty()) {
        return dtype_size(dtype);
    }
    std::size_t elements = 1;
    for (const auto dim : shape) {
        if (dim <= 0) {
            throw std::invalid_argument("shape dimension must be positive");
        }
        elements *= static_cast<std::size_t>(dim);
    }
    return elements * dtype_size(dtype);
}

void* MemoryPlan::allocate_aligned(std::size_t bytes, std::size_t alignment) {
    if (alignment < sizeof(void*)) {
        alignment = sizeof(void*);
    }
    void* ptr = nullptr;
    const int rc = posix_memalign(&ptr, alignment, bytes);
    if (rc != 0 || ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

std::vector<std::int64_t> MemoryPlan::default_stride(const std::vector<std::int64_t>& shape) {
    std::vector<std::int64_t> stride(shape.size(), 1);
    for (std::size_t i = shape.size(); i > 1; --i) {
        stride[i - 2] = stride[i - 1] * shape[i - 1];
    }
    return stride;
}

MemoryPlan make_stage1_default_memory_plan(bool include_large_buffers, MemoryPlacementPolicy policy) {
    MemoryPlan plan;
    const MemoryTier hot_tier =
        policy == MemoryPlacementPolicy::HbmAblation ? MemoryTier::HBM : MemoryTier::DDR;

    plan.add_buffer(BufferSpec{
        BufferId::Embed,
        "Embed",
        DType::BF16,
        Layout::Vector,
        MemoryTier::DDR,
        fixed_shape({StaticConfig::kHidden}),
    });
    plan.add_buffer(BufferSpec{
        BufferId::SmallScratch,
        "SmallScratch",
        DType::BF16,
        Layout::Unknown,
        hot_tier,
        {},
        4ULL * 1024ULL * 1024ULL,
    });

    if (!include_large_buffers) {
        return plan;
    }

    const auto hidden_shape = fixed_shape({
        StaticConfig::kWindows,
        StaticConfig::kWindowTokens,
        StaticConfig::kHidden,
    });
    const auto qkv_shape = fixed_shape({
        StaticConfig::kWindows,
        StaticConfig::kHeads,
        StaticConfig::kWindowTokensPadded,
        StaticConfig::kHeadDim,
    });
    const auto ffn_shape = fixed_shape({
        StaticConfig::kWindows,
        StaticConfig::kWindowTokens,
        StaticConfig::kFfnHidden,
    });

    plan.add_buffer(BufferSpec{BufferId::HiddenPing, "HiddenPing", DType::BF16, Layout::HiddenWindowMajor, hot_tier, hidden_shape});
    plan.add_buffer(BufferSpec{BufferId::HiddenPong, "HiddenPong", DType::BF16, Layout::HiddenWindowMajor, hot_tier, hidden_shape});
    plan.add_buffer(BufferSpec{BufferId::AttentionQ, "AttentionQ", DType::BF16, Layout::QPackedAttention, hot_tier, qkv_shape});
    plan.add_buffer(BufferSpec{BufferId::AttentionK, "AttentionK", DType::BF16, Layout::KPackedAttention, hot_tier, qkv_shape});
    plan.add_buffer(BufferSpec{BufferId::AttentionV, "AttentionV", DType::BF16, Layout::VPackedAttention, hot_tier, qkv_shape});
    plan.add_buffer(BufferSpec{BufferId::AttentionO, "AttentionO", DType::BF16, Layout::OPackedAttention, hot_tier, qkv_shape});
    plan.add_buffer(BufferSpec{BufferId::FfnW1, "FfnW1", DType::BF16, Layout::FfnIntermediate, hot_tier, ffn_shape});
    plan.add_buffer(BufferSpec{BufferId::FfnW3, "FfnW3", DType::BF16, Layout::FfnIntermediate, hot_tier, ffn_shape});

    return plan;
}

}  // namespace fuxi_nova
