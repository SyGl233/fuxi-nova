#pragma once

#include "fuxi_nova/dtype.h"
#include "fuxi_nova/layout.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace fuxi_nova {

enum class WeightRole {
    Unknown,
    Linear,
    Conv2D,
    Deconv2D,
    Bias,
    Norm,
    Embed,
};

enum class PackedWeightKind {
    None,
    SmeB2Way,
    FusedQKV,
};

struct WeightSpec {
    std::string logical_name;
    std::string filename;
    DType dtype = DType::BF16;
    Layout layout = Layout::Unknown;
    WeightRole role = WeightRole::Unknown;
    std::vector<std::int64_t> shape;

    std::size_t bytes() const;
};

struct LoadedWeight {
    WeightSpec spec;
    std::vector<std::byte> data;
};

struct PackedWeightSpec {
    std::string packed_name;
    std::string packed_filename;
    PackedWeightKind kind = PackedWeightKind::None;
    DType dtype = DType::BF16;
    Layout layout = Layout::SmeB2Way;
    std::vector<std::int64_t> packed_shape;
    std::vector<std::string> source_logical_names;
    std::string consumer_kernel;
    std::string pack_script;
    std::string notes;

    std::size_t bytes() const;
};

class WeightCatalog {
public:
    WeightCatalog();

    void add(WeightSpec spec);
    const WeightSpec& get(const std::string& logical_name) const;
    bool contains(const std::string& logical_name) const;
    const std::vector<WeightSpec>& specs() const noexcept { return specs_; }
    std::vector<WeightSpec> by_prefix(const std::string& prefix) const;

    static WeightCatalog make_default_9km_catalog();

private:
    std::vector<WeightSpec> specs_;
    std::unordered_map<std::string, std::size_t> index_by_name_;
};

class WeightStore {
public:
    WeightStore(std::filesystem::path root, WeightCatalog catalog);

    const WeightCatalog& catalog() const noexcept { return catalog_; }
    std::filesystem::path path_for(const WeightSpec& spec) const;
    LoadedWeight load(const std::string& logical_name) const;
    bool exists(const std::string& logical_name) const;
    void validate_available(const std::vector<std::string>& logical_names) const;

private:
    std::filesystem::path root_;
    WeightCatalog catalog_;
};

class PackedWeightManifest {
public:
    void add(PackedWeightSpec spec);
    const std::vector<PackedWeightSpec>& specs() const noexcept { return specs_; }
    void write_text(const std::filesystem::path& path) const;

    static PackedWeightManifest make_initial_qkv_ffn_manifest();

private:
    std::vector<PackedWeightSpec> specs_;
};

std::string to_string(WeightRole role);
std::string to_string(PackedWeightKind kind);

}  // namespace fuxi_nova

