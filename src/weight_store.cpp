#include "fuxi_nova/weight_store.h"

#include "fuxi_nova/static_config.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fuxi_nova {
namespace {

std::vector<std::int64_t> dims(std::initializer_list<std::int64_t> values) {
    return std::vector<std::int64_t>(values);
}

std::string filename_from_logical_name(const std::string& logical_name) {
    std::string result = logical_name;
    for (auto& ch : result) {
        if (ch == '.') {
            ch = '_';
        }
    }
    return result + ".bin";
}

std::size_t element_count(const std::vector<std::int64_t>& shape) {
    std::size_t count = 1;
    for (const auto dim : shape) {
        if (dim <= 0) {
            throw std::invalid_argument("weight shape dimension must be positive");
        }
        count *= static_cast<std::size_t>(dim);
    }
    return count;
}

WeightRole infer_role(const std::string& name) {
    if (name.find(".bias") != std::string::npos) {
        return WeightRole::Bias;
    }
    if (name.find("norm") != std::string::npos) {
        return WeightRole::Norm;
    }
    if (name.find("embed") != std::string::npos) {
        return WeightRole::Embed;
    }
    if (name.find("deconv") != std::string::npos) {
        return WeightRole::Deconv2D;
    }
    if (name.find("input_proj") != std::string::npos || name.find("const_embed.proj") != std::string::npos) {
        return WeightRole::Conv2D;
    }
    return WeightRole::Linear;
}

}  // namespace

WeightCatalog::WeightCatalog() = default;

std::size_t WeightSpec::bytes() const {
    return element_count(shape) * dtype_size(dtype);
}

std::size_t PackedWeightSpec::bytes() const {
    return element_count(packed_shape) * dtype_size(dtype);
}

void WeightCatalog::add(WeightSpec spec) {
    if (spec.filename.empty()) {
        spec.filename = filename_from_logical_name(spec.logical_name);
    }
    if (spec.role == WeightRole::Unknown) {
        spec.role = infer_role(spec.logical_name);
    }
    if (index_by_name_.find(spec.logical_name) != index_by_name_.end()) {
        throw std::invalid_argument("duplicate weight logical name: " + spec.logical_name);
    }
    index_by_name_[spec.logical_name] = specs_.size();
    specs_.push_back(std::move(spec));
}

const WeightSpec& WeightCatalog::get(const std::string& logical_name) const {
    const auto it = index_by_name_.find(logical_name);
    if (it == index_by_name_.end()) {
        throw std::out_of_range("unknown weight: " + logical_name);
    }
    return specs_.at(it->second);
}

bool WeightCatalog::contains(const std::string& logical_name) const {
    return index_by_name_.find(logical_name) != index_by_name_.end();
}

std::vector<WeightSpec> WeightCatalog::by_prefix(const std::string& prefix) const {
    std::vector<WeightSpec> result;
    for (const auto& spec : specs_) {
        if (spec.logical_name.rfind(prefix, 0) == 0) {
            result.push_back(spec);
        }
    }
    return result;
}

WeightCatalog WeightCatalog::make_default_9km_catalog() {
    WeightCatalog catalog;

    catalog.add({"decoder.patch_embed.input_proj.weight", "decoder_patch_embed_input_proj_weight.bin", DType::BF16, Layout::Unknown, WeightRole::Conv2D, dims({StaticConfig::kHidden, StaticConfig::kInputChannels, 9, 9})});
    catalog.add({"decoder.patch_embed.input_proj.bias", "decoder_patch_embed_input_proj_bias.bin", DType::BF16, Layout::Vector, WeightRole::Bias, dims({StaticConfig::kHidden})});
    catalog.add({"decoder.patch_embed.norm.weight", "decoder_patch_embed_norm_weight.bin", DType::BF16, Layout::Vector, WeightRole::Norm, dims({StaticConfig::kHidden})});

    catalog.add({"decoder.const_embed.proj.weight", "decoder_const_embed_proj_weight.bin", DType::BF16, Layout::Unknown, WeightRole::Conv2D, dims({StaticConfig::kHidden, StaticConfig::kConstChannels, 9, 9})});
    catalog.add({"decoder.const_embed.proj.bias", "decoder_const_embed_proj_bias.bin", DType::BF16, Layout::Vector, WeightRole::Bias, dims({StaticConfig::kHidden})});
    catalog.add({"decoder.const_embed.norm.weight", "decoder_const_embed_norm_weight.bin", DType::BF16, Layout::Vector, WeightRole::Norm, dims({StaticConfig::kHidden})});

    const char* time_names[] = {"step", "hour", "doy"};
    for (const auto* name : time_names) {
        const std::string prefix = std::string("decoder.") + name + "_embed.mlp.";
        catalog.add({prefix + "0.weight", filename_from_logical_name(prefix + "0.weight"), DType::BF16, Layout::Unknown, WeightRole::Embed, dims({StaticConfig::kHidden, 32})});
        catalog.add({prefix + "0.bias", filename_from_logical_name(prefix + "0.bias"), DType::BF16, Layout::Vector, WeightRole::Bias, dims({StaticConfig::kHidden})});
        catalog.add({prefix + "2.weight", filename_from_logical_name(prefix + "2.weight"), DType::BF16, Layout::Unknown, WeightRole::Embed, dims({StaticConfig::kHidden, StaticConfig::kHidden})});
        catalog.add({prefix + "2.bias", filename_from_logical_name(prefix + "2.bias"), DType::BF16, Layout::Vector, WeightRole::Bias, dims({StaticConfig::kHidden})});
        catalog.add({prefix + "0.weight.transposed", filename_from_logical_name(prefix + "0.weight") + ".transposed", DType::BF16, Layout::Unknown, WeightRole::Embed, dims({32, StaticConfig::kHidden})});
        catalog.add({prefix + "2.weight.transposed", filename_from_logical_name(prefix + "2.weight") + ".transposed", DType::BF16, Layout::Unknown, WeightRole::Embed, dims({StaticConfig::kHidden, StaticConfig::kHidden})});
    }

    for (int layer = 0; layer < StaticConfig::kBlocks; ++layer) {
        const std::string prefix = "decoder.layers." + std::to_string(layer) + ".";
        const std::string file_prefix = "decoder_layers_" + std::to_string(layer) + "_";

        catalog.add({prefix + "norm1.weight", file_prefix + "norm1_weight.bin", DType::BF16, Layout::Vector, WeightRole::Norm, dims({StaticConfig::kHidden})});
        catalog.add({prefix + "norm2.weight", file_prefix + "norm2_weight.bin", DType::BF16, Layout::Vector, WeightRole::Norm, dims({StaticConfig::kHidden})});
        catalog.add({prefix + "adaln.1.weight", file_prefix + "adaln_1_weight.bin", DType::BF16, Layout::Unknown, WeightRole::Linear, dims({4 * StaticConfig::kHidden, StaticConfig::kHidden})});
        catalog.add({prefix + "adaln.1.bias", file_prefix + "adaln_1_bias.bin", DType::BF16, Layout::Vector, WeightRole::Bias, dims({4 * StaticConfig::kHidden})});

        const char* attn_names[] = {"wq", "wk", "wv", "wo"};
        for (const auto* attn : attn_names) {
            const std::string logical = prefix + "attn." + attn + ".weight";
            const std::string filename = file_prefix + "attn_" + attn + "_weight.bin";
            catalog.add({logical, filename, DType::BF16, Layout::Unknown, WeightRole::Linear, dims({StaticConfig::kHidden, StaticConfig::kHidden})});
            catalog.add({logical + ".transposed", filename + ".transposed", DType::BF16, Layout::Unknown, WeightRole::Linear, dims({StaticConfig::kHidden, StaticConfig::kHidden})});
        }

        catalog.add({prefix + "mlp.w1.weight", file_prefix + "mlp_w1_weight.bin", DType::BF16, Layout::Unknown, WeightRole::Linear, dims({StaticConfig::kFfnHidden, StaticConfig::kHidden})});
        catalog.add({prefix + "mlp.w2.weight", file_prefix + "mlp_w2_weight.bin", DType::BF16, Layout::Unknown, WeightRole::Linear, dims({StaticConfig::kHidden, StaticConfig::kFfnHidden})});
        catalog.add({prefix + "mlp.w3.weight", file_prefix + "mlp_w3_weight.bin", DType::BF16, Layout::Unknown, WeightRole::Linear, dims({StaticConfig::kFfnHidden, StaticConfig::kHidden})});
        catalog.add({prefix + "mlp.w1.weight.transposed", file_prefix + "mlp_w1_weight.bin.transposed", DType::BF16, Layout::Unknown, WeightRole::Linear, dims({StaticConfig::kHidden, StaticConfig::kFfnHidden})});
        catalog.add({prefix + "mlp.w2.weight.transposed", file_prefix + "mlp_w2_weight.bin.transposed", DType::BF16, Layout::Unknown, WeightRole::Linear, dims({StaticConfig::kFfnHidden, StaticConfig::kHidden})});
        catalog.add({prefix + "mlp.w3.weight.transposed", file_prefix + "mlp_w3_weight.bin.transposed", DType::BF16, Layout::Unknown, WeightRole::Linear, dims({StaticConfig::kHidden, StaticConfig::kFfnHidden})});
        catalog.add({prefix + "adaln.1.weight.transposed", file_prefix + "adaln_1_weight.bin.transposed", DType::BF16, Layout::Unknown, WeightRole::Linear, dims({StaticConfig::kHidden, 4 * StaticConfig::kHidden})});
    }

    catalog.add({"decoder.norm_layer.scale_shift.1.weight", "decoder_norm_layer_scale_shift_1_weight.bin", DType::BF16, Layout::Unknown, WeightRole::Linear, dims({2 * StaticConfig::kHidden, StaticConfig::kHidden})});
    catalog.add({"decoder.norm_layer.scale_shift.1.bias", "decoder_norm_layer_scale_shift_1_bias.bin", DType::BF16, Layout::Vector, WeightRole::Bias, dims({2 * StaticConfig::kHidden})});
    catalog.add({"decoder.norm_layer.scale_shift.1.weight.transposed", "decoder_norm_layer_scale_shift_1_weight.bin.transposed", DType::BF16, Layout::Unknown, WeightRole::Linear, dims({StaticConfig::kHidden, 2 * StaticConfig::kHidden})});

    catalog.add({"decoder.pred_layer.upper_head.deconv.weight", "decoder_pred_layer_upper_head_deconv_weight.bin", DType::BF16, Layout::Unknown, WeightRole::Deconv2D, dims({StaticConfig::kHidden, 65, 12, 12})});
    catalog.add({"decoder.pred_layer.upper_head.deconv.bias", "decoder_pred_layer_upper_head_deconv_bias.bin", DType::BF16, Layout::Vector, WeightRole::Bias, dims({65})});
    catalog.add({"decoder.pred_layer.lower_head.deconv.weight", "decoder_pred_layer_lower_head_deconv_weight.bin", DType::BF16, Layout::Unknown, WeightRole::Deconv2D, dims({StaticConfig::kHidden, 20, 12, 12})});
    catalog.add({"decoder.pred_layer.lower_head.deconv.bias", "decoder_pred_layer_lower_head_deconv_bias.bin", DType::BF16, Layout::Vector, WeightRole::Bias, dims({20})});

    return catalog;
}

WeightStore::WeightStore(std::filesystem::path root, WeightCatalog catalog)
    : root_(std::move(root)), catalog_(std::move(catalog)) {}

std::filesystem::path WeightStore::path_for(const WeightSpec& spec) const {
    const auto subdir = spec.dtype == DType::F32 ? "weights_f32" : "weights";
    return root_ / subdir / spec.filename;
}

LoadedWeight WeightStore::load(const std::string& logical_name) const {
    const auto& spec = catalog_.get(logical_name);
    const auto path = path_for(spec);
    const auto expected = spec.bytes();

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("failed to open weight file " + path.string());
    }
    const auto file_size = static_cast<std::size_t>(in.tellg());
    if (file_size != expected) {
        std::ostringstream msg;
        msg << "weight size mismatch for " << path << ": expected " << expected << ", got " << file_size;
        throw std::runtime_error(msg.str());
    }
    in.seekg(0, std::ios::beg);
    std::vector<std::byte> data(expected);
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!in) {
        throw std::runtime_error("failed to read weight file " + path.string());
    }
    return LoadedWeight{spec, std::move(data)};
}

bool WeightStore::exists(const std::string& logical_name) const {
    const auto& spec = catalog_.get(logical_name);
    return std::filesystem::exists(path_for(spec));
}

void WeightStore::validate_available(const std::vector<std::string>& logical_names) const {
    for (const auto& name : logical_names) {
        if (!exists(name)) {
            throw std::runtime_error("missing weight " + name + " at " + path_for(catalog_.get(name)).string());
        }
    }
}

void PackedWeightManifest::add(PackedWeightSpec spec) {
    if (spec.packed_name.empty() || spec.packed_filename.empty()) {
        throw std::invalid_argument("packed weight name and filename are required");
    }
    specs_.push_back(std::move(spec));
}

void PackedWeightManifest::write_text(const std::filesystem::path& path) const {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("failed to open packed manifest " + path.string());
    }

    out << "# FuxiNova packed weight manifest v0\n";
    out << "# This file is generated metadata. It does not rename canonical .bin weights.\n\n";
    for (const auto& spec : specs_) {
        out << "[[packed_weight]]\n";
        out << "name=" << spec.packed_name << "\n";
        out << "file=" << spec.packed_filename << "\n";
        out << "kind=" << to_string(spec.kind) << "\n";
        out << "dtype=" << to_string(spec.dtype) << "\n";
        out << "layout=" << to_string(spec.layout) << "\n";
        out << "consumer_kernel=" << spec.consumer_kernel << "\n";
        out << "pack_script=" << spec.pack_script << "\n";
        out << "shape=";
        for (std::size_t i = 0; i < spec.packed_shape.size(); ++i) {
            if (i != 0) {
                out << "x";
            }
            out << spec.packed_shape[i];
        }
        out << "\n";
        out << "sources=";
        for (std::size_t i = 0; i < spec.source_logical_names.size(); ++i) {
            if (i != 0) {
                out << ",";
            }
            out << spec.source_logical_names[i];
        }
        out << "\n";
        out << "notes=" << spec.notes << "\n\n";
    }
}

PackedWeightManifest PackedWeightManifest::make_initial_qkv_ffn_manifest() {
    PackedWeightManifest manifest;
    for (int layer = 0; layer < StaticConfig::kBlocks; ++layer) {
        const std::string prefix = "decoder.layers." + std::to_string(layer) + ".";
        const std::string file_prefix = "decoder_layers_" + std::to_string(layer) + "_";

        manifest.add(PackedWeightSpec{
            prefix + "attn.qkv.weight.packed",
            file_prefix + "attn_qkv_weight.smeb2way.pack",
            PackedWeightKind::FusedQKV,
            DType::BF16,
            Layout::SmeB2Way,
            dims({StaticConfig::kHidden, 3 * StaticConfig::kHidden}),
            {
                prefix + "attn.wq.weight.transposed",
                prefix + "attn.wk.weight.transposed",
                prefix + "attn.wv.weight.transposed",
            },
            "qkv_v1_direct_packed_writer",
            "tools/pack_weights.py --kind fused_qkv",
            "Initial metadata only; real SME B-side order is defined by the pack script.",
        });

        manifest.add(PackedWeightSpec{
            prefix + "attn.wo.weight.packed",
            file_prefix + "attn_wo_weight.smeb2way.pack",
            PackedWeightKind::SmeB2Way,
            DType::BF16,
            Layout::SmeB2Way,
            dims({StaticConfig::kHidden, StaticConfig::kHidden}),
            {prefix + "attn.wo.weight.transposed"},
            "wo_gemm",
            "tools/pack_weights.py --kind sme_b",
            "Initial metadata only.",
        });

        manifest.add(PackedWeightSpec{
            prefix + "mlp.w1w3.weight.packed",
            file_prefix + "mlp_w1w3_weight.smeb2way.pack",
            PackedWeightKind::FusedQKV,
            DType::BF16,
            Layout::SmeB2Way,
            dims({StaticConfig::kHidden, 2 * StaticConfig::kFfnHidden}),
            {
                prefix + "mlp.w1.weight.transposed",
                prefix + "mlp.w3.weight.transposed",
            },
            "ffn_w1w3_gemm",
            "tools/pack_weights.py --kind fused_w1w3",
            "Fused W1/W3 metadata for future combined read path.",
        });

        manifest.add(PackedWeightSpec{
            prefix + "mlp.w2.weight.packed",
            file_prefix + "mlp_w2_weight.smeb2way.pack",
            PackedWeightKind::SmeB2Way,
            DType::BF16,
            Layout::SmeB2Way,
            dims({StaticConfig::kFfnHidden, StaticConfig::kHidden}),
            {prefix + "mlp.w2.weight.transposed"},
            "ffn_w2_gemm",
            "tools/pack_weights.py --kind sme_b",
            "Initial metadata only.",
        });
    }
    return manifest;
}

std::string to_string(WeightRole role) {
    switch (role) {
        case WeightRole::Unknown:
            return "Unknown";
        case WeightRole::Linear:
            return "Linear";
        case WeightRole::Conv2D:
            return "Conv2D";
        case WeightRole::Deconv2D:
            return "Deconv2D";
        case WeightRole::Bias:
            return "Bias";
        case WeightRole::Norm:
            return "Norm";
        case WeightRole::Embed:
            return "Embed";
    }
    return "Unknown";
}

std::string to_string(PackedWeightKind kind) {
    switch (kind) {
        case PackedWeightKind::None:
            return "None";
        case PackedWeightKind::SmeB2Way:
            return "SmeB2Way";
        case PackedWeightKind::FusedQKV:
            return "Fused";
    }
    return "Unknown";
}

}  // namespace fuxi_nova
