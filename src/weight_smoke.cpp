#include "fuxi_nova/static_config.h"
#include "fuxi_nova/weight_store.h"

#include <iostream>

int main() {
    using namespace fuxi_nova;

    const auto catalog = WeightCatalog::make_default_9km_catalog();
    const auto& q = catalog.get("decoder.layers.0.attn.wq.weight.transposed");
    const auto& w1 = catalog.get("decoder.layers.0.mlp.w1.weight.transposed");
    const auto& deconv = catalog.get("decoder.pred_layer.upper_head.deconv.weight");

    auto manifest = PackedWeightManifest::make_initial_qkv_ffn_manifest();
    manifest.write_text("packed_weights/manifest.txt");

    std::cout << "FuxiNova Stage2 weight smoke ok\n";
    std::cout << "catalog weights=" << catalog.specs().size() << "\n";
    std::cout << "q0 file=" << q.filename << " bytes=" << q.bytes() << "\n";
    std::cout << "w1 transposed file=" << w1.filename << " bytes=" << w1.bytes() << "\n";
    std::cout << "upper deconv file=" << deconv.filename << " bytes=" << deconv.bytes() << "\n";
    std::cout << "packed specs=" << manifest.specs().size() << "\n";
    std::cout << "blocks=" << StaticConfig::kBlocks << "\n";

    return 0;
}

