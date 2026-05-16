#include "fuxi_nova/debug_dump.h"
#include "fuxi_nova/kernel_backend.h"
#include "fuxi_nova/memory_plan.h"
#include "fuxi_nova/static_config.h"

#include <cstdint>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    using namespace fuxi_nova;

    const bool include_large_buffers = argc > 1 && std::string(argv[1]) == "--large";

    auto plan = make_stage1_default_memory_plan(include_large_buffers);
    plan.allocate_all();

    auto* embed = static_cast<std::uint16_t*>(plan.get(BufferId::Embed));
    for (int i = 0; i < StaticConfig::kHidden; ++i) {
        embed[i] = static_cast<std::uint16_t>(i & 0xffff);
    }

    DebugDumper dumper("dump");
    const auto dump_path = dumper.dump(DumpRequest{
        "000_stage1",
        "embed",
        plan.view(BufferId::Embed),
        0,
        0,
        true,
    });

    BackendConfig backends;
    backends.qkv = KernelBackend::Reference;
    backends.attention = KernelBackend::Reference;
    backends.ffn = KernelBackend::Reference;

    std::cout << "FuxiNova Stage1 smoke ok\n";
    std::cout << "kBlocks=" << StaticConfig::kBlocks << "\n";
    std::cout << "hidden bytes bf16=" << bytes_hidden_bf16() << "\n";
    std::cout << "memory total bytes=" << plan.total_bytes() << "\n";
    std::cout << "memory HBM bytes=" << plan.total_bytes(MemoryTier::HBM) << "\n";
    std::cout << "qkv backend=" << to_string(backends.qkv) << "\n";
    std::cout << "dump=" << dump_path << "\n";

    return 0;
}

