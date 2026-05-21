#include "fuxi_nova/static_config.h"
#include "fuxi_nova/runtime_allocator.h"
#include "fuxi_nova/thread_team.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kWindowsTotal = fuxi_nova::StaticConfig::kWindows;
constexpr int kValidTokens = fuxi_nova::StaticConfig::kWindowTokens;
constexpr int kPaddedTokens = fuxi_nova::StaticConfig::kWindowTokensPadded;
constexpr int kHeads = fuxi_nova::StaticConfig::kHeads;
constexpr int kHeadDim = fuxi_nova::StaticConfig::kHeadDim;
constexpr std::size_t kAlignment = 64;
volatile double g_sink = 0.0;
using ThreadTeam = fuxi_nova::ThreadTeam;

struct PaddedSum {
    alignas(64) double value = 0.0;
};

enum class AllocationMode {
    Posix,
    DDR,
    HBM,
};

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::string mib_string(std::size_t bytes) {
    const double mib = static_cast<double>(bytes) / (1024.0 * 1024.0);
    std::ostringstream out;
    out << std::fixed << std::setprecision(3) << mib << " MiB";
    return out.str();
}

const char* allocation_mode_name(AllocationMode mode) {
    switch (mode) {
        case AllocationMode::Posix:
            return "posix";
        case AllocationMode::DDR:
            return "ddr";
        case AllocationMode::HBM:
            return "hbm";
    }
    return "unknown";
}

AllocationMode parse_allocation_mode(const std::string& text) {
    if (text == "posix") {
        return AllocationMode::Posix;
    }
    if (text == "ddr") {
        return AllocationMode::DDR;
    }
    if (text == "hbm") {
        return AllocationMode::HBM;
    }
    throw std::invalid_argument("allocation mode must be one of: posix, ddr, hbm");
}

int parse_numa_arg(int argc, char** argv, int index, int default_value) {
    if (argc <= index) {
        return default_value;
    }
    return std::atoi(argv[index]);
}

template <typename Fn>
void run_team(ThreadTeam& team, std::size_t work_items, Fn&& fn) {
    const int partitions = std::max(1, team.size());
    // ThreadTeam intentionally uses int-sized work item counts because production
    // stages dispatch small block counts. Memory bandwidth loops can have tens
    // of millions of elements, so dispatch by thread slots and compute the
    // large element ranges in size_t here.
    team.run_indexed(partitions, [&](int tid, int slot_begin, int slot_end) {
        for (int slot = slot_begin; slot < slot_end; ++slot) {
            const std::size_t begin =
                (work_items * static_cast<std::size_t>(slot)) / static_cast<std::size_t>(partitions);
            const std::size_t end =
                (work_items * static_cast<std::size_t>(slot + 1)) / static_cast<std::size_t>(partitions);
            fn(tid, begin, end);
        }
    });
}

template <typename T>
fuxi_nova::RuntimeBuffer<T> alloc_buffer(
    std::size_t count,
    AllocationMode mode,
    int numa_node,
    const char* name) {
    const std::size_t bytes = count * sizeof(T);
    if (mode == AllocationMode::Posix) {
        auto buffer = fuxi_nova::RuntimeBuffer<T>(
            count, fuxi_nova::RuntimeMemoryTier::DDR, -1, kAlignment);
        std::cout << "  alloc " << name << ": mode=posix bytes=" << bytes
                  << " numa_backed=" << buffer.numa_backed() << "\n";
        return buffer;
    }
    if (numa_node < 0) {
        throw std::invalid_argument("ddr/hbm allocation mode requires numa_node >= 0");
    }
    const fuxi_nova::RuntimeMemoryTier tier =
        (mode == AllocationMode::HBM) ? fuxi_nova::RuntimeMemoryTier::HBM
                                      : fuxi_nova::RuntimeMemoryTier::DDR;
    auto buffer = fuxi_nova::RuntimeBuffer<T>(count, tier, numa_node, kAlignment);
    std::cout << "  alloc " << name << ": mode=" << allocation_mode_name(mode)
              << " bytes=" << bytes
              << " numa_node=" << buffer.numa_node()
              << " numa_backed=" << buffer.numa_backed() << "\n";
    return buffer;
}

std::string proc_status_value(const char* key) {
#if defined(__linux__)
    std::ifstream in("/proc/self/status");
    std::string line;
    const std::string prefix = std::string(key) + ":";
    while (std::getline(in, line)) {
        if (line.rfind(prefix, 0) == 0) {
            const std::size_t first = line.find_first_not_of(" \t", prefix.size());
            return first == std::string::npos ? std::string() : line.substr(first);
        }
    }
#else
    (void)key;
#endif
    return "unavailable";
}

int current_cpu() {
#if defined(__linux__)
    return sched_getcpu();
#else
    return -1;
#endif
}

template <typename Fn>
double bench_loop(int warmup, int repeat, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }

    double total_ms = 0.0;
    for (int i = 0; i < repeat; ++i) {
        const auto begin = Clock::now();
        fn();
        const auto end = Clock::now();
        total_ms += elapsed_ms(begin, end);
    }
    return total_ms / static_cast<double>(repeat);
}

void print_bandwidth_line(const char* name, double avg_ms, double bytes) {
    const double gbps = bytes / (avg_ms * 1.0e6);
    const double gibps = bytes / (avg_ms * 1024.0 * 1024.0);
    std::cout << "  " << std::left << std::setw(24) << name
              << std::right << std::fixed << std::setprecision(6)
              << avg_ms << " ms"
              << "  " << std::setw(10) << std::setprecision(3) << gbps << " GB/s"
              << "  " << std::setw(10) << std::setprecision(3) << gibps << " GiB/s"
              << "\n";
}

std::size_t compact_index(int window, int token, int head, int dim) {
    return (((static_cast<std::size_t>(window) * kValidTokens + static_cast<std::size_t>(token)) *
             static_cast<std::size_t>(kHeads) +
             static_cast<std::size_t>(head)) *
            static_cast<std::size_t>(kHeadDim)) +
           static_cast<std::size_t>(dim);
}

std::size_t packed_index(int window, int head, int token, int dim) {
    return (((static_cast<std::size_t>(window) * kHeads + static_cast<std::size_t>(head)) *
             static_cast<std::size_t>(kPaddedTokens) +
             static_cast<std::size_t>(token)) *
            static_cast<std::size_t>(kHeadDim)) +
           static_cast<std::size_t>(dim);
}

std::size_t compact_elements(int windows) {
    return static_cast<std::size_t>(windows) * kValidTokens * kHeads * kHeadDim;
}

std::size_t packed_elements(int windows) {
    return static_cast<std::size_t>(windows) * kHeads * kPaddedTokens * kHeadDim;
}

void pack_one_attention_layout(
    const std::uint16_t* compact,
    std::uint16_t* packed,
    int window_begin,
    int window_end) {
    for (int window = window_begin; window < window_end; ++window) {
        for (int head = 0; head < kHeads; ++head) {
            for (int token = 0; token < kValidTokens; ++token) {
                const std::uint16_t* src = compact + compact_index(window, token, head, 0);
                std::uint16_t* dst = packed + packed_index(window, head, token, 0);
                std::memcpy(dst, src, static_cast<std::size_t>(kHeadDim) * sizeof(std::uint16_t));
            }
            std::uint16_t* pad = packed + packed_index(window, head, kValidTokens, 0);
            const std::size_t pad_values = static_cast<std::size_t>(kPaddedTokens - kValidTokens) * kHeadDim;
            std::memset(pad, 0, pad_values * sizeof(std::uint16_t));
        }
    }
}

void run_stream_bench(
    std::size_t mib_per_array,
    int threads,
    int repeat,
    int warmup,
    AllocationMode mode,
    int numa_node,
    ThreadTeam& team) {
    const std::size_t bytes_per_array = mib_per_array * 1024ULL * 1024ULL;
    const std::size_t elements = std::max<std::size_t>(1, bytes_per_array / sizeof(double));
    const std::size_t actual_bytes = elements * sizeof(double);

    auto a_buf = alloc_buffer<double>(elements, mode, numa_node, "stream A");
    auto b_buf = alloc_buffer<double>(elements, mode, numa_node, "stream B");
    auto c_buf = alloc_buffer<double>(elements, mode, numa_node, "stream C");
    double* a = a_buf.data();
    double* b = b_buf.data();
    double* c = c_buf.data();
    std::vector<PaddedSum> sums(static_cast<std::size_t>(threads));

    std::cout << "\nSTREAM-like bandwidth:\n";
    std::cout << "  per_array=" << mib_string(actual_bytes)
              << " elements=" << elements
              << " total_alloc=" << mib_string(actual_bytes * 3) << "\n";
    std::cout << "  allocation_mode=" << allocation_mode_name(mode)
              << " numa_node=" << numa_node
              << " worker_pinning=" << team.worker_pinning_enabled()
              << " pin_map=" << team.worker_pin_map_string() << "\n";

    run_team(team, elements, [&](int, std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            a[i] = 1.0;
            b[i] = 2.0;
            c[i] = 3.0;
        }
    });

    const double fill_ms = bench_loop(warmup, repeat, [&]() {
        run_team(team, elements, [&](int, std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                a[i] = 4.0;
            }
        });
    });
    print_bandwidth_line("fill_write_a", fill_ms, static_cast<double>(actual_bytes));

    const double copy_ms = bench_loop(warmup, repeat, [&]() {
        run_team(team, elements, [&](int, std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                b[i] = a[i];
            }
        });
    });
    print_bandwidth_line("copy_a_to_b", copy_ms, static_cast<double>(2 * actual_bytes));

    const double scale_ms = bench_loop(warmup, repeat, [&]() {
        run_team(team, elements, [&](int, std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                b[i] = 1.000001 * a[i];
            }
        });
    });
    print_bandwidth_line("scale_a_to_b", scale_ms, static_cast<double>(2 * actual_bytes));

    const double triad_ms = bench_loop(warmup, repeat, [&]() {
        run_team(team, elements, [&](int, std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                a[i] = b[i] + 1.000001 * c[i];
            }
        });
    });
    print_bandwidth_line("triad_b_c_to_a", triad_ms, static_cast<double>(3 * actual_bytes));

    const double read_ms = bench_loop(warmup, repeat, [&]() {
        run_team(team, elements, [&](int tid, std::size_t begin, std::size_t end) {
            double local = 0.0;
            for (std::size_t i = begin; i < end; ++i) {
                local += a[i];
            }
            sums[static_cast<std::size_t>(tid)].value = local;
        });
    });
    double sum = 0.0;
    for (const PaddedSum& slot : sums) {
        sum += slot.value;
    }
    g_sink += sum;
    print_bandwidth_line("read_sum_a", read_ms, static_cast<double>(actual_bytes));
}

void fill_u16(std::uint16_t* data, std::size_t count, std::uint32_t seed, ThreadTeam& team) {
    run_team(team, count, [&](int, std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            std::uint32_t x = static_cast<std::uint32_t>(i);
            x ^= seed * 0x9E3779B9U;
            x = x * 1664525U + 1013904223U;
            data[i] = static_cast<std::uint16_t>(x >> 16);
        }
    });
}

void run_qkv_layout_bench(
    int windows,
    int threads,
    int repeat,
    int warmup,
    AllocationMode mode,
    int numa_node,
    ThreadTeam& team) {
    if (windows <= 0) {
        std::cout << "\nQKV layout pack skipped because layout_windows=0.\n";
        return;
    }
    windows = std::min(windows, kWindowsTotal);

    const std::size_t compact_count = compact_elements(windows);
    const std::size_t packed_count = packed_elements(windows);
    const std::size_t compact_bytes_one = compact_count * sizeof(std::uint16_t);
    const std::size_t packed_bytes_one = packed_count * sizeof(std::uint16_t);

    auto q_buf = alloc_buffer<std::uint16_t>(compact_count, mode, numa_node, "compact Q");
    auto k_buf = alloc_buffer<std::uint16_t>(compact_count, mode, numa_node, "compact K");
    auto v_buf = alloc_buffer<std::uint16_t>(compact_count, mode, numa_node, "compact V");
    auto qp_buf = alloc_buffer<std::uint16_t>(packed_count, mode, numa_node, "packed Q");
    auto kp_buf = alloc_buffer<std::uint16_t>(packed_count, mode, numa_node, "packed K");
    auto vp_buf = alloc_buffer<std::uint16_t>(packed_count, mode, numa_node, "packed V");
    std::uint16_t* q = q_buf.data();
    std::uint16_t* k = k_buf.data();
    std::uint16_t* v = v_buf.data();
    std::uint16_t* qp = qp_buf.data();
    std::uint16_t* kp = kp_buf.data();
    std::uint16_t* vp = vp_buf.data();
    std::cout << "\nQKV bf16 layout-copy bandwidth:\n";
    std::cout << "  shape: windows=" << windows
              << " valid_tokens=" << kValidTokens
              << " padded_tokens=" << kPaddedTokens
              << " heads=" << kHeads
              << " head_dim=" << kHeadDim << "\n";
    std::cout << "  compact_one=" << mib_string(compact_bytes_one)
              << " packed_one=" << mib_string(packed_bytes_one)
              << " total_alloc=" << mib_string(3 * (compact_bytes_one + packed_bytes_one)) << "\n";
    std::cout << "  allocation_mode=" << allocation_mode_name(mode)
              << " numa_node=" << numa_node
              << " worker_pinning=" << team.worker_pinning_enabled()
              << " pin_map=" << team.worker_pin_map_string() << "\n";
    std::cout << "  This kernel mirrors Stage3.4-A pack only: compact [window,token,head,dim]"
              << " -> packed [window,head,token,dim].\n";

    fill_u16(q, compact_count, 101, team);
    fill_u16(k, compact_count, 211, team);
    fill_u16(v, compact_count, 307, team);

    const double pack_ms = bench_loop(warmup, repeat, [&]() {
        run_team(team, static_cast<std::size_t>(windows), [&](int, std::size_t begin, std::size_t end) {
            const int wb = static_cast<int>(begin);
            const int we = static_cast<int>(end);
            pack_one_attention_layout(q, qp, wb, we);
            pack_one_attention_layout(k, kp, wb, we);
            pack_one_attention_layout(v, vp, wb, we);
        });
    });

    const double bytes = static_cast<double>(3 * (compact_bytes_one + packed_bytes_one));
    print_bandwidth_line("qkv_pack3_bf16_layout", pack_ms, bytes);

    g_sink += static_cast<double>(qp[0]) + static_cast<double>(kp[packed_count / 2]) + static_cast<double>(vp[packed_count - 1]);
}

int parse_int_arg(int argc, char** argv, int index, int default_value, int min_value) {
    if (argc <= index) {
        return default_value;
    }
    return std::max(min_value, std::atoi(argv[index]));
}

}  // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    const int default_threads = std::max(1U, std::thread::hardware_concurrency());
    const int mib_per_array = parse_int_arg(argc, argv, 1, 512, 1);
    int threads = parse_int_arg(argc, argv, 2, default_threads, 1);
    const int repeat = parse_int_arg(argc, argv, 3, 10, 1);
    const int warmup = parse_int_arg(argc, argv, 4, 2, 0);
    const int layout_windows = parse_int_arg(argc, argv, 5, kWindowsTotal, 0);
    const AllocationMode allocation_mode =
        (argc > 6) ? parse_allocation_mode(argv[6]) : AllocationMode::Posix;
    const int numa_node = parse_numa_arg(argc, argv, 7, -1);

    std::cout << "FuxiNova memory bandwidth bench\n";
    std::cout << "purpose: isolate target-machine memory bandwidth from SME/KBLAS/layout code\n";
    std::cout << "argv: [stream_mib_per_array=512] [threads=hardware] [repeat=10] [warmup=2] [layout_windows=128] [alloc=posix|ddr|hbm] [numa_node=-1]\n";
    std::cout << "config: stream_mib_per_array=" << mib_per_array
              << " threads=" << threads
              << " repeat=" << repeat
              << " warmup=" << warmup
              << " layout_windows=" << layout_windows
              << " allocation_mode=" << allocation_mode_name(allocation_mode)
              << " numa_node=" << numa_node << "\n";
    std::cout << "runtime: numa_enabled=" << fuxi_nova::runtime_numa_enabled()
              << " current_cpu=" << current_cpu()
              << " cpus_allowed_list=" << proc_status_value("Cpus_allowed_list") << "\n";

    ThreadTeam team(threads);
    run_stream_bench(
        static_cast<std::size_t>(mib_per_array),
        threads,
        repeat,
        warmup,
        allocation_mode,
        numa_node,
        team);
    run_qkv_layout_bench(
        layout_windows,
        threads,
        repeat,
        warmup,
        allocation_mode,
        numa_node,
        team);

    std::cout << "\ng_sink=" << std::fixed << std::setprecision(6) << g_sink << "\n";
    return 0;
}
