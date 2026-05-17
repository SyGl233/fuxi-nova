#include "fuxi_nova/static_config.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kWindowsTotal = fuxi_nova::StaticConfig::kWindows;
constexpr int kValidTokens = fuxi_nova::StaticConfig::kWindowTokens;
constexpr int kPaddedTokens = fuxi_nova::StaticConfig::kWindowTokensPadded;
constexpr int kHeads = fuxi_nova::StaticConfig::kHeads;
constexpr int kHeadDim = fuxi_nova::StaticConfig::kHeadDim;
constexpr std::size_t kAlignment = 64;
volatile double g_sink = 0.0;

struct PaddedSum {
    alignas(64) double value = 0.0;
};

class ThreadTeam {
public:
    explicit ThreadTeam(int threads)
        : threads_(std::max(1, threads)) {
        if (threads_ == 1) {
            return;
        }

        workers_.reserve(static_cast<std::size_t>(threads_));
        for (int tid = 0; tid < threads_; ++tid) {
            workers_.emplace_back([this, tid]() {
                worker_loop(tid);
            });
        }
    }

    ThreadTeam(const ThreadTeam&) = delete;
    ThreadTeam& operator=(const ThreadTeam&) = delete;

    ~ThreadTeam() {
        if (threads_ == 1) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            ++generation_;
        }
        cv_start_.notify_all();
        for (std::thread& worker : workers_) {
            worker.join();
        }
    }

    void run(std::size_t work_items, const std::function<void(int, std::size_t, std::size_t)>& fn) {
        if (threads_ == 1) {
            fn(0, 0, work_items);
            return;
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            work_items_ = work_items;
            task_ = fn;
            finished_ = 0;
            ++generation_;
        }
        cv_start_.notify_all();

        std::unique_lock<std::mutex> lock(mutex_);
        cv_done_.wait(lock, [this]() {
            return finished_ == threads_;
        });
    }

private:
    void worker_loop(int tid) {
        int seen_generation = 0;
        while (true) {
            std::function<void(int, std::size_t, std::size_t)> task;
            std::size_t begin = 0;
            std::size_t end = 0;
            int current_generation = 0;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_start_.wait(lock, [this, seen_generation]() {
                    return stop_ || generation_ != seen_generation;
                });
                if (stop_) {
                    return;
                }
                current_generation = generation_;
                task = task_;
                begin = (work_items_ * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(threads_);
                end = (work_items_ * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(threads_);
            }

            task(tid, begin, end);

            {
                std::lock_guard<std::mutex> lock(mutex_);
                ++finished_;
                if (finished_ == threads_) {
                    cv_done_.notify_one();
                }
            }
            seen_generation = current_generation;
        }
    }

    int threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::function<void(int, std::size_t, std::size_t)> task_;
    std::size_t work_items_ = 0;
    int generation_ = 0;
    int finished_ = 0;
    bool stop_ = false;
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

template <typename T>
T* alloc_aligned(std::size_t count, const char* name) {
    void* ptr = nullptr;
    const std::size_t bytes = count * sizeof(T);
    if (posix_memalign(&ptr, kAlignment, bytes) != 0 || ptr == nullptr) {
        std::cerr << "posix_memalign failed for " << name
                  << " count=" << count
                  << " bytes=" << bytes << "\n";
        std::abort();
    }
    return static_cast<T*>(ptr);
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

void run_stream_bench(std::size_t mib_per_array, int threads, int repeat, int warmup) {
    const std::size_t bytes_per_array = mib_per_array * 1024ULL * 1024ULL;
    const std::size_t elements = std::max<std::size_t>(1, bytes_per_array / sizeof(double));
    const std::size_t actual_bytes = elements * sizeof(double);

    double* a = alloc_aligned<double>(elements, "stream A");
    double* b = alloc_aligned<double>(elements, "stream B");
    double* c = alloc_aligned<double>(elements, "stream C");
    ThreadTeam team(threads);
    std::vector<PaddedSum> sums(static_cast<std::size_t>(threads));

    std::cout << "\nSTREAM-like bandwidth:\n";
    std::cout << "  per_array=" << mib_string(actual_bytes)
              << " elements=" << elements
              << " total_alloc=" << mib_string(actual_bytes * 3) << "\n";
    std::cout << "  First-touch initialization uses the same thread team.\n";

    team.run(elements, [&](int, std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            a[i] = 1.0;
            b[i] = 2.0;
            c[i] = 3.0;
        }
    });

    const double fill_ms = bench_loop(warmup, repeat, [&]() {
        team.run(elements, [&](int, std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                a[i] = 4.0;
            }
        });
    });
    print_bandwidth_line("fill_write_a", fill_ms, static_cast<double>(actual_bytes));

    const double copy_ms = bench_loop(warmup, repeat, [&]() {
        team.run(elements, [&](int, std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                b[i] = a[i];
            }
        });
    });
    print_bandwidth_line("copy_a_to_b", copy_ms, static_cast<double>(2 * actual_bytes));

    const double scale_ms = bench_loop(warmup, repeat, [&]() {
        team.run(elements, [&](int, std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                b[i] = 1.000001 * a[i];
            }
        });
    });
    print_bandwidth_line("scale_a_to_b", scale_ms, static_cast<double>(2 * actual_bytes));

    const double triad_ms = bench_loop(warmup, repeat, [&]() {
        team.run(elements, [&](int, std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                a[i] = b[i] + 1.000001 * c[i];
            }
        });
    });
    print_bandwidth_line("triad_b_c_to_a", triad_ms, static_cast<double>(3 * actual_bytes));

    const double read_ms = bench_loop(warmup, repeat, [&]() {
        team.run(elements, [&](int tid, std::size_t begin, std::size_t end) {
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

    std::free(a);
    std::free(b);
    std::free(c);
}

void fill_u16(std::uint16_t* data, std::size_t count, std::uint32_t seed, ThreadTeam& team) {
    team.run(count, [&](int, std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            std::uint32_t x = static_cast<std::uint32_t>(i);
            x ^= seed * 0x9E3779B9U;
            x = x * 1664525U + 1013904223U;
            data[i] = static_cast<std::uint16_t>(x >> 16);
        }
    });
}

void run_qkv_layout_bench(int windows, int threads, int repeat, int warmup) {
    if (windows <= 0) {
        std::cout << "\nQKV layout pack skipped because layout_windows=0.\n";
        return;
    }
    windows = std::min(windows, kWindowsTotal);

    const std::size_t compact_count = compact_elements(windows);
    const std::size_t packed_count = packed_elements(windows);
    const std::size_t compact_bytes_one = compact_count * sizeof(std::uint16_t);
    const std::size_t packed_bytes_one = packed_count * sizeof(std::uint16_t);

    std::uint16_t* q = alloc_aligned<std::uint16_t>(compact_count, "compact Q");
    std::uint16_t* k = alloc_aligned<std::uint16_t>(compact_count, "compact K");
    std::uint16_t* v = alloc_aligned<std::uint16_t>(compact_count, "compact V");
    std::uint16_t* qp = alloc_aligned<std::uint16_t>(packed_count, "packed Q");
    std::uint16_t* kp = alloc_aligned<std::uint16_t>(packed_count, "packed K");
    std::uint16_t* vp = alloc_aligned<std::uint16_t>(packed_count, "packed V");
    ThreadTeam team(threads);

    std::cout << "\nQKV bf16 layout-copy bandwidth:\n";
    std::cout << "  shape: windows=" << windows
              << " valid_tokens=" << kValidTokens
              << " padded_tokens=" << kPaddedTokens
              << " heads=" << kHeads
              << " head_dim=" << kHeadDim << "\n";
    std::cout << "  compact_one=" << mib_string(compact_bytes_one)
              << " packed_one=" << mib_string(packed_bytes_one)
              << " total_alloc=" << mib_string(3 * (compact_bytes_one + packed_bytes_one)) << "\n";
    std::cout << "  This kernel mirrors Stage3.4-A pack only: compact [window,token,head,dim]"
              << " -> packed [window,head,token,dim].\n";

    fill_u16(q, compact_count, 101, team);
    fill_u16(k, compact_count, 211, team);
    fill_u16(v, compact_count, 307, team);

    const double pack_ms = bench_loop(warmup, repeat, [&]() {
        team.run(static_cast<std::size_t>(windows), [&](int, std::size_t begin, std::size_t end) {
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

    std::free(q);
    std::free(k);
    std::free(v);
    std::free(qp);
    std::free(kp);
    std::free(vp);
}

int parse_int_arg(int argc, char** argv, int index, int default_value, int min_value) {
    if (argc <= index) {
        return default_value;
    }
    return std::max(min_value, std::atoi(argv[index]));
}

}  // namespace

int main(int argc, char** argv) {
    const int default_threads = std::max(1U, std::thread::hardware_concurrency());
    const int mib_per_array = parse_int_arg(argc, argv, 1, 512, 1);
    int threads = parse_int_arg(argc, argv, 2, default_threads, 1);
    const int repeat = parse_int_arg(argc, argv, 3, 10, 1);
    const int warmup = parse_int_arg(argc, argv, 4, 2, 0);
    const int layout_windows = parse_int_arg(argc, argv, 5, kWindowsTotal, 0);

    std::cout << "FuxiNova memory bandwidth bench\n";
    std::cout << "purpose: isolate target-machine memory bandwidth from SME/KBLAS/layout code\n";
    std::cout << "argv: [stream_mib_per_array=512] [threads=hardware] [repeat=10] [warmup=2] [layout_windows=128]\n";
    std::cout << "config: stream_mib_per_array=" << mib_per_array
              << " threads=" << threads
              << " repeat=" << repeat
              << " warmup=" << warmup
              << " layout_windows=" << layout_windows << "\n";

    run_stream_bench(static_cast<std::size_t>(mib_per_array), threads, repeat, warmup);
    run_qkv_layout_bench(layout_windows, threads, repeat, warmup);

    std::cout << "\ng_sink=" << std::fixed << std::setprecision(6) << g_sink << "\n";
    return 0;
}
