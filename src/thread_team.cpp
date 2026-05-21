#include "fuxi_nova/thread_team.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace fuxi_nova {

namespace {

bool env_flag_enabled(const char* name, bool default_value) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return default_value;
    }

    std::string value(raw);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (value == "0" || value == "false" || value == "off" || value == "no") {
        return false;
    }
    if (value == "1" || value == "true" || value == "on" || value == "yes") {
        return true;
    }
    return default_value;
}

[[maybe_unused]] int env_int_value(const char* name, int default_value) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return default_value;
    }

    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0') {
        return default_value;
    }
    return static_cast<int>(parsed);
}

}  // namespace

ThreadTeam::ThreadTeam(int threads)
    : threads_(std::max(1, threads)) {
    configure_worker_pinning();
    thread_timing_ = env_flag_enabled("FUXI_NOVA_THREAD_TIMING", false);
    if (thread_timing_) {
        current_thread_ms_.assign(static_cast<std::size_t>(threads_), 0.0);
        thread_total_ms_.assign(static_cast<std::size_t>(threads_), 0.0);
        thread_max_ms_.assign(static_cast<std::size_t>(threads_), 0.0);
        thread_slowest_count_.assign(static_cast<std::size_t>(threads_), 0);
    }
    pin_current_worker(0);
    if (threads_ == 1) {
        return;
    }

    workers_.reserve(static_cast<std::size_t>(threads_ - 1));
    for (int tid = 1; tid < threads_; ++tid) {
        workers_.emplace_back([this, tid]() {
            worker_loop(tid);
        });
    }
}

ThreadTeam::~ThreadTeam() {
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

int ThreadTeam::size() const noexcept {
    return threads_;
}

bool ThreadTeam::worker_pinning_enabled() const noexcept {
    return pin_workers_;
}

bool ThreadTeam::thread_timing_enabled() const noexcept {
    return thread_timing_;
}

std::string ThreadTeam::worker_pin_map_string() const {
    if (!pin_workers_) {
        return "off";
    }
    if (worker_cpus_.empty()) {
        return "unavailable";
    }

    std::ostringstream out;
    out << "offset=" << pin_cpu_offset_ << ";";
    for (int tid = 0; tid < threads_; ++tid) {
        if (tid > 0) {
            out << ",";
        }
        out << tid << "->" << worker_cpus_[static_cast<std::size_t>(tid)];
    }
    return out.str();
}

std::string ThreadTeam::thread_timing_summary_string() const {
    if (!thread_timing_) {
        return "thread_timing=off";
    }

    std::vector<int> tids(static_cast<std::size_t>(threads_));
    std::iota(tids.begin(), tids.end(), 0);
    std::sort(tids.begin(), tids.end(), [this](int lhs, int rhs) {
        return thread_total_ms_[static_cast<std::size_t>(lhs)] >
               thread_total_ms_[static_cast<std::size_t>(rhs)];
    });

    std::ostringstream out;
    out << std::fixed << std::setprecision(3);
    out << "thread_timing calls=" << timing_calls_
        << " worst_call=" << timing_worst_call_
        << " worst_work_items=" << timing_worst_work_items_
        << " worst_tid=" << timing_worst_tid_;
    if (timing_worst_tid_ >= 0 &&
        timing_worst_tid_ < static_cast<int>(worker_cpus_.size())) {
        out << " worst_cpu=" << worker_cpus_[static_cast<std::size_t>(timing_worst_tid_)];
    }
    out << " worst_max_ms=" << timing_worst_max_ms_
        << " worst_min_ms=" << timing_worst_min_ms_
        << " worst_mean_ms=" << timing_worst_mean_ms_;
    if (timing_worst_mean_ms_ > 0.0) {
        out << " worst_max_over_mean=" << (timing_worst_max_ms_ / timing_worst_mean_ms_);
    }
    out << " top_total_tid=";
    const int limit = std::min(6, threads_);
    for (int i = 0; i < limit; ++i) {
        const int tid = tids[static_cast<std::size_t>(i)];
        if (i > 0) {
            out << ",";
        }
        out << tid;
        if (tid >= 0 && tid < static_cast<int>(worker_cpus_.size())) {
            out << "(cpu" << worker_cpus_[static_cast<std::size_t>(tid)] << ")";
        }
        out << ":total=" << thread_total_ms_[static_cast<std::size_t>(tid)]
            << ":max=" << thread_max_ms_[static_cast<std::size_t>(tid)]
            << ":slowest=" << thread_slowest_count_[static_cast<std::size_t>(tid)];
    }
    return out.str();
}

void ThreadTeam::run(int work_items, const std::function<void(int, int)>& fn) {
    run_indexed(work_items, [&](int, int begin, int end) {
        fn(begin, end);
    });
}

void ThreadTeam::run_indexed(
    int work_items,
    const std::function<void(int, int, int)>& fn) {
    if (work_items < 0) {
        throw std::invalid_argument("ThreadTeam work_items must be non-negative");
    }

    if (threads_ == 1) {
        const auto begin_time = std::chrono::steady_clock::now();
        fn(0, 0, work_items);
        if (thread_timing_) {
            const auto end_time = std::chrono::steady_clock::now();
            current_thread_ms_[0] =
                std::chrono::duration<double, std::milli>(end_time - begin_time).count();
            update_timing_stats(work_items);
        }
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

    const int begin = 0;
    const int end = work_items / threads_;
    const auto begin_time = std::chrono::steady_clock::now();
    fn(0, begin, end);
    if (thread_timing_) {
        const auto end_time = std::chrono::steady_clock::now();
        current_thread_ms_[0] =
            std::chrono::duration<double, std::milli>(end_time - begin_time).count();
    }

    std::unique_lock<std::mutex> lock(mutex_);
    ++finished_;
    if (finished_ == threads_) {
        cv_done_.notify_one();
    }
    cv_done_.wait(lock, [this]() {
        return finished_ == threads_;
    });
    if (thread_timing_) {
        update_timing_stats(work_items);
    }
}

void ThreadTeam::configure_worker_pinning() {
    // 默认开启 worker 级绑核。脚本仍然负责把进程/rank 绑到正确 NUMA，
    // ThreadTeam 只在当前 affinity mask 内固定每个持久 worker。
    pin_workers_ = env_flag_enabled("FUXI_NOVA_PIN_WORKERS", true);
    worker_cpus_.clear();
    if (!pin_workers_) {
        pin_workers_ = false;
        return;
    }

#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
        pin_workers_ = false;
        return;
    }

    std::vector<int> allowed_cpus;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &mask)) {
            allowed_cpus.push_back(cpu);
        }
    }
    if (allowed_cpus.empty()) {
        pin_workers_ = false;
        return;
    }

    // 诊断和生产都需要能给 MPI runtime/OS 噪声留出一个 CPU。
    // 例如 36 核 cpuset 中设置 threads=35, FUXI_NOVA_PIN_CPU_OFFSET=1，
    // 会让计算线程使用第 2..36 个 CPU，避开每个 rank affinity 的首核。
    const int allowed_count = static_cast<int>(allowed_cpus.size());
    const int raw_offset = env_int_value("FUXI_NOVA_PIN_CPU_OFFSET", 0);
    pin_cpu_offset_ = ((raw_offset % allowed_count) + allowed_count) % allowed_count;
    worker_cpus_.reserve(static_cast<std::size_t>(threads_));
    for (int tid = 0; tid < threads_; ++tid) {
        const int cpu_index = (pin_cpu_offset_ + tid) % allowed_count;
        worker_cpus_.push_back(allowed_cpus[static_cast<std::size_t>(cpu_index)]);
    }
#else
    pin_workers_ = false;
#endif
}

void ThreadTeam::pin_current_worker(int tid) const {
    if (!pin_workers_ || tid < 0 || tid >= static_cast<int>(worker_cpus_.size())) {
        return;
    }

#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(worker_cpus_[static_cast<std::size_t>(tid)], &mask);
    // 绑核失败不应中断推理；失败时仍退化为进程级 affinity 行为。
    (void)pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
#endif
}

void ThreadTeam::update_timing_stats(int work_items) {
    ++timing_calls_;
    if (current_thread_ms_.empty()) {
        return;
    }

    double min_ms = current_thread_ms_[0];
    double max_ms = current_thread_ms_[0];
    double sum_ms = 0.0;
    int max_tid = 0;
    for (int tid = 0; tid < threads_; ++tid) {
        const double value = current_thread_ms_[static_cast<std::size_t>(tid)];
        sum_ms += value;
        min_ms = std::min(min_ms, value);
        if (value > max_ms) {
            max_ms = value;
            max_tid = tid;
        }
        thread_total_ms_[static_cast<std::size_t>(tid)] += value;
        thread_max_ms_[static_cast<std::size_t>(tid)] =
            std::max(thread_max_ms_[static_cast<std::size_t>(tid)], value);
    }
    ++thread_slowest_count_[static_cast<std::size_t>(max_tid)];

    const double mean_ms = sum_ms / static_cast<double>(threads_);
    const double old_gap = timing_worst_max_ms_ - timing_worst_min_ms_;
    const double new_gap = max_ms - min_ms;
    if (new_gap > old_gap) {
        timing_worst_call_ = timing_calls_;
        timing_worst_work_items_ = work_items;
        timing_worst_tid_ = max_tid;
        timing_worst_max_ms_ = max_ms;
        timing_worst_min_ms_ = min_ms;
        timing_worst_mean_ms_ = mean_ms;
    }
}

void ThreadTeam::worker_loop(int tid) {
    pin_current_worker(tid);

    int seen_generation = 0;
    while (true) {
        std::function<void(int, int, int)> task;
        int begin = 0;
        int end = 0;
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
            begin = (work_items_ * tid) / threads_;
            end = (work_items_ * (tid + 1)) / threads_;
        }

        const auto begin_time = std::chrono::steady_clock::now();
        task(tid, begin, end);
        if (thread_timing_) {
            const auto end_time = std::chrono::steady_clock::now();
            current_thread_ms_[static_cast<std::size_t>(tid)] =
                std::chrono::duration<double, std::milli>(end_time - begin_time).count();
        }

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

}  // namespace fuxi_nova
