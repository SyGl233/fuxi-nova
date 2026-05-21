#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fuxi_nova {

// 固定线程数的轻量 persistent worker team。
//
// 生产路径不应该在每个算子里反复创建/销毁线程；这个类复用 Stage10-C
// bench 已验证过的调度模型：构造时创建 worker，每次 run 只广播任务。
// threads 表示参与计算的总线程数，调用 run_indexed() 的主线程作为 tid=0
// 参与计算，其余 tid=1..threads-1 是 persistent worker。这样和 OpenMP
// team 语义一致，不会在 36 核 cpuset 上产生 36 worker + 1 main 的过量订阅。
// work_items 会被按连续区间均匀切分给每个线程。
class ThreadTeam {
public:
    explicit ThreadTeam(int threads);
    ThreadTeam(const ThreadTeam&) = delete;
    ThreadTeam& operator=(const ThreadTeam&) = delete;
    ~ThreadTeam();

    int size() const noexcept;
    bool worker_pinning_enabled() const noexcept;
    bool thread_timing_enabled() const noexcept;
    std::string worker_pin_map_string() const;
    std::string thread_timing_summary_string() const;

    void run(int work_items, const std::function<void(int, int)>& fn);
    void run_indexed(int work_items, const std::function<void(int, int, int)>& fn);

private:
    void configure_worker_pinning();
    void pin_current_worker(int tid) const;
    void update_timing_stats(int work_items);
    void worker_loop(int tid);

    int threads_ = 1;
    std::vector<std::thread> workers_;
    bool pin_workers_ = false;
    int pin_cpu_offset_ = 0;
    std::vector<int> worker_cpus_;
    bool thread_timing_ = false;
    std::vector<double> current_thread_ms_;
    std::vector<double> thread_total_ms_;
    std::vector<double> thread_max_ms_;
    std::vector<int> thread_slowest_count_;
    long long timing_calls_ = 0;
    long long timing_worst_call_ = 0;
    int timing_worst_work_items_ = 0;
    int timing_worst_tid_ = -1;
    double timing_worst_max_ms_ = 0.0;
    double timing_worst_min_ms_ = 0.0;
    double timing_worst_mean_ms_ = 0.0;
    std::mutex mutex_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::function<void(int, int, int)> task_;
    int work_items_ = 0;
    int generation_ = 0;
    int finished_ = 0;
    bool stop_ = false;
};

}  // namespace fuxi_nova
