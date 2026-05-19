#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace fuxi_nova {

// 固定线程数的轻量 persistent worker team。
//
// 生产路径不应该在每个算子里反复创建/销毁线程；这个类复用 Stage10-C
// bench 已验证过的调度模型：构造时创建 worker，每次 run 只广播任务。
// work_items 会被按连续区间均匀切分给每个线程。
class ThreadTeam {
public:
    explicit ThreadTeam(int threads);
    ThreadTeam(const ThreadTeam&) = delete;
    ThreadTeam& operator=(const ThreadTeam&) = delete;
    ~ThreadTeam();

    int size() const noexcept;

    void run(int work_items, const std::function<void(int, int)>& fn);
    void run_indexed(int work_items, const std::function<void(int, int, int)>& fn);

private:
    void worker_loop(int tid);

    int threads_ = 1;
    std::vector<std::thread> workers_;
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
