#include "fuxi_nova/thread_team.h"

#include <algorithm>
#include <stdexcept>

namespace fuxi_nova {

ThreadTeam::ThreadTeam(int threads)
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

void ThreadTeam::worker_loop(int tid) {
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

}  // namespace fuxi_nova
