#pragma once
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <stdexcept>
#include <exception>
#include <vector>

// Persistent CPU workers for disjoint contiguous ranges. The caller owns
// the CUDA streams. No worker calls CUDA or changes the token frontier.
class HostWorkers {
    std::mutex lock;
    std::condition_variable wake, done;
    std::vector<std::thread> workers;
    std::function<void(size_t, size_t)> task;
    size_t count = 0, epoch = 0, left = 0;
    bool stop = false;
    std::exception_ptr error;
    void serve(size_t index, size_t num) {
        size_t seen = 0;
        std::unique_lock<std::mutex> guard(lock);
        for (;;) {
            wake.wait(guard, [&] { return stop || epoch != seen; });
            if (stop)
                return;
            seen = epoch;
            size_t lo = count * index / num, hi = count * (index + 1) / num;
            guard.unlock();
            std::exception_ptr failure;
            try {
                if (lo < hi)
                    task(lo, hi);
            } catch (...) {
                failure = std::current_exception();
            }
            guard.lock();
            if (failure && !error)
                error = failure;
            if (!--left)
                done.notify_one();
        }
    }
    void finish() {
        {
            std::lock_guard<std::mutex> guard(lock);
            stop = true;
        }
        wake.notify_all();
        for (auto &w : workers)
            w.join();
    }

  public:
    explicit HostWorkers(int n) {
        if (n < 1 || n > 20)
            throw std::invalid_argument("host worker count");
        try {
            for (int i = 0; i < n; i++)
                workers.emplace_back([this, i, n] { serve(i, n); });
        } catch (...) {
            finish();
            throw;
        }
    }
    ~HostWorkers() { finish(); }
    template <class Fn> void run(size_t items, Fn work) {
        std::unique_lock<std::mutex> guard(lock);
        count = items;
        task = std::move(work);
        left = workers.size();
        error = nullptr;
        epoch++;
        wake.notify_all();
        done.wait(guard, [&] { return !left; });
        task = {};
        if (error)
            std::rethrow_exception(error);
    }
};
