#pragma once
#include <cuda_runtime.h>
#include <chrono>

// Optional CPU submission timing only. Keep all logging off the token path.
// The four sums measure host API duration, including any driver stalls.
// The GPU can already be running during a call.
namespace submission {
enum Kind { Target, Draft, Publish, Replay, Count };
struct Round {
    double us[Count] = {};
    int calls[Count] = {};
    int width = 0;
};
inline thread_local Round *current = nullptr;

inline cudaError_t launch(cudaGraphExec_t graph, cudaStream_t stream, Kind kind) {
    auto *row = current;
    if (!row)
        return cudaGraphLaunch(graph, stream);
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto status = cudaGraphLaunch(graph, stream);
    row->us[kind] += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    ++row->calls[kind];
    return status;
}
} // namespace submission
