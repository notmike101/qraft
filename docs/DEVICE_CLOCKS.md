# Does the 3090 sleep during a request?

[Hardware study](HOST_OVERLAP.md) · [Raw clock samples](../benchmarks/v68-clocks.csv) · [Per-process summaries](../benchmarks/v68-clock-summary.csv) · [Trace gaps](../benchmarks/v68-gaps.csv)

**There is no evidence that idle downclocking is a major limit during sustained prefill on this machine.** Clock limiting under load deserves attention. A request resumed after a long tool pause is a different case.

## What P2 tells us

The [original llama.cpp report](https://github.com/ggml-org/llama.cpp/issues/17880) involved partial layer offload and P3 on a Windows RTX 3060. The [linked user comment](https://github.com/ggml-org/llama.cpp/issues/17880#issuecomment-3864335329) reports that disabling a driver profile option for CUDA P2 helped. It gives no matched timings on this model, GPU or engine. No driver profile change was made here.

[NVIDIA's performance-state definitions](https://docs.nvidia.com/nvapi/group__gpupstate.html) describe operating levels. A P-state alone does not identify the cause of a clock change. [NVIDIA's clock event documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html#clocks-event-reasons) distinguishes idle, power limiting, software thermal slowdown, hardware thermal slowdown and external power braking. Several reasons can overlap. The instantaneous flags sample the state at a point in time. Differences in the cumulative counters measure reported event time between readings. Adding the counters would double-count overlapping time.

## Readings during real requests

The [benchmark monitor](../tools/bench.py) requested the P-state, clock event reasons and cumulative counters in its existing 500 ms poll, with `QRAFT_CLOCK_LOG=1` in the benchmark process environment. This adds no second monitoring process. Raw timestamps become relative offsets in the public table. Counter values are relative to the first sample of each process. The [analysis](../tools/clocks68.py) checks the published windows against the hardware tables.

The prefill windows start two seconds after setup and end one second before prefill ends. First-reply windows trim 150 ms at the front and 100 ms at the back. These are approximate windows based on the host start and native durations. The fixed first reply is short, so its window has few samples. The other samples, including setup and later replies, stay in the raw table. These are device-wide signals and the samples cannot resolve individual verification rounds.

| Sample window | Samples | In P2 | Idle | Software thermal | Hardware thermal | Median GPU activity | Median SM clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prefill | 2,420 | 2,420 | 6 | 2,403 | 0 | 100% | 1,320 MHz |
| First reply | 72 | 72 | 2 | 57 | 0 | 98% | 1,680 MHz |

Across the eight starts the prefill windows covered 1,218.55 seconds between their first and last readings. Software thermal slowdown counters advanced **1,206.95 s**, hardware thermal slowdown **0.36 s**, software power capping **1,211.55 s** and external power braking **0 s**. The first-reply windows covered 32.34 seconds, with advances of 18.11, 0, 4.47 and 0 seconds respectively. The instantaneous power flag appeared in only 14 prefill samples. Its count diverges sharply from the cumulative power counter. The measurement preserves both signals and does not infer a unique bottleneck from either. Short hardware slowdown events also appeared only in the counters.

Memory clock stayed at 9,701 MHz in both windows. Prefill SM clocks ranged from 705 to 1,995 MHz, with 77.75 °C median and 79.31 °C peak reported GPU temperature. First-reply SM clocks ranged from 1,620 to 1,995 MHz. The entire range of clocks occurred while NVIDIA reported P2.

The driver reported no memory temperature through `nvidia-smi -q -d TEMPERATURE`. The GPU temperature column cannot identify which sensor caused thermal limiting. The measurements establish a reported limit. They cannot predict a speedup from cooling or changing P-states. Never add a busy loop to keep the device awake without measuring its effect on the actual request, power and thermal margin.

## Between kernels

[The timeline check](../tools/gaps68.py) uses the separate instrumented v68 Nsight Systems session. It takes the union of CUDA kernel, memcpy and memset intervals. The prefill ranges cover four layer sweeps. Each review range starts at the first target verification and ends at the last target verification within one reply. This includes proposal generation and host work between rounds. It excludes tool waits between replies. Only gaps between the first and last observed activities in each range are counted. Leading and trailing gaps are reported separately.

| Phase | Timed span | Gaps | Share | Gaps ≥1 ms | Gaps ≥10 ms | Largest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four sweeps | 173.381 s | 0.374 s | 0.22% | 2 | 1 | 139.66 ms |
| Four replies | 26.694 s | 3.550 s | 13.30% | 1,463 | 1 | 11.80 ms |

The largest prefill gap occurred in the first sweep. That sweep spent 220 ms gathering rows on the CPU and overlapped about 75 ms of the first bank transfer. Verification has many millisecond gaps. Those warrant investigation of CPU decisions and graph submission. These measurements do not associate a clock transition with a particular gap.

A gap records no captured CUDA work for this process. The display and other processes may still use the GPU. [NVIDIA's Nsight Systems guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html) distinguishes API submission, queue delay and device execution. The trace has instrumentation overhead. Use unprofiled processes to compare latency and throughput.

## Returning from tool waits

The [delay harness](../tools/resume68.py) ran two extra four-turn coding reviews using the exact v68 overlap executable and settings. Both started with an empty model state, evaluated 192,574 tokens and reached 199,194 occupied positions. On each completion the harness waited before supplying the usual tool result. One session requested pauses of 2, 10 and 30 seconds, the second 30, 10 and 2 seconds. The monitor continued polling while the engine waited. Both sessions reproduced all 4,515 visible tokens, bytes, stops, verification decisions and transfer demands. The [reply timings](../benchmarks/v68-resumes.csv) and [pause samples](../benchmarks/v68-pauses.csv) use turn indices 1–3 for replies 2–4.

The controls are the same turns from both unmodified v68 overlap sessions. The difference compares the resumed TTFT with the control mean before rounding. The native timer includes processing and tokenizing the new input. Time spent waiting for the tool result stays outside TTFT and inside process wall time. The diagnostic sessions took 262.55 and 261.59 seconds, including 42.35 and 42.30 seconds of deliberate waiting. They contribute nothing to the standard benchmark averages.

| Reply | Actual pause | Last state | Last SM MHz | Last GPU °C | Control mean TTFT ms | Resumed TTFT ms | Difference ms |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 2.09 s | P2 | 1,995 | 70.97 | 1534.7 | 1513.2 | -21.5 |
| 3 | 10.18 s | P2 | 1,695 | 63.78 | 1745.4 | 1702.4 | -43.0 |
| 4 | 30.07 s | P2 | 1,695 | 61.66 | 1734.9 | 1676.4 | -58.4 |
| 2 | 30.06 s | P2 | 1,695 | 61.66 | 1534.7 | 1495.3 | -39.4 |
| 3 | 10.18 s | P2 | 1,695 | 62.25 | 1745.4 | 1698.2 | -47.3 |
| 4 | 2.06 s | P2 | 1,995 | 69.03 | 1734.9 | 1690.4 | -44.5 |

During the pauses, the idle flag was active in 160 of 166 samples. Every sample stayed in P2, with the memory clock at 9,701 MHz. The mean time to first token after tool input was **1,629 ms** across the six delayed turns and **1,672 ms** across the six controls. All six delayed turns came in below the corresponding control mean. These results show no user-visible penalty from those pauses here. They do not establish a benefit from waiting. Cooling during a pause could offset a brief wake-up cost. The 500 ms sampling interval cannot resolve sub-millisecond transitions or measure the first kernel's launch latency.

## Repeating the measurement with four chunks

[The next study](FOUR_CHUNKS.md#clock-limits-and-headroom) found just three idle flags across 2,392 fresh prefill samples. The driver reported software thermal limits in 2,376 samples, with a 100% median GPU utilization. The median SM clock across per-process ten-second windows fell from 1,380 to 1,297.5 MHz. In a separate trace, the largest fixed-shape projection slowed from 1.205 to 1.346 ms. Those two measurements motivate comparing the cost of the same work over a sustained run. The P-state remained P2 throughout the monitored prefill windows.

## Decision

Leave the driver profile, clocks, power, fan policy and thermal protections unchanged. Keep the GPU free to idle while tools run. Prioritize the remaining GPU work and investigate sustained thermal limiting separately. A profile or cooling comparison would need matched trials and output validation before attributing a throughput difference. If a shorter request shows a delay, trace submission through the first kernel alongside the resumed TTFT.
