# Overlapping host preparation with PCIe transfers

[Measurement goals](PERFORMANCE_GOAL.md) · [Resource settings and replay](../benchmarks/README.md#v68-host-packing-and-transfer-overlap) · [Prior test](EIGHT_HEADS.md) · [Backlog](OPTIMIZATION_ROADMAP.md)

**Starting the first expert transfer during CPU row gathering hid 232 ms of work in the review trace.** Unprofiled four-turn sessions finished 1.53 and 1.90 seconds sooner with the new schedule. The fixed session improved in only one order. Issuing the initial model uploads sooner did little for their actual start on the device. Keep the switch off by default.

## Why change the order?

During the four sweeps of the 192,574-token review, the GPU was already active almost continuously. The [v66 trace](RECURRENT_PREFILL.md) showed less than one second of explicit H2D outside the kernel timeline. The first large upload during model setup was a different opportunity. The original loader packs the lowest 13 layers into pinned RAM before submitting any of the GPU-resident expert planes. In the [previous traces](../benchmarks/v68-setup.csv), 0.80–1.09 seconds elapsed between the end of the main pinned allocation and the start of the first resident copy. After packing the loader waited another 0.88–1.36 seconds for the stream.

The [new implementation](https://github.com/notmike101/qraft/commit/c68715fa2716d9e86da3bd8ece03385aec1a9988) tests whether issuing ready transfers before unrelated CPU work can reduce total waiting. The `--host-overlap` verifier flag changes the order in two places.

1. **Model setup.** Assign pinned and device addresses for all 120 expert planes in their original order. Pack GPU-resident layers first using the same disjoint CPU ranges and original conversions. Submit each completed plane to the regular upload stream, then pack the host-only layers while the remaining transfers drain. Synchronize before use. The original order remains available in the same binary.
2. **Fresh prefill.** Allocate the existing staging buffer if needed. Issue the first bank copy before workers gather token embeddings and n-gram rows. The bank destination and the parked draft scratch used by the row transfer are disjoint. Issue the row transfer on the same stream. The first layer sees both completed buffers. Later layers retain the original two-bank pipeline and final restoration.

No extra model cache, persistent VRAM allocation, lossy representation or speculative read of future tokens is involved. All preparation for this request remains inside the process timer. CPU model preparation and initial tokenization contribute to setup. Only row preparation and uploads inside the prompt evaluation can reduce measured prefill.

## Safe controls

The [memory and worker limits](../src/host_budget.h) are available in the standalone verifier, [PowerShell launcher](../tools/bench-agent.ps1) and [agent harness](../tools/agent15.py). The measured comparison uses eight host workers and leaves both memory floors at their existing values. The loader can use up to 20 workers on the test machine, a 10-core, 20-thread Intel Core i9-10900KF with 128 GB of RAM. The [replay guide](../benchmarks/README.md#v68-host-packing-and-transfer-overlap) lists the settings.

- The external pre-launch check remains 23,000 MiB of free GPU memory. CUDA initialization consumes some memory before the native check. The layer planner leaves at least the requested CUDA floor, with the existing extra allowance for graph and allocation overhead when padding banks. The verifier checks after setup, after the first verification round of each reply and at reply end. The minimum is **640 MiB**. A failed check now logs free and required byte counts.
- The planner leaves more than **16 GiB** of physical RAM beyond expert backing and KV storage. The verifier checks available physical RAM again after setup and at reply boundaries. Both floors can be raised. Larger values can move layers to the host or prevent a configuration from loading. The model never drops an expert or truncates context to pass a check.
- Checks observe available memory at defined points. They cannot guarantee continuous availability under WDDM. The [v67 failure](../benchmarks/v67-exclusions.csv) illustrates the small margin on the fixed workload. No system clock, power or fan settings changed.

The [CPU tests](../tests/host_budget.cpp) check exact limits, malformed values, underflow and that every supported layer split visits all 40 layers exactly once in each order. The verifier rejected 21 workers, a malformed count, 639 MiB of VRAM and 16,383 MiB of RAM as requested floors. The agent launcher rejected a floor of 511 MiB.

## Full-size loader probes

[Sixteen independent starts](../benchmarks/v68-stage.csv) used the original weights. [The probe](../tests/host_stage.cu) timed the device model constructor, including memory allocation, packing, transfer and synchronization. It omitted prompt evaluation, draft, tokenizer, KV and graph storage. After timing it compared all 21,390,950,400 backing bytes with a serial conversion using the same packing routines or the corresponding raw tensor. It read all 15,065,939,968 resident bytes for 13 host layers, or 16,525,557,760 for ten, back to the CPU and compared them with the packed data. It also checked every plane address. All checks passed.

| Host layers | Workers | Order | First s | Reverse s | Mean s |
| ---: | ---: | --- | ---: | ---: | ---: |
| 13 | 8 | Original | 6.063 | 5.854 | 5.959 |
| 13 | 8 | Resident first | 6.034 | 5.795 | 5.914 |
| 13 | 4 | Resident first | 5.824 | 5.818 | 5.821 |
| 13 | 10 | Resident first | 6.096 | 6.024 | 6.060 |
| 13 | 16 | Resident first | 6.285 | 6.203 | 6.244 |
| 13 | 20 | Resident first | 6.775 | 6.482 | 6.628 |
| 10 | 8 | Resident first | 6.146 | 6.386 | 6.266 |
| 10 | 8 | Original | 6.169 | 6.345 | 6.257 |

With eight workers, changing the order saved 44 ms on the 13-layer probe and cost 10 ms with ten layers. The isolated advantage of four workers over eight reversed in the second pass. All 20 hardware threads took about 12% longer on average than eight in the same order. These results do not establish an optimal worker count for inference.

## Nsight Systems on the complete review

The [81 resident plane copies per trace](../benchmarks/v68-uploads.csv) account for the same 15.066 GB. We paired CUDA runtime calls with their copy records by correlation ID. Time zero is the **end** of the main pinned allocation for each trace. All amounts in the table are milliseconds. Final wait is the duration of the stream synchronization.

| Profile | Pinned allocation | First async call | First device copy | Last call returned | Sum of transfers | Final wait | Through synchronization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v66 original | 1,936.78 | 595.01 | 1,092.69 | 2,074.82 | 2,341.33 | 1,359.31 | 3,434.14 |
| v67 original | 2,008.02 | 746.34 | 798.39 | 2,262.18 | 2,341.90 | 878.23 | 3,140.41 |
| v68 resident first | 1,974.27 | 14.89 | 1,058.58 | 1,471.01 | 2,341.36 | 1,304.07 | 3,400.05 |

The reordered loader submitted transfers much earlier. The first transfer still waited 1.04 seconds from API entry to device execution. That delay absorbed most of the expected gain. The trace alone cannot identify the driver or runtime cause. Measuring one deliberate synchronization of the first transfer against the entire current setup is a useful next test. A barrier that moves the first copy forward and delays other work could still lose.

The [prefill timeline](../benchmarks/v68-overlap.csv) shows a real overlap between CPU and PCIe. In the four sweeps, the first bank transfers took 301.43 ms total and input gathering took 381.58 ms. Of those intervals, 232.29 ms ran at the same time, up from zero. Summed time from each sweep start to its first kernel dropped from 838.29 ms in v66 to 610.92 ms in v68. This is the scale of the prefill opportunity from this specific change.

The closest matching four-head trace is v66. [Full v68 sweeps](../benchmarks/v68-sweeps.csv) covered 192,256 tokens over 173.402 seconds, compared with 172.871 in v66. The final 318 tokens are always inside the unprofiled request. The union of kernel intervals grew from 171.024 to 171.782 seconds. Of 29.636 GB of explicit H2D in 4.606 seconds, only 0.740 seconds lay outside kernel execution. The new overlap reduces CPU-only waiting while a copy runs. It does not remove a copy. The [largest kernels](../benchmarks/v68-shapes.csv) were still grouped Q8 projections at 72.95 summed seconds and routed products at 53.61 seconds.

The [route and draw hashes](../benchmarks/v68-checks.csv) still match the previous traces across all 61,623,680 ranked expert IDs and the recorded [target sampling decisions](../benchmarks/v68-audit.csv). The [2,429 verification rounds](../benchmarks/v68-targets.csv) retained their widths and graph node counts. [Overlap by width](../benchmarks/v68-verification.csv) is diagnostic only. The v67 trace uses eight heads and the unprofiled v68 processes use four heads in both arms.

## Matched, unprofiled sessions

Both arms use [four heads and grouped recurrence](RECURRENT_PREFILL.md), the same executable, [worker and memory settings](../benchmarks/v68-settings.csv), DFlash2 draft, full target sampler and demands for expert and KV storage. The candidate enables host overlap. The comparison retains all prompt tokens, tool inputs, sampling settings, graph choices, rollback and stop rules. The v57 numbers are historical. Each mean uses two separate fresh processes.

| Metric | v57 | Same-build control | Overlap | Target |
| --- | ---: | ---: | ---: | ---: |
| 150K prefill | 155.853 s | 132.909 s | 132.802 s | 100 s |
| 192,574 prefill | 209.550 s | 179.445 s | 177.815 s | 135 s |
| Agent generation | 186.734 | 191.625 | 191.977 | 300 tok/s |
| Agent follow-ups including waits | 143.763 | 148.193 | 148.573 | 200 tok/s |
| Fixed generation | 316.322 | 313.997 | 313.507 | 316 tok/s |
| Slowest fixed reply | 300.950 | 298.971 | 294.387 | 300 tok/s |

[Process order](../benchmarks/v68-attempts.csv) and [all turns](../benchmarks/v68-trials.csv) distinguish initial model load, setup, tokenization, full fresh prefill, TTFT and wall time. Setup contains model load and opening tokenization. The native first-request timer starts after setup. Fresh TTFT includes prefill and the transition to generation. Follow-up time includes reading and tokenizing the new tool result. Process wall time includes setup, every turn and exit.

| Process in order | Model s | Setup s | Tokenize ms | Prefill s | TTFT s | Process s | Pooled tok/s | Worst turn | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 150K control A | 6.068 | 9.008 | 23.393 | 130.768 | 132.084 | 151.605 | 314.492 | 300.650 | — |
| 150K overlap A | 6.044 | 9.020 | 23.860 | 131.716 | 133.047 | 152.802 | 313.369 | 294.387 | — |
| Review overlap A | 5.975 | 7.433 | 99.386 | 177.218 | 178.657 | 219.304 | 192.001 | 181.304 | 148.724 |
| Review control A | 6.205 | 7.698 | 94.727 | 178.783 | 180.213 | 220.833 | 191.809 | 181.200 | 148.306 |
| Review control B | 5.917 | 7.490 | 96.903 | 180.107 | 181.542 | 222.307 | 191.442 | 180.508 | 148.079 |
| Review overlap B | 6.145 | 7.621 | 96.721 | 178.412 | 179.858 | 220.406 | 191.953 | 181.501 | 148.422 |
| 150K overlap B | 6.041 | 9.309 | 24.573 | 133.889 | 135.205 | 155.045 | 313.646 | 296.853 | — |
| 150K control B | 6.420 | 9.363 | 24.056 | 135.049 | 136.369 | 156.370 | 313.502 | 298.971 | — |

Review prefill fell by 1.56 and 1.70 seconds. Both full sessions and both first-token times also improved. Model loading changed from 6.061 to 6.060 seconds on average. The 1.71 second mean wall time gain is much larger than the 0.23 seconds of overlap observed in one trace. Clocks and individual kernel costs varied. The sample size cannot establish how much of the difference came from the new schedule.

At 150K the first pair took 0.95 seconds longer to prefill and the second saved 1.16 seconds. Mean full wall time fell from 153.988 to 153.923 seconds. Full-process throughput averaged 13.85 visible tok/s for fixed and 20.54 for review with overlap. The first fixed control's logging script failed after a successful engine exit because the CSV writer import was missing. We corrected the import, reconstructed the numeric table from the original clock samples and reran the output and archive checks on that same process. Its optional after-exit GPU snapshot was unavailable. All eight starts appear in the results.

| Overlap replies | Min / median / max tok/s | Worst 64 intervals tok/s | Per-reply p50 gap ms | Per-reply p95 gap ms | Warm TTFT range ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 294.39 / 312.27 / 372.48 | 221.65 | 0.003–0.008 | 17.26–18.51 | 0.323–0.595 |
| Review | 181.30 / 193.95 / 205.32 | 121.63 | 6.20–6.52 | 13.82–14.68 | 1,531–1,750 |

All generated IDs, rendered bytes, stops, seeds, task checks, cache requests and [tool inputs](../benchmarks/v68-waits.csv) matched. The [width records](../benchmarks/v68-rounds.csv) preserve 507 fixed rounds with 1,624 of 1,944 proposals accepted, 160 rollbacks and no draft skips. The review retained 2,429 rounds, 2,085 of 3,012 accepted, 615 rollbacks and 504 draft skips. No fallbacks occurred. Both fixed replies with seed 17 missed the floor in the candidate runs. The result says nothing new about the quality of the reference answers.

## Hardware during inference

[Measured candidate review prefills](../benchmarks/v68-hardware.csv) showed 100% median GPU activity, 1,305–1,335 MHz median SM clocks and 296–297 W median board power. The process used about 0.145 CPU cores during prefill, averaged across long stretches of GPU work, and about one core during the first reply. PCIe negotiated Gen 3 ×8. Median RX was 15,796–15,869 KiB/s during prefill and 877,001–991,894 KiB/s during the first reply. The review still requested 18.774 GB of expert transfers and 3.649 GB of KV transfers from 8,972 and 445,474 misses respectively. Fixed requests were 1.744 GB and 0.517 GB. These counts differ from total bus traffic.

The fixed starts left at least 664 MiB free on the GPU at reply checks. The review left at least 784 MiB. Peak device use was 23,338 and 23,218 MiB respectively. WDDM dedicated and shared memory across the candidates peaked at 22.40 and 23.04 GiB. The largest working set was 48.84 GiB and available host memory stayed above 65 GiB. See the [clock and thermal study](DEVICE_CLOCKS.md) for the sustained activity and tool-pause measurements.

## Decision

Retain the configurable resource floors and the opt-in scheduling experiment. The review prefill gain repeated, but the fixed prefill difference changed sign and the fixed speed floor failed. The overlap configuration still needs to save 32.80 and 42.82 seconds on fresh openings. The review spent 23.498 seconds streaming, with 20.619 seconds in target evaluation alone. That exceeds the entire 300 tok/s budget by 5.58 seconds. The follow-ups need to save 5.16 seconds including waits. Keep the current v57 qualification and the v4-slim fallback. The [roadmap](OPTIMIZATION_ROADMAP.md) returns priority to the large GPU products, narrow verification and thermal diagnosis.
