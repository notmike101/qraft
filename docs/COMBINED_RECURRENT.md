# Combining packed recurrence with paired experts

[Reproduction](../benchmarks/README.md#v218-combined-recurrent-and-expert-path) · [v217 step study](LANE_DELTA.md#v217-packing-and-eight-lane-reduction) · [v209 expert study](PAIRED_STAGE.md) · [Development control](EIGHT_CHUNKS.md#matched-requests)

## Hypothesis

Packing the recurrent inputs and changing the reader grid shortened the recurrent step in six of six replay cells. The v209 expert kernels shortened fixed prefill in both orders but the review result changed sign. Can these independent changes reduce complete cold prefill and time to the end of a session on both workloads? The combined trial compares the bundle with v147. It cannot assign clean request deltas to individual switches.

The [engine](../src/engine.cuh) uses 512 blocks of 64 threads for the packed reader only with `--lane-delta-64`. Require the [verifier](../tests/spec150.cu) options `--lane-delta`, `--prompt-taps` and `--group-delta`. The ordinary packed reader stays at 256 blocks of 128 threads. Both cover 32,768 threads with two state rows per half warp. Keep the original sequential token loop and FP32 reductions. The packed path requires 256 positions with no decode or journal. The other change uses the existing `--paired-experts both` option for the folded gate and paired Q6_K down path. No generation option or hardware setting changes.

## Profiled session

[All 587 kernel hashes](../benchmarks/v218-instructions.csv) match v209 including all five controls from v216. The [Nsight Systems capture](../tools/session218.py) starts from an empty model state on the 192,574-token review. It reproduces the [61,623,680 routing bytes and 879,547 draw bytes](../benchmarks/v218-checks.csv), generated IDs, rendered output, stops, rollbacks and all four turns. Compare the three complete sweeps with v147. These are separate diagnostic processes. Both omit the partial tail from the table. The unprofiled request timers include it.

| Interval in seconds | v147 | v218 | Saved |
| --- | ---: | ---: | ---: |
| Snapshot through output gate, 22,530 steps | 7.279 | 6.161 | 1.118 |
| Recurrent kernels alone | 7.087 | 5.981 | 1.106 |
| Routed operation, 3,572 windows | 38.836 | 39.123 | −0.288 |
| Routed kernels alone | 38.325 | 38.592 | −0.267 |
| Q8 kernels alone | 70.050 | 71.421 | −1.371 |
| H2D outside kernels | 1.014 | 1.014 | 0.001 |
| Complete sweeps | 148.525 | 149.447 | −0.922 |

The [joined steps](../benchmarks/v218-joined.csv) start at the history snapshot and include preparation, state update, gate and any gaps. Savings by sweep were 437, 445 and 236 ms. The [reader grids](../benchmarks/v218-shapes.csv) cover exactly 9,360, 8,580 and 4,590 steps. The [routed windows](../benchmarks/v218-stages.csv) include staging and incidental gaps. Q6_K main down time on eight-chunk windows fell from 9.867 to 9.639 s while the whole routed operation took longer. The [sole-kernel columns](../benchmarks/v218-timeline.csv) exclude concurrent kernels and copies. The intervals overlap and cannot be added together. Both [sweep captures](../benchmarks/v218-sweeps.csv) requested 22,337,993,728 H2D bytes. [Target verification](../benchmarks/v218-verification.csv) retained all [2,429 round shapes](../benchmarks/v218-targets.csv).

## Matched requests

[All eight starts](../benchmarks/v218-attempts.csv) · [All 40 turns](../benchmarks/v218-trials.csv) · [Thermal samples](../benchmarks/v218-clocks.csv) · [Prefill power estimates](../benchmarks/v218-power.csv) · [Analysis](../tools/impact218.py)

Use the same binary for both arms. Reverse the order within each workload. Both fixed processes per arm evaluate all 150,000 positions and then serve five warm replies. Every review starts with all 192,574 tokens and continues through the three tool results. All input, target ID, rendered byte and stopping checks passed. The smallest reported free margins were 703.90 MiB fixed and 827.90 MiB review against the 640 MiB guard. No precision, expert, sampler or context change.

| Case | Load s | Tokenize ms | Prefill s ± sample SD | Cold TTFT s | Process s ± sample SD | Pooled tok/s | Minimum fixed or follow-up tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed v147 | 8.998 | 25.44 | 119.125 ± 0.936 | 120.445 | 140.267 ± 0.627 | 316.280 | 299.739798 |
| Fixed v218 | 9.009 | 24.65 | 118.248 ± 0.678 | 119.556 | 139.378 ± 0.793 | 316.161 | 299.134149 |
| Review v147 | 7.437 | 94.88 | 157.106 ± 0.704 | 158.538 | 199.185 ± 0.483 | 192.435 | 149.054 |
| Review v218 | 7.528 | 116.49 | 154.344 ± 4.051 | 155.761 | 196.501 ± 4.257 | 192.753 | 149.086 |

TTFT starts at request entry. Process time includes load and every reply. The follow-up rate includes first-token waits. Each pair below gives control minus candidate duration and candidate minus control SM clock. Energy covers the sampled prefill interior only.

| First arm | Prefill saved s | Through exit saved s | Clock difference MHz | Control → candidate kJ |
| --- | ---: | ---: | ---: | ---: |
| Fixed control | 1.059 | 0.771 | −6.6 | 34.203 → 34.104 |
| Fixed candidate | 0.695 | 1.005 | −16.2 | 34.022 → 33.862 |
| Review candidate | 6.125 | 6.036 | +43.1 | 45.429 → 44.642 |
| Review control | −0.600 | −0.668 | −20.8 | 45.355 → 45.331 |

Software thermal slowdown appeared in 2,112 of 2,126 prefill samples and hardware thermal slowdown in two. The first review gained clock speed as well as time. Neither pair isolates the reader's effect. Hardware settings stayed unchanged.

**Decision.** Keep this path opt-in. Both arms passed 11/12 fixed replies. Seed 17 exceeded the allowed duration by 4.651 ms on the candidate and 1.395 ms on the control. The candidate missed the 118 s mean fixed prefill gate by 0.248 s. Four other timing gates passed. The review process gain did not repeat. No release or preview. Test the reader alongside other compatible paths without the paired experts.

## v219 compact attention and projection reuse

[Reproduction](../benchmarks/README.md#v219-compact-attention-and-projection-reuse) · [Grid counts](../benchmarks/v219-shapes.csv) · [Joined steps](../benchmarks/v219-joined.csv) · [Complete sweeps](../benchmarks/v219-sweeps.csv)

The paired experts lost time in the v218 diagnostic. Keep ordinary eight-chunk experts and combine the reader with [v148 compact attention](COMPACT_ATTENTION.md), [v192 projection reuse](PREFILL_REUSE.md) and [v161 narrow verification](NARROW_INPUTS.md). The hypothesis is that earlier small reductions in distinct operations can jointly cross the fresh prefill thresholds and retain fixed speed. Both paths use the same [SM86 executable](../benchmarks/v218-instructions.csv).

Before unprofiled timing, verify each kernel name, grid, thread count and call count in each sweep. Start with v192. Add the difference between v148 and v147 and the difference between v218 and v209. The latter cancels the paired experts. This predicts all 632,838 launches exactly. The four-turn trace matched [sampling draws and expert routes](../benchmarks/v219-checks.csv), all [2,429 verification shapes](../benchmarks/v219-targets.csv), the v161 verification kernel counts and 3,572 routed windows.

The joined recurrence took 6.275 s versus 7.279 s on the earlier v147 trace. The routed span rose from 38.836 to 41.192 s and Q8 sole occupancy rose from 70.050 to 73.356 s. Exposed H2D took 1.055 s. The three profiled sweeps totaled 152.673 s versus 148.525 s. These separate profiled processes do not establish a net request gain.

### Eight independent starts

[Attempts](../benchmarks/v219-attempts.csv) · [Every turn](../benchmarks/v219-trials.csv) · [Power](../benchmarks/v219-power.csv) · [Clock limits](../benchmarks/v219-clocks.csv) · [Memory and traffic](../benchmarks/v219-hardware.csv)

All 40 turns matched their reference inputs, generated IDs, rendered bytes and stopping points. Free device memory at reply boundaries stayed at or above 703.90 MiB fixed and 827.90 MiB review. Historical sampling, context, expert computation, model precision, state and the 640 MiB guard remained unchanged. Each arm has two independent fresh starts per workload. Report sample SD across starts.

| Case | Prefill s ± SD | Cold TTFT s | Process s ± SD | Pooled tok/s | Minimum fixed or follow-up tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed v147 | 119.976 ± 0.144 | 121.287 | 141.165 ± 0.184 | 315.581 | 300.385902 |
| Fixed v219 | 117.796 ± 0.331 | 119.106 | 138.911 ± 0.223 | 315.595 | 297.788782 |
| Review v147 | 158.571 ± 0.213 | 160.004 | 200.543 ± 0.262 | 192.361 | 148.805 |
| Review v219 | 154.463 ± 3.911 | 155.881 | 196.597 ± 3.748 | 192.655 | 148.949 |

| First arm | Prefill saved s | Through exit saved s | Candidate minus control MHz | Sampled prefill kJ, control → candidate |
| --- | ---: | ---: | ---: | ---: |
| Fixed control | 2.312 | 2.282 | −14.6 | 34.160 → 33.642 |
| Fixed candidate | 2.048 | 2.226 | −14.9 | 34.260 → 33.562 |
| Review candidate | 6.724 | 6.411 | +25.9 | 45.454 → 44.465 |
| Review control | 1.494 | 1.481 | −25.6 | 45.551 → 44.893 |

The review candidate ran in 151.697 and 157.228 s. Clock variation affects the size of the gain. Three of four wins came with lower clocks. Of 2,132 prefill samples, 2,118 showed software and one hardware thermal slowdown. No driver or cooling changes were made. The paired runs measure the full combination and do not isolate individual switches.

**Decision.** Both fresh means and both agent rates clear the Dec 30 timing screen. Fixed speed missed the pooled gate by 0.405 tok/s. Both replies at seed 17 missed 300 tok/s, by 11.930 and 4.119 ms. The control cleared 12/12 but missed the pooled gate. No release or preview. Retain the combination for a separate lossless draft experiment. The historical v57 prefill means exceed v219 by 38.057 and 55.087 s. Fresh matched v57 controls and independent tasks remain required for qualification.
