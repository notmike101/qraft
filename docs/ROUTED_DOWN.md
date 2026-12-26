# Four-route expert down projections

[Performance goal](PERFORMANCE_GOAL.md) · [Previous projection study](FOUR_POSITIONS.md) · [Replay instructions](../benchmarks/README.md#v61-routed-down-projections)

## Fresh runs on the RTX 3090

The v61 verifier in [`bad1c2d`](https://github.com/notmike101/qraft/commit/bad1c2dd642cf6cabe76f355511c0b8e909c2f5b) adds `--zip-down`. This changes the 512 → 2,048 routed projection during prompt evaluation. It leaves token generation, proposal scoring, target sampling and the cache algorithm alone. The change stays opt-in. **v57 remains the qualified reference.**

Each process started empty on the same Windows workstation. Control and candidate use the same executable, two-shard Q4_K_XL target, 26,624-row DFlash2 draft, full 248,320-logit target and v59 scheduling policy. Both use the v60 four-position Q8 path and `--expert-keep 0`. This keeps every active route and lets the engine rank all inactive slots by demand. A static reservation of 96 per layer was used for the v57 reference and v60 fixed runs. Compare the two rows of each pair to isolate `--zip-down`.

| Workload | Path | Fresh prefill s | First token s | Whole process s | Visible tok/s | Worst reply | Follow-ups incl. waits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 74-file review | Control | 199.257 | 200.684 | 241.634 | 189.744 | 178.825 | 147.201 |
| 74-file review | Four routes | 191.663 | 193.091 | 234.014 | 190.217 | 179.446 | 147.475 |
| Fixed 150K | Control | 150.264 | 151.581 | 171.434 | 315.037 | 299.353 | — |
| Fixed 150K | Four routes | 147.089 | 148.407 | 168.083 | 313.844 | 297.905 | — |

[Per-reply results](../benchmarks/v61-trials.csv) separate loading, tokenization, prefill, first-token wait and wall time. The first-token timer starts at the request. The process clock includes model setup and every reply. Streaming counts the intervals between the first and last visible tokens of each reply. Follow-ups count every visible token over the sum of the three request times, including tool-input processing.

### 74-file agent review

One candidate followed by one control. The tool transcripts and opening matched the frozen `agent57-cache-packed` history. Both runs evaluated all 192,574 opening tokens and finished at 199,194 occupied positions. The candidate saved **7.595 s** of prefill and **7.620 s** of wall time. Median prefill clocks were 1,380 MHz for the candidate and 1,365 MHz for the control. The observed 0.47 tok/s difference in generation is too small to establish a speed improvement from this pair.

| Turn | Visible | Control tok/s | Candidate tok/s | Candidate first token s |
| --- | ---: | ---: | ---: | ---: |
| Cache trace | 1,536 | 178.82 | 179.45 | 193.091 |
| Traffic analysis | 612 | 190.67 | 191.19 | 1.538 |
| Speed bound | 1,185 | 204.75 | 205.29 | 1.741 |
| Handoff | 1,182 | 190.39 | 190.55 | 1.760 |

All four cue checks passed in both runs. The first reply reached its cap, and the remaining three stopped at EOS. All 4,515 visible IDs, rendered bytes and tool feedback match. These are checks on a single conversation. They do not establish broader answer quality. See the [existing limitations](PACKED_ACTIVATIONS.md#correctness-and-scope).

Both sides took 2,358 verification rounds, accepted 2,156 of 3,173 proposed tokens and performed 672 rollbacks. They requested 18.827 GB across 8,997 expert misses and 3.676 GB of KV data. The candidate spent 20.229 s in target verification alone. The entire visible stream has a 15.037 s budget at 300 tok/s. Even removing the full draft cost of about 3.33 s would leave a substantial gap. The [width breakdown](../benchmarks/v61-rounds.csv) and [known-input waits](../benchmarks/v61-waits.csv) separate those costs.

### Fixed 150,000-token prompt

Each fresh process evaluated 150,000 tokens with a 512-token reserve. It generated one new reply and five more from the same prefix, using seeds 16–21. The [prefill checkpoints](../benchmarks/v61-chunks.csv) include the short final chunk.

| Order | First prefill s | Second prefill s | Saving s |
| --- | ---: | ---: | ---: |
| Control then candidate | 150.127 | 146.976 | 3.151 |
| Candidate then control | 147.202 | 150.402 | 3.199 |

The 2.11% mean reduction held in both orders. All four fixed processes had a median prefill clock of 1,365 MHz. During the first control a PowerShell command reading the long prompt ID line consumed about 30 seconds of one CPU core before it was stopped. The run is included. The second control used no such reader. The mean time from launch through the six replies fell by 3.35 seconds.

All 4,262 candidate output IDs, rendered bytes and twelve EOS stops matched. Each fixed process took 507 rounds, accepted 1,624 of 1,944 proposals and performed 160 rollbacks. Both configurations recorded 825 expert misses and 63,140 KV misses per process. The fixed mean prefill is 8.76 seconds below the published v57 result, but still **47.09 seconds over the goal**. The 74-file opening is 56.66 seconds over its goal.

The new path missed both generation gates. Pooled speed across the two candidate processes was **313.84 tok/s**, below 316. Seed 17 reached 297.90 and 299.21 tok/s, short of the 300 floor by 11.30 and 4.25 milliseconds respectively. The control also missed the floor on seed 17 in both starts. The candidate's lowest 64-interval window was 221.63 tok/s. These results do not support promoting v61 or changing the fixed thresholds.

### Memory and timing checks

The [hardware samples](../benchmarks/v61-hardware.csv) cover all six processes using driver 621.47 with PCIe Gen3 ×8 under load. Before each run the harness checked for other workloads and at least 23,000 MiB free. Every opening showed median GPU utilization of 100%. The highest sampled temperature was 78.97 °C. Median prefill power ranged from 293 to 306 W. Model load took 7.68 s and request tokenization 119 ms on the candidate agent run. The fixed candidate averaged 9.08 s and 23 ms respectively.

Peak sampled device use was identical within each comparison, 23,190 MiB on the agent case and 23,312 MiB on the fixed case. Minimum free memory reported by CUDA at reply boundaries was 812 and 690 MiB respectively. Maximum WDDM dedicated memory was 22.25 and 22.37 GiB. Maximum shared memory was 23.04 GiB in both workloads. Host working set stayed below 49 GiB with over 67 GiB of system memory available. WDDM counters include the mapped host storage. Device samples and boundary readings do not measure every transient allocation.

Qraft requested 60 sweep transfers totaling 29.19 GB on the agent and 36 totaling 17.52 GB at 150K, unchanged within each comparison. The hardware table reports sampled PCIe receive and transmit rates separately from these requested byte counts. During the three follow-ups, processing 2,088 already known positions consumed 4.969 s of the combined 5.039 s first-token wait. Subtracting that processing time entirely would still leave 15.23 s to deliver 2,979 visible tokens, about 195.58 tok/s. Reaching 200 needs faster generation as well.

## Where the GPU time went

A separate NVIDIA Nsight Systems capture of the four-turn candidate recorded 3,914,365 kernel launches. The [trace check](../tools/session61.py) verified the executable, outputs, EOS, occupied context, cache counters and verification widths. It compares four actual [prefill sweeps](../benchmarks/v61-sweeps.csv) with the v60 trace. These range timings exclude the leftover small chunks. They include profiler overhead. The v60 run used 96 protected slots and expert logging. The new trace used no static reservation and no route logging. The retention policy takes effect after prefill. These profiles locate costs. The unprofiled trials above measure the switch in isolation.

| Sum of GPU kernel durations across 751 chunks | v60 s | v61 s |
| --- | ---: | ---: |
| Routed SiLU and activation layout | 0.416 | 0.486 |
| Q5_K down | 9.900 | 8.775 |
| Q6_K down | 19.446 | 16.389 |
| **Three stages combined** | **29.762** | **25.650** |
| Q4_K gate and up | 24.238 | 24.498 |
| Q5_K gate and up | 17.701 | 17.951 |

The [expert breakdown](../benchmarks/v61-experts.csv) shows a **13.8% reduction** in the changed stages, including the extra activation work. It held across all four sweeps.

| Start position | Chunks | v60 activation and down s | v61 activation and down s |
| ---: | ---: | ---: | ---: |
| 0 | 269 | 10.521 | 9.058 |
| 68,864 | 248 | 9.876 | 8.491 |
| 132,352 | 171 | 6.847 | 5.933 |
| 176,128 | 63 | 2.518 | 2.168 |

The full v61 sweep windows spanned 194.44 s, including 192.33 s with at least one kernel running. Of 4.607 s of host-to-device copies, 3.906 s overlapped kernels. Only 0.701 s ran outside those intervals. The two [largest dense Q8 kernels](../benchmarks/v61-shapes.csv), `zippedPrompt` and `staticPrompt`, still used 49.93 and 27.87 s. The unchanged expert gate and up products used another 42.45 s. Together those matrix products offer much more room than the exposed prefill copies. Overlapping traffic could still contend for bandwidth.

### Verification during the four replies

[The verification timeline](../benchmarks/v61-targets.csv) contains 2,358 target graph launches and 1,893,867 kernel calls. To avoid counting concurrent work twice, the [kernel table](../benchmarks/v61-verification.csv) splits each round at every kernel start and end. A single active kernel receives the interval. Simultaneous kernels contribute once to an overlap row. The exclusive times plus overlap must equal the union of GPU intervals in every round. This measures time spent alone on the timeline. It cannot predict how the other kernels would behave if one were removed.

| Kernel or interval | Widths 1 and 2 only, s | All widths, s |
| --- | ---: | ---: |
| `tiledGate` | 0.933 | 2.090 |
| `jointPanel` | 1.059 | 1.803 |
| `panelDown` | 0.713 | 1.579 |
| `laneHC` | 0.679 | 1.218 |
| `copyPlanes` | 0.508 | 0.904 |
| Concurrent kernels | 0.716 | 1.188 |
| All GPU work including other kernels | 12.631 | 20.062 |

The 1,735 narrow rounds used 15.279 s including draft and other round costs in the unprofiled candidate. They alone exceeded the budget for all four replies at 300 tok/s. The trace points to the narrow input products and the expert gate and down paths. The distribution across kernels also favors improving the number of tokens committed per round. The [v60 scheduling estimate](FOUR_POSITIONS.md#how-much-can-verification-width-alone-buy) shows why changing verification width alone is unlikely to close the gap. The investigation remains open, including independent agent repetitions and the three held-out conversations.

## How four routes share one load

A routed expert projects 512 intermediate values into 2,048 output channels. Each prompt position has eight such projections. In a 256-position chunk this makes 2,048 rows of input and 4,194,304 output floats per layer. The shared expert runs separately.

In the previous path, a warp fetched the intermediate activation from up to eight different slots. The new [activation kernel](../src/grouped.cuh) reads the route list already built for the gate and up products. It computes the SiLU product for four routes at a time and stores the same feature of those routes together in a `float4`. A 5–8 route group gets two vectors per feature. A tail of 1–4 gets one. An incomplete group reads a valid padding slot and discards those results at scatter. The output index is always the original position and route rank. No expert is skipped.

The two lists have at most 352 long entries and 256 short entries. The temporary layout needs at most 960 × 512 × 16 bytes, or **7.5 MiB**. The [engine](../src/engine.cuh) reuses the projection buffer after the recurrent or attention work finishes on the same stream. Even the smaller 240-position batch has 11.25 MiB there. There is no extra allocation, host copy, or change to the KV cache. The shared expert still reads the original normalized input.

The Q5_K kernel evaluates eight output rows per warp in the long groups and performs two 32-result reductions. Q6_K keeps four rows and converts its signed integer product exactly by adding it to the bit representation of 12,582,912 and subtracting that value in FP32. The product magnitude is at most 4,096, well inside the range of consecutive integers at that magnitude. The activation is still multiplied by the superblock scale before the code product. Every output uses the original lane assignment, accumulation order and XOR reduction tree.

## Isolated tests

[The CUDA test](../tests/prompt_down.cu) uses real Q5_K weights from layer 0 and Q6_K weights from layer 25, seeded activations and draws from local 150K route frequencies. Each position gets eight distinct experts. The frequencies only supply a test distribution. The engine uses its live router. All eight variants in each build matched the raw GGUF path byte for byte across **65,011,712 FP32 outputs per variant**. The test poisons the two output buffers differently before comparison. The timed interval includes the activation, packing and both projection kernels. The input reset precedes the start event on the same stream for each variant.

Each cell below gives median microseconds over four seeds and twelve passes, with eight repetitions per pass. The passes alternate forward and reverse order.

| Weight | Positions | Original | Eight rows alone | Pack by feature, eight rows | Pack by route, four rows | Pack by route, eight rows | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q5_K | 256 | 713.5 | 775.4 | 873.2 | 703.1 | 625.2 | 625.2 |
| Q5_K | 240 | 673.8 | 737.3 | 830.0 | 672.0 | 595.5 | 595.5 |
| Q6_K | 256 | 977.7 | 902.8 | 929.9 | 804.5 | 842.5 | 797.4 |
| Q6_K | 240 | 936.6 | 870.8 | 890.9 | 769.2 | 806.1 | 762.2 |

[All timings](../benchmarks/v61-explicit.csv) include the baseline (0), eight rows (1), vector loads across features (2–3), vector loads across routes (4–5) and alternative code conversion with vector loads across routes (6–7). Within each pair, the first variant has four rows and the second has eight. Q5_K uses arm 5. Arm 7 was within 0.2% of it and changes the conversion as well. Q6_K uses arm 6. The chosen pair won all 192 comparisons in this screen. These comparisons share draws and run order, so they measure repeatability on this hardware.

### What Nsight Compute changed

The [first version](../benchmarks/v61-down.csv) indexed a single field of a vector in each unrolled iteration. Q5_K and Q6_K both favored eight rows. One Q6_K pass at seed 61, batch 256, pass 6 took 1,707.52 µs against 965.89 µs for the control. The [first capture](../benchmarks/v61-compute.csv) showed a large increase in global load sectors. The second version changed the load to fill four explicit registers before doing arithmetic. In the [second capture](../benchmarks/v61-explicit-compute.csv), the Q5_K long kernel requested 38.32 million sectors versus 133.09 million in the first version. The Q6_K eight-row kernel dropped from 128.85 million to 38.81 million, but still used 240 registers per thread and reached just 16.07% occupancy.

| Long kernel at 256 positions | Registers | Occupancy | Warp instructions, millions | Global load sectors, millions | FMA activity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q5_K control | 128 | 31.66% | 197.39 | 71.12 | 36.96% |
| Q5_K selected | 168 | 24.11% | 172.48 | 38.32 | 41.21% |
| Q6_K control | 128 | 32.53% | 244.26 | 69.95 | 38.48% |
| Q6_K selected | 128 | 31.64% | 216.94 | 69.08 | 52.03% |

Q6_K benefited from fewer instructions and greater use of the arithmetic units with four rows. Its long kernel requested more sectors than the eight-row alternative. No profiled variant recorded local load sectors. The hardware counters cover a separate profile using seed 61. Kernel durations in those captures are excluded from the unprofiled rates.
