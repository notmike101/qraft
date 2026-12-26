# Batched PLE projections

The per-layer embedding (PLE) path reconstructs the n-gram input from the host-backed table, then uses two BF16 matrices to turn each 2,048-element vector into an 8,192-element key and a 2,048-element value. These projections occur at layer 1. Both weights live on the GPU. This experiment changes the two matrix products and leaves the lookup, weights, attention cache and sampler intact.

## Why this pair

In the [v46 Nsight Systems capture](STATE_BANKS.md#nsight-systems), the four width-eight key projections each took roughly 300 µs. Every token used a separate set of thread blocks to read the same 32 MiB of keys. At eight tokens, this issues 256 MiB of key reads before accounting for cache reuse. A single warp can reuse its weights for multiple positions without changing the order of FP32 operations.

With `--ple-rows`, one warp handles one output row. Each lane loads its usual 64 BF16 weights in the same order, converts each to FP32 once, and reuses it across the batch. Each position has a separate FP32 accumulator. The [warp reduction](../src/warp_finish.cuh) follows the same XOR addition order as the original. Three and six positions use four and eight accumulator slots for the reduction. Only valid positions reach memory. Single-token decoding and fresh prefill keep their original kernels.

## Isolated CUDA comparison

[The benchmark](../tests/ple_rows.cu) uses the real GGUF weights and deterministic FP32 inputs. It checks every output byte against the original matrix-vector kernel before timing, cycles through four weight buffers, captures 32 launches per CUDA graph and takes the median of ten passes with alternating traversal. A second pass group reverses the initial traversal and changes the input. Each reported time is the mean of the two medians. No answer tokens enter this test.

| Width | Key before, µs | Key selected, µs | Value before, µs | Value selected, µs |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 39.81 | 39.81 | 11.63 | 11.63 |
| 2 | 76.79 | 42.53 | 14.69 | 11.38 |
| 3 | 114.00 | 42.61 | 21.31 | 11.95 |
| 4 | 151.25 | 42.35 | 27.06 | 13.26 |
| 6 | 225.58 | 58.86 | 38.76 | 17.35 |
| 8 | 299.97 | 71.95 | 49.10 | 22.84 |

The [168 medians](../benchmarks/v47-ple.csv) cover both projections and six widths. Mode 0 is the reference. Modes 1–2 use one row per warp, 3–4 use two and 5–6 use four. Odd modes unroll by two and even modes by four. The engine uses mode 2 at widths 2–4 and mode 1 at 6 and 8. Reusing the scalar path at width one avoids a regression on the larger key projection. Applying these isolated savings to [v46 width counts](../benchmarks/v46-session-widths.csv) predicts about 69.6 ms less work per six fixed replies and 105.5 ms per four-turn session. These estimates exclude scheduling, cache effects and the rest of the engine.

```powershell
cmake --build build --parallel 2 --target ple_rows blockcost spec150
.\build\ple_rows.exe
python tools/check47.py screen
```

The Python check uses only the published tables. The CUDA tests require local weights. The integrated block tests additionally use the archived 150K prefix and a recorded continuation.

## Integrated tests

Both paths scored 5,959,680 identical logits at each of six widths. The rollback test compared both starting banks, every partial acceptance length and divergent next inputs. All 58 cases matched their reference state and 14,402,560 continuation logits. Forced loads matched 179,796 expert planes.

```powershell
.\build\blockcost.exe --ple-rows-profile
.\build\blockcost.exe --ple-rows-rollback
```

## Same executable, restored prefix

The [24 streams](../benchmarks/v47-saved.csv) used the same 150K checkpoint, binary and v46 settings, with `--ple-rows` toggled. Each process made 544 verification calls and accepted 1,587 proposals. Each process produced identical tokens, rendered bytes and stop positions. The width counts also matched, along with 841 expert misses and 93,935 KV misses. Each used 24,576 draft rows and the full 248,320-row target.

| Run order | Pooled tok/s | Slowest tok/s | Mean verification ms |
| --- | ---: | ---: | ---: |
| Original | 298.21 | 279.06 | 11.483 |
| Batched | 302.96 | 281.90 | 11.274 |
| Batched | 303.22 | 282.29 | 11.252 |
| Original | 300.96 | 279.26 | 11.360 |

Across the two orders the original ran at 299.58 tok/s and the candidate at 303.09 (+1.17%). These are restored-prefix screens. Run `python tools/check47.py` for the published comparison or `python tools/check47.py saved` with the local binaries and logs to recheck settings and IDs.

## Nsight Systems in the full verifier

Both traces forced four width-eight rounds and recorded 4,920 kernels from the same executable. In each round the two projections immediately precede the embedding gate on its CUDA stream. Their combined mean time fell from 348.38 to 91.54 µs, a 73.72% reduction. Each trace retained the full target projection, 24,576 proposal rows, 160 routed gates and two partial replays.

| Projection | Reference grid | Batched grid | Reference µs | Batched µs |
| --- | --- | --- | ---: | ---: |
| Key | 2,048 × 8 | 2,048 × 1 | 299.88 | 68.26 |
| Value | 512 × 8 | 512 × 1 | 48.50 | 23.28 |

Run `python tools/trace47.py` to inspect the [recorded categories](../benchmarks/v47-trace.csv) without a GPU. The table separates the two PLE projections from the remaining matrix products. In the batched trace, expert products accounted for 32.80% of summed kernel time, other matrix products 17.37% and residual mixing 11.73%. Kernels can overlap, and forcing width eight changes the workload.

The traces confirm that the engine dispatched the intended kernels. They do not measure unprofiled generation speed. With the saved-prefix logs and archived executables, use unused labels for new captures.

```powershell
.\tools\profile19.ps1 -Arm v47-base -Label v47-base-trace -DraftRows 24576 -WidthEight
.\tools\profile19.ps1 -Arm v47-ple -Label v47-ple-trace -DraftRows 24576 -WidthEight
python tools/trace47.py --export
```

## Two independent fresh starts

The [v47 configuration](../benchmarks/v47-args.json) adds only `--ple-rows` to [v46](../benchmarks/v46-args.json). Each unprofiled process evaluated all 150,000 coding tokens, reserved 512 positions and served five more replies from the complete cached prefix. The prompt, all 4,262 visible IDs, rendered bytes and 12 EOS stops matched the v4-slim recordings. Both v46 and v47 used the same proposals by count, acceptances, rollback counts, width counts, 1,610 expert misses and 187,870 KV misses across the two starts.

| Metric | A | B |
| --- | ---: | ---: |
| Fresh prefill | 155.10 s | 157.23 s |
| Fresh first token, excluding load | 156.38 s | 158.51 s |
| Median prefix-hit first token | 0.364 ms | 0.330 ms |
| Pooled over six replies | 298.71 tok/s | 297.76 tok/s |
| Pooled over five warm replies | 302.89 tok/s | 302.33 tok/s |
| Minimum free memory at reply boundaries | 692 MiB | 692 MiB |

Across both starts, v47 delivered **298.234 tok/s** over 4,250 visible intervals, 95.34% above the frozen 152.675430 baseline. Streaming took 14.251 seconds, 95.19 ms less than v46 (+0.67% throughput). Mean prefill increased from 155.13 to 156.17 seconds despite the identical [sweep schedule](../benchmarks/v47-prefill.csv). The change is smaller than the difference between starts. Including first-token waits, the two fresh requests delivered 2.39 tok/s and all twelve delivered 12.95 tok/s.

### Remaining time by seed

| Seed | v46 pooled tok/s | v47 A | v47 B | v47 pooled tok/s | Mean ms/round | Budget at 300 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 278.20 | 280.83 | 278.37 | 279.59 | 13.692 | 12.761 |
| 17 | 280.45 | 281.60 | 282.11 | 281.85 | 12.392 | 11.643 |
| 18 | 309.92 | 314.57 | 313.65 | 314.11 | 13.189 | 13.810 |
| 19 | 294.75 | 295.12 | 291.63 | 293.37 | 12.528 | 12.251 |
| 20 | 287.81 | 291.62 | 291.86 | 291.74 | 13.134 | 12.772 |
| 21 | 361.50 | 363.86 | 363.79 | 363.83 | 14.497 | 17.582 |

The pooled threshold of 305.351 tok/s requires 332.14 ms less streaming time. The slowest reply needs 7.77% higher throughput for 300 tok/s. Only seeds 18 and 21 cleared 300 in both starts. Seed 19 regressed slightly on average. The [mean round time](../benchmarks/v47-cost.txt) was 13.098 ms, including 11.465 ms of target verification. Recompute the per-seed budgets with `python tools/check47.py budget`.

[Hardware readings](../benchmarks/v47-host.txt) showed PCIe Gen3 ×8 under load, median GPU utilization of 100% during prefill and 98% during generation in each start, and a maximum sampled temperature of 78.53 °C. WDDM recorded peaks of 22.37 GiB dedicated and 23.03 GiB shared. At least 69.96 GiB of physical RAM remained available in the host samples. CPU use during generation averaged about one logical core. The engine requested 3.399 GB of expert and 1.539 GB of KV transfers across both starts, unchanged from v46. These are application counts, separate from device-wide PCIe samples.

Independent integer probes passed. The same generated assertion failed for seed 17 and the same fractional cases failed for seeds 17, 19 and 20. Identical output on this prompt does not establish general accuracy. For raw log checks use `python tools/check47.py fixed`. The [benchmark guide](../benchmarks/README.md) includes the unchanged v4-slim fallback.

## Four-turn coding investigation

The frozen 74-file investigation started at 192,574 tokens. Each turn added tool feedback or answered a question about caching and data movement. With the same v47 executable, all four replies matched v46 on 4,515 visible tokens, rendered bytes, stops, checks and cache requests. The first reply hit its length cap and retained a calculation error. Later replies stopped at EOS.

| Task | Final context | Output tokens | v46 tok/s | v47 tok/s |
| --- | ---: | ---: | ---: | ---: |
| Cache trace | 194,110 | 1,536 | 170.40 | 171.37 |
| Traffic analysis | 195,328 | 612 | 180.78 | 181.00 |
| Throughput bound | 197,260 | 1,185 | 188.34 | 188.30 |
| Handoff | 199,194 | 1,182 | 179.67 | 181.24 |

Pooled visible generation rose 0.44%, from 178.67 to 179.46 tok/s. Total first-to-last streaming time fell by 110.78 ms over four replies. Prefill took 209.77 seconds, up from 209.48. Median follow-up time to first token was 1.84 seconds. Follow-ups delivered 138.80 tok/s including those waits. The full process took 253.32 seconds including load and prefill, giving 17.82 tok/s overall. The difference is small and each build has one session.

[Width counts](../benchmarks/v47-session-widths.csv) show that 1,173 of 2,525 agent rounds were scalar, where v47 uses the original kernel. Widths four and above accounted for 23.78% of agent verification time and 70.47% on the fixed prompt. Generation requested 21.995 GB of expert weights and 3.419 GB of KV data, with 10,522 expert misses. At least 812 MiB of GPU memory remained at reply boundaries and PCIe ran at Gen3 ×8. Use `python tools/check47.py agent` with the local archives to compare the two sessions.

## Delivery within each reply

Run `python tools/pace_report.py` from the repository root to turn the [published timing data](../benchmarks/v47-pacing.csv) into a local report at `results/v47-pacing.html`. The [benchmark guide](../benchmarks/README.md#compare-delivery-within-a-reply) explains the units. The report compares 64 consecutive visible token intervals at a time. It excludes the wait for the first token and never crosses a reply boundary.

| Workload | Whole-reply pooled tok/s | Slowest window | 5th percentile | Median window | Longest gap | Gaps over 20 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed v46 | 296.26 | 194.01 | 231.37 | 320.51 | 33.18 ms | 30 |
| Fixed v47 | 298.23 | 191.08 | 231.91 | 322.79 | 32.57 ms | 23 |
| Agent v46 | 178.67 | 107.14 | 145.89 | 180.72 | 48.63 ms | 40 |
| Agent v47 | 179.46 | 107.72 | 146.22 | 181.97 | 47.69 ms | 35 |

The fixed run had 3,160 gaps under 0.1 ms out of 4,250, because a verification round can emit several tokens together. Only 1,985 of 4,511 gaps were that short on the agent workload. The slowest fixed window regressed despite the increase in pooled throughput. These overlapping windows describe when tokens arrive. The performance target still applies to whole streams.
