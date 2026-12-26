# Scoring sparse attention blocks at long context

[CUDA implementation](../src/index_panel.cuh) · [Kernel tests](../tests/index_panel.cu) · [Measurements](../benchmarks/v42-index.csv) · [Offline check](../tools/check42.py)

The sparse attention layer pools each complete group of four positions into one key for the index. A query at 150,000 occupied positions has about 37,500 keys to score before the selector keeps 512 blocks. Each of the ten sparse layers repeats that search. The selected KV rows and the unfinished tail still go through the existing attention path.

## Sharing keys across queries

With `--score-panel`, two groups of sixteen lanes in a warp each visit two keys and two queries at a time. Each lane accumulates the same four products per original partial sum. The first XOR distance of 16 becomes a local addition. [Distributed reductions](REDUCTIONS.md) finish the other distances across lanes. A lane that owns a finished pair combines the four rectified head scores in their original order. At width three, each group handles four keys for a single query to avoid an unused fourth query.

The grid also changes which blocks can reuse data. At widths six and eight, adjacent thread blocks score the same keys against different query pairs. Prefill uses the same layout with fewer blocks along the key dimension and more query pairs. Each query has its own causal limit. The kernel leaves the dense region through 512 complete blocks alone and never writes scores beyond a query's limit. The original scalar kernel remains in service.

The storage layout, index precision, 512-block budget, tie breaking, expert policy and target sampler stay unchanged. Better reuse in GPU L2 can save device memory traffic. It does not directly save PCIe transfers.

## Isolated tests

The harness uses deterministic synthetic FP32 queries and FP16 index keys. It compares every output byte with the original kernel, including untouched sentinel values in masked positions. Cases cover starts at positions 2,047 and 2,051, the end of a 262,144-position allocation, an odd batch and a 240-position tail. The scalar test also checks the block filter's counters. CUDA graphs time 40 launches per pass for widths up to eight and two launches for prompt batches. Six passes alternate order.

The table uses medians in microseconds per launch. Each candidate is compared with the control in the same group of trials at position 150,000. The grid column gives the candidate's block count along the key dimension. The control always uses the original launch geometry.

| Positions | Arm | Grid | Original | Panel | Time saved |
|---:|---:|---:|---:|---:|---:|
| 2 | 35 | 512 | 20.81 | 15.46 | 25.71% |
| 3 | 7 | 128 | 34.78 | 20.19 | 41.96% |
| 4 | 18 | 128 | 36.20 | 21.48 | 40.67% |
| 6 | 35 | 512 | 54.96 | 31.13 | 43.37% |
| 8 | 35 | 512 | 72.93 | 40.09 | 45.03% |
| 256 | 35 | 16 | 1,307.13 | 942.30 | 27.91% |

The [full table](../benchmarks/v42-index.csv) contains 1,840 medians. The second screen repeats the selected comparisons at 32,768, 75,000, 150,000, 198,000 and 252,000 positions. Each of those 30 comparisons favored the selected arm. The compiler, clock and cache state can affect which arm is fastest.

## GPU counters

[Nsight Compute](../benchmarks/v42-counters.txt) profiled the control and candidate once per shape at position 150,000. The width-eight kernel used more registers per thread, rising from 96 to 113, while warp cycles per issued instruction fell from 10.06 to 5.99. All six launches recorded zero local and shared spilling requests.

| Positions | L2 hit rate, original | L2 hit rate, panel | Original duration | Panel duration |
|---:|---:|---:|---:|---:|
| 3 | 10.69% | 67.68% | 36.38 µs | 21.06 µs |
| 8 | 13.94% | 76.02% | 71.55 µs | 39.87 µs |
| 256 | 75.11% | 99.85% | 1.23 ms | 861.06 µs |

## Two fresh starts at 150K

Each independent process evaluated all 150,000 prompt tokens with 512 positions reserved for output. Seeds 16 through 21 generated one fresh answer and five prefix hits. Both processes used a 65,536-row DFlash2 head, all 248,320 target rows and the v41 sampler. The profiler was off.

| Seed | v41 pooled tok/s | v42 A | v42 B | v42 pooled tok/s | Observed ms/round | Allowed at 300 tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 256.22 | 259.25 | 258.11 | 258.68 | 14.506 | 12.508 |
| 17 | 265.62 | 269.25 | 268.44 | 268.84 | 12.898 | 11.559 |
| 18 | 291.02 | 295.72 | 294.20 | 294.96 | 14.215 | 13.976 |
| 19 | 281.54 | 285.96 | 286.03 | 286.00 | 13.194 | 12.578 |
| 20 | 272.51 | 276.51 | 273.71 | 275.11 | 13.928 | 12.772 |
| 21 | 335.22 | 340.52 | 342.03 | 341.27 | 15.158 | 17.244 |

The [stream measurements](../benchmarks/coding150k.csv) give 282.40 and 281.36 tok/s for the two starts. Across 4,250 intervals, **281.88 tok/s** is 1.25% above v41 and 84.63% above v4-slim. Only seed 21 passed 300 tok/s, twice. The columns in milliseconds divide streaming time and allowed time by the actual round count. At the measured acceptance rate, seed 16 needs about 2.00 ms less per round. The [pooled budget](../benchmarks/v42-cost.txt) requires 12.77 ms per round, down from 13.83 ms.

The [width breakdown](../benchmarks/v42-widths.csv) shows 192.24 ms less target verification work across the twelve replies. Width eight accounted for 93.97 ms. Scalar verification, which retained the old implementation, changed by 1.19 ms in total. Visible streaming took 188.46 ms less than v41. The v41 comparison uses historical starts. The separate [saved-prefix comparison](../benchmarks/v42-saved.txt) alternated the switch with the same executable. Control, candidate, candidate and control ran at 280.65, 287.00, 286.10 and 284.26 tok/s. Both orders favored the change, with a pooled increase from 282.44 to 286.55 tok/s across these cached runs.

All 4,262 visible IDs, output bytes and EOS stops matched v4-slim. The [recordings](../benchmarks/recordings.json) identify the files used. The original seed 17 assertion failure and the fractional-input failures on seeds 17, 19 and 20 remain. The separate checkpoint test matched 5,959,680 logits at each of six widths. All 29 rejection cases matched 66,181,120 state bytes and 7,201,280 divergent logits. Forced evictions checked 89,898 weight planes across 29,966 loads.

### Startup, prefill and PCIe

The [two fresh prefills](../benchmarks/v42-prefill.csv) took 155.64 and 158.11 seconds. The 156.87-second mean was 0.70 seconds below v41. The 2.47-second spread between starts limits how much we can conclude about that difference. Each process still scheduled 52 uploads totaling 25.30 GB. Mean first-token time was 158.21 seconds excluding the 8.78-second mean load. Including first-token waits, the fresh requests produced 2.38 tok/s.

[Hardware sampling](../benchmarks/v42-host.txt) recorded PCIe Gen3 ×8 under load. Each process requested 1.957 GB of expert fills and 0.773 GB of KV fills during generation, unchanged from v41. Median GPU receive rates during generation were 358 and 406 MiB/s. GPU utilization medians reached 100% during prefill and 98% during generation. CUDA reported 748 MiB free at every reply boundary. WDDM samples peaked at 22.32 GiB dedicated and 23.07 GiB shared per process. The latter includes host backing. Samples cannot exclude transient paging.

## Reproduction

At the repository root, use the [configured build shell](../README.md#build-and-run) and one idle GPU. Run `python tools/check42.py` with assertions enabled to check the published tables without a GPU. To repeat the screen, use a PowerShell version that preserves native stdout bytes and an empty output directory for new records.

```powershell
cmake --build build --parallel 2 --target index_panel blockcost spec150
.\build\index_panel.exe > results/v42-screen.csv
.\build\index_panel.exe --context > results/v42-context.csv
python tools/check42.py export > results/v42-index.csv
```

For one pair of profiler launches, the four arguments give batch, position, grid and arm. The other two captures used `3 150000 128 7` and `256 150000 16 35`.

```powershell
$sections = '--section','SpeedOfLight','--section','LaunchStats','--section','Occupancy','--section','WarpStateStats','--section','MemoryWorkloadAnalysis'
ncu.bat --profile-from-start off --launch-count 2 @sections --export profiles/v42-qsa-8-striped build/index_panel.exe 8 150000 512 35
```

The [150K protocol](../benchmarks/README.md#fixed-150k-experiment) adds `--score-panel` to the [v41 arguments](../benchmarks/v41-args.json). Remove that flag for the control. The normal CLI and v4-slim fallback are unchanged.
