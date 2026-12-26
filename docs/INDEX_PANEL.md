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
