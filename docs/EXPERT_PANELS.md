# Router scores and expert down projections

[Overview](../README.md) · [Benchmark protocol](../benchmarks/README.md) · [Architecture](ARCHITECTURE.md)

Two operations repeat in all forty layers of a verification pass. Every proposed position uses the same router matrix and the same shared expert. The routed experts can differ by position. v43 exploits the guaranteed reuse while keeping all of the routed work. Both switches default to off. They leave fresh prompt processing, sampling and cache placement alone.

## What runs on the GPU

* [`--route-panel`](../src/route_panel.cuh) reads 256 expert rows and one shared gate row. A lane accumulates 64 FP32 products in the original order, followed by the original warp reduction. At width one, the loop is fully unrolled. At widths two to four, neighboring blocks visit different positions for the same group of rows. At widths six and eight, a warp uses each weight twice. The BF16 path is unchanged.
* [`--panel-down`](../src/panel_down.cuh) assigns four adjacent output rows to a warp. For the shared expert, the warp reads Q8 weights and scales once for two or four positions. Each accumulator still rounds activation times scale before multiplying by the quantized weight. An incomplete group reads the last valid input and suppresses the extra writes. A separate branch in the same grid handles the routed experts. It uses the [shifted Q5_K conversion](SHIFT_GATE.md) and the existing signed Q6_K layout. Some variants detect when a fourth route slot simply repeats the third. Width one keeps its previous down kernel.

| Positions | Router arm and threads | Q5_K down arm and shared group | Q6_K down arm and shared group |
|---:|---|---|---|
| 1 | 3, 64 | Original | Original |
| 2 | 6, 64 | 4, pair last | 2, pair first |
| 3, 4 | 9, 32 | 9, four first | 9, four first |
| 6, 8 | 13, 64 | 4, pair last | 9, four first |

First and last describe the shared groups' order in the grid. The device schedules the blocks. Arm numbers refer to [route_panel](../tests/route_panel.cu) and the `Q4_PANEL_TUNE` branch in [gate_tiles](../tests/gate_tiles.cu). The initial down screen used a different set of arms.

## Isolated measurements

The [timing table](../benchmarks/v43-panels.csv) contains 1,360 medians from CUDA graphs. Values below average the medians in microseconds per layer. Each cell shows control → selected variant. The down measurements include both the routed and shared outputs.

| Positions | FP32 router | Q5_K down | Q6_K down |
|---:|---:|---:|---:|
| 1 | 5.115 → 4.452 | — | — |
| 2 | 5.530 → 4.582 | 19.039 → 17.138 | 20.182 → 18.660 |
| 3 | 5.996 → 5.028 | 25.543 → 23.895 | 27.099 → 25.102 |
| 4 | 6.668 → 4.871 | 34.957 → 30.802 | 36.413 → 32.369 |
| 6 | 8.643 → 6.390 | 48.557 → 43.056 | 49.724 → 45.281 |
| 8 | 10.688 → 6.469 | 61.126 → 54.130 | 62.426 → 56.005 |

The router screen used the model's forty sets of weights with seeded test activations. It checked all scores and untouched slots against the FP32 control. Two processes each tested 20 arms in ten alternating passes with ten replays per sample.

The down screens used activations, routes and weights captured 24 and 96 positions beyond a restored 150K checkpoint. Each screen ran twice. Each process tested 14 arms in eight alternating passes with three replays per sample, separating the sixteen Q5_K layers from the twenty-four Q6_K layers. Every arm had to reproduce the full routed and shared output bytes before timing. The selected arms beat the controls at both offsets in both processes. These are the observations used to select the arms. The independent generation tests below measure the net effect.

Weighting these isolated differences by [v42 round counts](../benchmarks/v42-session-widths.csv) predicts savings of 226 µs per fixed round and 94 µs per agent round. Those figures exclude interactions with the rest of verification and PCIe transfers.

## Nsight Compute and generated code

In the [one-launch profiles](../benchmarks/v43-counters.txt) the width-eight router took 12.80 µs with the original layout and 8.51 µs with paired positions. Its L1/TEX hit rate rose from 37.16% to 61.88% while achieved occupancy fell from 46.14% to 24.14%. At width six, the Q5_K control took 54.11 µs. Pairing the shared rows took 49.15 µs. Adding the shifted conversion brought that to 47.39 µs.

[SM86 opcode sequences](../benchmarks/v43-sass.txt) matched between the isolated and integrated builds for all three router and four down specializations. The 32-thread and 64-thread launches can use the same compiled router function. The hashes omit operands and predicates. Some down specializations contain local loads and stores. The five profiled launches reported zero local and shared spill requests. Other route patterns can exercise different branches.

## Reproduction

Use the [model paths and benchmark setup](../benchmarks/README.md#model-files). The down screens and block tests require the local 150K checkpoint. Use one GPU process at a time.

```powershell
cmake --build build --parallel 2 --target route_panel panel_down panel_tune blockcost spec150
.\build\route_panel.exe
.\build\panel_down.exe --score-panel
.\build\panel_tune.exe --score-panel
.\build\blockcost.exe --expert-panels-profile
.\build\blockcost.exe --expert-panels-rollback
python tools/check43.py
```

The final command reads the published CSVs without a GPU. The block tests matched 5,959,680 logits at each of six widths and passed 29 rollback cases covering 66,181,120 state bytes and 7,201,280 divergent logits. The forced-load test checked 89,898 planes across 29,966 loads.

To repeat the counter comparisons, use separate output names for each launch. The profiling switch selects width eight for the router and width six for the down projection.

```powershell
$opts = @('--profile-from-start','off','--kernel-name-base','function','--launch-count','1',
          '--section','SpeedOfLight','--section','LaunchStats','--section','Occupancy',
          '--section','WarpStateStats','--section','MemoryWorkloadAnalysis')
foreach ($name in 'routerDot','routePanel') {
    ncu.bat @opts --kernel-name $name --export "router-$name" .\build\route_panel.exe 13
}
$old = $env:Q4_PROFILE_ARM
try {
    $env:Q4_PROFILE_ARM = '0'
    ncu.bat @opts --kernel-name rowDown --export original .\build\panel_down.exe --score-panel-profile
    $env:Q4_PROFILE_ARM = '3'
    ncu.bat @opts --kernel-name panelDown --export paired .\build\panel_down.exe --score-panel-profile
    $env:Q4_PROFILE_ARM = '4'
    ncu.bat @opts --kernel-name panelDown --export shifted .\build\panel_tune.exe --score-panel-profile
} finally {
    $env:Q4_PROFILE_ARM = $old
}
```

## Separating the two switches

The [eight restored runs](../benchmarks/v43-saved.txt) used a single binary. Each started from the saved 150K checkpoint, generated all six answers, and exited. The first four tested control, router, down and both. The last four reversed that order.

| Switches | First pass tok/s | Reverse pass tok/s | Pooled tok/s | Verification saved across both runs |
|---|---:|---:|---:|---:|
| Neither | 284.98 | 287.84 | 286.41 | — |
| Router | 288.52 | 289.95 | 289.23 | 144.0 ms |
| Down | 289.70 | 290.33 | 290.01 | 186.7 ms |
| Both | 291.87 | 292.05 | 291.96 | 291.6 ms |

The [width totals](../benchmarks/v43-widths.csv) give 268 µs less verification per round with both switches, a 1.94% gain in pooled visible throughput. The controls themselves differed by 1.00%. Each process ran 545 rounds with 1,867 proposals, 1,586 acceptances and 890 expert misses. The generated IDs, rendered output, EOS, rollback counts, expert and KV requests matched. Starting from a checkpoint changes the opening placement. Compare these rates within this table.
## Two fresh starts at 150K

Both independent starts used the same [arguments](../benchmarks/v43-args.json), a 65,536-row draft and a 248,320-row target with full sampling. Each evaluated the full 150,000-token coding prompt on seed 16. Seeds 17–21 each restored that prefix. The output reserve stayed at 512. All timings here exclude profilers.

| Seed | v42 pooled tok/s | v43 A | v43 B | v43 pooled | Observed ms/round | Budget at 300 tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 258.68 | 262.08 | 261.59 | 261.84 | 14.331 | 12.508 |
| 17 | 268.84 | 273.40 | 271.41 | 272.40 | 12.730 | 11.559 |
| 18 | 294.96 | 300.46 | 299.94 | 300.20 | 13.967 | 13.976 |
| 19 | 286.00 | 290.57 | 286.54 | 288.54 | 13.077 | 12.578 |
| 20 | 275.11 | 280.61 | 279.45 | 280.03 | 13.683 | 12.772 |
| 21 | 341.27 | 349.64 | 347.81 | 348.72 | 14.834 | 17.244 |

The [two starts](../benchmarks/coding150k.csv) reached 286.86 and 285.29 tok/s. Across 4,250 first-to-last intervals the combined rate of **286.07 tok/s** beat v42 by 1.49% and v4-slim by 87.37%. Fresh generation pooled at 261.84 and warm generation at 291.94 tok/s. Only three of twelve streams cleared 300. Seed 18 crossed the line on the first start and missed by 0.06 tok/s on the second.

[Verification](../benchmarks/v43-widths.csv) took 207.43 ms less than in the two historical v42 starts, including 113.91 ms saved at width eight. Streaming fell by 221.02 ms in total. The [average round](../benchmarks/v43-cost.txt) took 13.63 ms, with 11.73 ms in the target and 1.63 ms in the draft. At this acceptance rate the 305.351 tok/s goal allows 12.77 ms per round. Reaching it takes another 6.74% in throughput. The slowest individual stream needs 14.68% more to reach 300.

The [fingerprints](../benchmarks/recordings.json) and local byte comparisons matched v4-slim on prompt tokens, 4,262 output tokens, rendered answers and twelve EOS stops. The same generated-code errors remain. The seed 17 answer fails an included assertion, and seeds 17, 19 and 20 fail a fractional-input probe. Output parity on this task does not establish general accuracy.

### Fresh prefill and hardware

[Fresh prefill](../benchmarks/v43-prefill.csv) took 155.27 and 157.56 seconds, averaging 156.41 seconds or 959 prompt tokens/s. The mean fell 0.46 s relative to v42. Neither new kernel runs during prefill and the two starts differed by 2.29 s. Both still scheduled 52 uploads totaling 25.30 GB. The first visible token took 157.74 s on average, excluding 8.84 s of model load. Including the first-token waits, the two fresh requests delivered 2.39 tok/s.

[Hardware samples](../benchmarks/v43-host.txt) showed PCIe Gen3 ×8 under load. GPU utilization medians were 100% during prompt processing and 98% during generation. Median receive rates during generation were 379 and 417 MiB/s. Each process requested 1.957 GB of expert weights and 0.773 GB of KV fills for the six answers, unchanged from v42. These logical requests and sampled wire rates measure different things.

CUDA reported 748 MiB free at every reply boundary. The process peaked at 46.00 GiB of working set. WDDM samples reached 22.32 GiB dedicated and 23.07 GiB shared memory, including host backing. Sampling can miss short-lived allocations and paging.

For the [150K protocol](../benchmarks/README.md#fixed-150k-experiment), use the [v42 arguments](../benchmarks/v42-args.json) with `--route-panel --panel-down`. Drop either flag to isolate the other change. `python tools/check43.py timing` recomputes the per-width differences using the published tables.

## Four-turn coding investigation

The [session](../benchmarks/sessions.csv) opened with the same 74 files and 192,574 tokens as the v42 cache investigation. By the last answer the model had 199,194 occupied positions. The four replies streamed at 165.38, 177.23, 183.25 and 175.27 tok/s. All 4,515 visible IDs, rendered answers, turn checks and stop conditions matched v42. The first answer still hit its 1,536-token limit and contained a calculation error.

| Measurement | v42 | v43 |
|---|---:|---:|
| Fresh prefill | 210.26 s | 209.96 s |
| Median follow-up time to first token | 1.93 s | 1.89 s |
| Visible generation | 172.70 tok/s | 173.98 tok/s |
| Follow-ups including first-token waits | 133.10 tok/s | 134.52 tok/s |
| Target verification | 21.779 s | 21.545 s |
| Streaming over 4,511 intervals | 26.120 s | 25.929 s |

Generation improved 0.74%, a 191 ms reduction in a single comparison. The whole process took 254.49 s, or 17.74 visible tokens/s including startup and input. [Widths four, six and eight](../benchmarks/v43-session-widths.csv) accounted for 24.24% of verification time compared with 71.47% for the fixed fixture. The two-position path saved 94 ms over 727 rounds. The session requested 24.676 GB of expert weights and 3.403 GB of KV fills, equal to v42. CUDA reported at least 860 MiB free at turn boundaries. The active link remained PCIe Gen3 ×8.

With the archived `agent15-cache-b` inputs, run `.\tools\bench-agent.ps1 -Case cache -Tag both -RoutePanel -PanelDown -Candidate build/spec150.exe`. The measured session reused a frozen history. See the [benchmark guide](../benchmarks/README.md) for the local input requirements and how to run with a different history.

## Nsight Systems and PCIe overlap

Both [captures](../benchmarks/v43-trace.txt) use the same binary as the fresh runs. Each restored 150K tokens and forced four rounds at width eight. To leave room for node tracing, the draft used 32,768 vocabulary rows. The target still evaluated 248,320. These short captures provide kernel timings only. For generation rates see the unprofiled results above.

| Four rounds | Control | Both switches |
|---|---:|---:|
| Router, 160 launches | 1.766 ms | 1.080 ms |
| Down projection, 160 launches | 8.989 ms | 8.224 ms |
| Expert gate products, 160 launches | 14.064 ms | 14.477 ms |
| First kernel start to last kernel end | 80.900 ms | 79.237 ms |

The two modified kernels saved a combined 1.45 ms. The unchanged gate product varied by 0.41 ms and remains the largest kernel by summed time. For the [host-backed weights](../src/residency.cuh) and [KV pages](../src/kvfifo.cuh), the trace shows when fill kernels run alone and when they overlap other kernels.

| Fill path with both switches | Active | Overlap with other kernels | Alone |
|---|---:|---:|---:|
| Gate and up weights | 1.571 ms | 0.000 ms | 1.571 ms |
| Down weights | 1.114 ms | 0.795 ms | 0.319 ms |
| KV pages | 1.143 ms | 0.000 ms | 1.143 ms |
| All fills | 3.828 ms | 0.795 ms | 3.032 ms |

About 71% of down-weight fill time overlapped other kernels. The gate and up weights plus KV pages ran alone for 0.678 ms per forced round. The [analysis script](../tools/panel_trace.py) takes the union of GPU kernel intervals, then subtracts the active time remaining after excluding a given fill family. Durations include empty launches and all kernel overhead. They cannot measure bytes on the bus or predict the time a new schedule would save. A useful next test would make the resident part of the gate projection available while missing experts load.

For the original local archives, the commands below check both the executable hash and the launch counts. Use unused labels for the two captures.

```powershell
.\tools\profile19.ps1 -Arm v43-ref -Label v43-before32 -WidthEight
.\tools\profile19.ps1 -Arm v43-both -Label v43-after32 -WidthEight
python tools/panel_trace.py v43-before32 v43-after32
```

## Keeping recently used experts resident

The [earlier retention study](EXPERT_AGING.md) explored how to count use. This [offline replay](../tools/recent43.py) adds a grace period to the existing frequency score. The opening placement, per-layer byte budgets, 96 protected experts per layer and all active routes stay fixed. On a miss the cache prefers to evict a resident untouched in the previous *W* target batches. Inside each group it evicts the lowest frequency score first. If necessary it evicts recently touched residents too. A zero window reproduces the live totals for each reply and turn. No route IDs or learned settings enter generation.

The archived v38 fixed and v34 agent demand traces matched v43 on generated IDs, output bytes and width counts. The [table](../benchmarks/v43-recent.csv) reports logical requests in bytes. Fixed parts 0–5 correspond to seeds 16–21. In the agent session, even parts are known input and odd parts are generation. A nonempty fill counts one layer and batch with at least one miss. It may load multiple experts.

| Workload | Live policy | 16-batch grace period | Reduction |
|---|---:|---:|---:|
| Fixed, first answer | 908.89 MB | 908.89 MB | 0% |
| Fixed, all six answers | 1,956.56 MB | 1,954.26 MB | 0.12% |
| Agent, known input | 11,557.52 MB | 10,220.51 MB | 11.57% |
| Agent, generation | 13,118.66 MB | 12,624.19 MB | 3.77% |
| Agent, total | 24,676.18 MB | 22,844.70 MB | 7.42% |

Of eight positive windows from 1 to 128 batches, 16 gave the lowest overall traffic on this one agent session. It saved 892 expert loads there, versus just one on the fixed task. Most of the 1.83 GB difference came from reading tool results between answers. This experiment did not time a new GPU policy. The current implementation keeps the existing eviction rule.

Run `python tools/recent43.py` to check the published data. With NumPy, `python tests/panels43.py` exercises overlapping intervals and two synthetic eviction cases, including a full set of 64 active routes. Rebuilding the table with `python tools/recent43.py export` also needs the archived route and session files.
