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
