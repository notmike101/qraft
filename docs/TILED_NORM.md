# One barrier for residual normalization and packing

[Performance](PERFORMANCE.md) · [Kernel](../src/inject_tile.cuh) · [CUDA experiment](../tests/lane_group.cu) · [Reproduction guide](../benchmarks/README.md)

## What changed

During a verification batch, the engine adds each sublayer's output to four residual branches. It normalizes each 2,048-element branch, then uses two layouts of the result. The mixing kernel reads a plain array. A Q8 projection reads groups of four elements separated by 32 positions.

The previous kernel computes the norm, writes normalized values into a shared array, and synchronizes the block before reading that array in packed order. The v37 kernel writes the residual values to shared memory while computing the norm. **One barrier** makes both the shared values and the eight partial sums available. The reader applies the normalization and writes both layouts. Loading the normalization weights early gave a larger improvement than shortening the reduction alone.

Each thread still accumulates the same eight squares in order. Each warp still performs the original XOR sum. In the second reduction, the eight warp sums occupy lanes 0 through 7 and the other 24 lanes originally hold zero. Because the sums are nonnegative, the first two steps add only zero. The new kernel repeats the eight sums within the warp and performs XOR distances 4, 2 and 1. The downstream projections see the same data layout and precision.

The `--tile-norm` switch requires `--lane-mixer`. It changes the post-injection path at verification widths 2, 3, 4, 6 and 8. It leaves scalar generation, prompt processing, model weights, routing, sampling and the width policy unchanged. Omit the switch for the previous path.

## Screening

Build the optional target and run it twice on an idle GPU with the [model files](../benchmarks/README.md#model-files) in place.

```powershell
cmake --build build --parallel 2 --target inject_tile
.\build\inject_tile.exe
.\build\inject_tile.exe
```

The sweep uses 32 checkpoint matrices, deterministic inputs and the in-place Q8 layout. Each graph includes injection, normalization, packing and the following 260-row projection. Before timing, each arm must match the control's residuals, normalized values and projection results bit for bit. Every packed entry is also checked against the corresponding normalized value. Ten passes alternate order, each with six graph executions. The figures below are changes in median time for mode 8 versus mode 0. Negative values mean less time.

| Width | First process | Second process |
|---:|---:|---:|
| 2 | −8.10% | −7.86% |
| 3 | −7.33% | −7.37% |
| 4 | −7.62% | −7.66% |
| 6 | −7.13% | −7.21% |
| 8 | −5.49% | −5.55% |

The [first sweep](../benchmarks/v37-a.txt) and [second sweep](../benchmarks/v37-b.txt) contain every arm. These percentages apply to the tested operations only. The [audit script](../tools/check37.py) checks the original local logs and requires historical process archives for comparisons.

## Target correctness

The [block test](../tests/block.cu) uses a 150,000-token prefix and a fixed 24-position continuation. With the opt-in path enabled, the target matched the original scalar logits bit for bit at widths 1, 2, 3, 4, 6 and 8. Each width covers 5,959,680 logits. The rollback test passed all 29 cases including 66,181,120 bytes of state and 7,201,280 divergent continuation logits. It also compared three planes apiece for 29,966 forced expert loads. These archived tests require the original local fixtures.

After building the verifier, use the [v33 options](../benchmarks/v33-args.json) and add the switch for a fresh run. Leave off `--launch-clock` and any profiler while measuring speed.

```powershell
$options = @(Get-Content benchmarks/v33-args.json -Raw | ConvertFrom-Json)
& .\build\spec150.exe @options --tile-norm
```

## Nsight Compute

A separate width-four replay of each injection kernel used the same launch dimensions, 16 blocks of 256 threads. Nsight Compute collected 14 passes per kernel. The new kernel used six more registers per thread, with nearly the same achieved occupancy. The duration fell 24.7% in this isolated replay. The larger test above also includes projection work, which explains why its relative improvement is smaller.

| Measurement | Previous kernel | Tiled kernel |
|---|---:|---:|
| Duration | 7.78 μs | 5.86 μs |
| Registers per thread | 32 | 38 |
| Achieved occupancy | 16.57% | 16.50% |
| Warp cycles per issued instruction | 51.45 | 36.72 |

```powershell
ncu.bat --profile-from-start off --kernel-name-base function --kernel-name "regex:inject.*" --section SpeedOfLight --section LaunchStats --section Occupancy --section WarpStateStats --export inject-check .\build\inject_tile.exe --profile
```

## Paired generation with a saved prefix

The [paired comparison](../benchmarks/v37-saved.txt) used one executable with 65,536 proposal rows and an archived 150K prefix. Each process produced six responses. The same machine ran control, tiled, tiled, control in that order.

| Pair | Control | Tiled | Change |
|---|---:|---:|---:|
| Control first | 272.92 tok/s | 277.70 tok/s | +1.75% |
| Tiled first | 276.68 tok/s | 278.49 tok/s | +0.65% |

All four processes matched the 2,131 visible IDs and rendered bytes. Each needed 545 verification rounds, accepted 1,586 of 1,867 proposals, requested 890 expert fills and 94,321 KV pages, and reported 682 MiB free at the lowest response boundary. The difference between the two controls illustrates timing variation. Restoring this diagnostic snapshot also leaves fewer free bytes and a different expert allocation than fresh prefill.
