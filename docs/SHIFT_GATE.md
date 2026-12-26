# Fewer shifts in the routed expert gate

[Performance history](PERFORMANCE.md) · [CUDA implementation](../src/dual.cuh) · [Screening code](../tests/gate_tiles.cu) · [Recompute the comparison](../tools/check39.py)

## Why target wide verification?

In [v38](THREE_POSITIONS.md), batches of four, six or eight positions accounted for 312 of 545 verification rounds per process. Width eight alone used 5.44 seconds of target verification across the two starts. A single routed gate kernel processes Q4_K or Q5_K weights for each layer. It computes both the gate and up projections and applies the activation function before returning the results to the original route slots.

A [four-round Nsight Systems trace](../benchmarks/v39-capture.txt) forced width eight on the saved 150K prefix to capture this shape consistently. In 5,123 kernel launches the 160 gates accounted for 14.281 ms, the 160 routed down projections for 9.044 ms and the joint Q8 projections for 7.181 ms. The gate grid had 68 groups and the down grid had 72 for each layer. The profiler used 32,768 draft rows for memory headroom and all 248,320 target rows. The forced cost table and smaller draft vocabulary apply only to this diagnostic.

A separate Nsight Compute capture of one width-eight Q4_K control launch measured 102.88 µs, 74.53% SM throughput, 65.63% DRAM throughput, 610.31 GB/s memory throughput, 86.02% L1/TEX hits and 13.23% L2 hits. Register use was 64 per thread and achieved occupancy was 60.49%. This one replayed launch characterizes the control. The direct comparison uses CUDA events with profiling off.

## Exact conversion

Let `p` be a quantized code times its six-bit integer scale. The previous implementation extracts each code by shifting and masking. The new one leaves some codes shifted by `h` bits. For Q4_K, the shifts within each group of four are 0, 4, 8 and 12 bits. For Q5_K the first two groups of three use 0, 5 and 10. A final pair spans the last two bits of the word and the eight-bit side field.

The bit pattern of FP32 `2^(23-h)` has a zero fraction. Adding `p << h` to that bit pattern and interpreting it as a float yields exactly `2^(23-h) + p`. For Q4_K the largest shifted product is `63 × 15 × 4096`. For Q5_K it is `63 × 31 × 1024`. Both fit in 23 bits. Subtracting the original power of two recovers the exact integer product. The remaining scale, bias, FP32 accumulation and reduction order stay the same.

The first version was slower. Changing the exponent also changed how the compiler generated the separate bias conversion. Swapping the two byte-permutation sources and rewriting the selector gave the same bytes with fewer moves. These static instruction counts come from `cuobjdump --dump-sass` on the SM86 builds. They count the whole compiled kernel, including alternative branches.

| Type | Variant | Shift instructions | Move instructions | All instructions |
|---|---|---:|---:|---:|
| Q4_K | Original | 281 | 107 | 3,960 |
| Q4_K | Shifted products | 140 | 282 | 4,040 |
| Q4_K | Shifted products and reversed byte selection | 137 | 103 | 3,840 |
| Q5_K | Original | 178 | 124 | 3,008 |
| Q5_K | Shifted products | 118 | 217 | 3,064 |
| Q5_K | Shifted products and reversed byte selection | 118 | 134 | 2,976 |

The Q5_K version still contains one local load and store pair. The Q4_K version has neither. Compilers and architectures can make different choices here.

## Two kernel screens

Each screen ran in two separate processes. At offsets 24 and 96 after the restored prefix we captured the real inputs, route slots and gate outputs for 24 Q4_K and 16 Q5_K layers at each of the three widths. Every variant had to match all 4,608 live gate outputs per position per layer bit for bit before timing. Each of eight passes timed three graph launches per variant with CUDA events. Passes reversed the order on alternate iterations.

| Kernel change | Q4_K time change | Q5_K time change |
|---|---:|---:|
| [First screen](../benchmarks/v39-gates.csv), arm 1, shifted product only | +4.08% | +4.25% |
| [Second screen](../benchmarks/v39-perm-gates.csv), arm 1, swapped byte sources only | +0.59% | +1.03% |
| Second screen, arm 2, both changes | **−3.66%** | **−2.17%** |

Each cell averages the four process and offset comparisons. Within each comparison, median microseconds per layer are weighted by 86 width-four, 79 width-six and 147 width-eight rounds recorded in v38. The combined change won against the control for every width, offset, process and weight type. It uses the original 128-thread block and loop unroll factors of four for Q4_K and two for Q5_K. The [other variants](../tests/gate_tiles.cu) vary grouping, byte selection, unrolling and the block count in the launch bounds.

The optional `--shift-gate` switch in `spec150` selects mode 17 only at widths four, six and eight and requires `--finish-gate`. Small batches, prefill, cache policy, verification width selection, sampling and the on-disk format stay unchanged. Omit the switch to restore the original gate.

## CPU prompt lookup

[llama.cpp's n-gram draft search](https://github.com/ggml-org/llama.cpp/blob/525dba5653262812d0a607e9ef1d81a9c74a2fee/common/ngram-map.cpp) suggested testing whether recent text could supply draft tokens while the GPU verifies them. [This independent Python replay](../tools/lookup39.py) maintains a fresh index per reply. It looks back at the 128 most recent matches of the last two tokens, chooses the longest matching suffix up to 32 tokens, and proposes only tokens already seen. Recorded outputs score those guesses offline. The control reproduces all 545 original rounds from the recorded confidence and match trace.

The [18 comparisons](../benchmarks/v39-lookup.txt) use the measured v38 average time per width. They optimistically credit 1.630 ms of draft work on every lookup and charge nothing for searching or preparing deferred features. A three-token match with width eight added an estimated 1,150 ms to six replies. The best setting, 12 matching tokens with width six, saved an estimated 17.25 ms out of 7,784.73 ms and applied only four times. That small estimate is sensitive to the specific replies. This remains an offline experiment. No answer history or lookup index enters the runtime.

## Reproduction

Run `python tools/check39.py` at the repository root with assertions enabled to verify the arithmetic and recalculate both screens from the 672 checked-in medians. This step uses only Python's standard library. The optional CUDA targets use the same local archives as the [v38 block replay](THREE_POSITIONS.md#reproducing-the-checks).

```powershell
cmake --build build --parallel 2 --target wide_gate perm_gate blockcost spec150
.\build\wide_gate.exe --group-three
.\build\perm_gate.exe --group-three
.\build\blockcost.exe --shift-gate-profile
.\build\blockcost.exe --shift-gate-rollback
```

The local profiling commands below require the archived v38 executable and saved prefix. Use separate output labels for subsequent captures. The Compute command profiles the first control gate on the captured width-eight inputs.

```powershell
.\tools\profile19.ps1 -WidthEight -Arm v38-three -Label v39-wide32
ncu.bat --profile-from-start off --kernel-name-base function --kernel-name tiledGate --launch-count 1 --section SpeedOfLight --section LaunchStats --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis --export profiles/v39-gates build/proof39/wide_gate.exe --group-three-profile
```

For a full unprofiled comparison follow the [fixed 150K instructions](../benchmarks/README.md#fixed-150k-experiment) with [v38 arguments](../benchmarks/v38-args.json), then append `--shift-gate` and use new labels. The agent launcher also accepts `-ShiftGate`. Its historical replay depends on the separate local input archives.
