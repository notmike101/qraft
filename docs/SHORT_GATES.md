# Expert gates for short verification batches

At 150,000 occupied tokens the [v52 schedule](../benchmarks/v52-fixed-widths.csv) uses one to three positions on 219 of 518 rounds. The slowest reply uses them on 65 of 133 rounds. The [longer coding investigation](../benchmarks/v52-session-widths.csv) spends most rounds at one or two positions. This experiment extends the [shifted scale conversion](SHIFT_GATE.md) to those batches and tests whether the shared expert can reuse its weights across all positions.

## One to three positions

The [engine](../src/engine.cuh) dispatches the new kernels only with `--short-gate` and the existing grouped and shifted gate switches. The [grouped routing study](THREE_POSITIONS.md) describes the underlying scheduling idea and the related llama.cpp implementation. Each position can select a given expert at most once. A pair can therefore use only the singleton and pair branches of [tiledGate](../src/dual.cuh). The three-position path keeps a distinct three-way branch. All routes still execute. The order of the FP32 dot products, shared contribution, sampling and rollback stays fixed.

The single-position kernels use two different byte permutation patterns for Q4_K and Q5_K. At widths two and three the Q4_K grid places the shared expert first and handles every position together. Q5_K uses eight-way loop unrolling over the 2,048 input columns and keeps one shared group per position. Wider batches retain v52 dispatch.

### Replaying real inputs

The [gate replay](../tests/gate_tiles.cu) restores a 150K prefix at each width and offset, advances by 24 or 96 positions and freezes the inputs from all 40 layers. It uses the expert panel configuration so every weight is available at replay time. Each variant must reproduce the 4,608 active FP32 outputs per position and layer bit for bit after the output buffer is poisoned. This includes both routed and shared experts.

For each weight format the two processes each timed 14 variants over eight alternating forward and reverse passes. A CUDA event sample covers three graph launches. Each entry below averages the two offset medians in microseconds per layer. The [full table](../benchmarks/v53-short.csv) includes all 2,688 samples. The selected variants won at both offsets in both processes. Selection and measurement used the same inputs, so these timings are exploratory.

| Weights | Positions | Arm | A control → selected | B control → selected | Reduction A / B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 1 | 11 | 20.04 → 19.29 | 20.15 → 19.39 | 3.73% / 3.78% |
| Q4_K | 2 | 7 | 33.24 → 31.54 | 33.13 → 31.78 | 5.12% / 4.07% |
| Q4_K | 3 | 8 | 45.03 → 42.80 | 45.06 → 42.86 | 4.96% / 4.89% |
| Q5_K | 1 | 10 | 20.63 → 20.04 | 20.71 → 20.13 | 2.85% / 2.84% |
| Q5_K | 2 | 4 | 35.40 → 32.11 | 35.59 → 32.35 | 9.29% / 9.10% |
| Q5_K | 3 | 4 | 46.38 → 44.47 | 46.38 → 44.49 | 4.12% / 4.08% |

## Why the first wide-batch experiment lost

The [wide gate replay](../benchmarks/v53-input.csv) groups four input values for each lane into a contiguous 16-byte load. Arms 1–6 use already packed inputs. Arms 7–12 repeat each matching kernel with the cost of packing inside the timed graph. Arm 13 also skips an extra multiply chain when the last two route entries are identical.

Even with packing excluded, the fastest tested variant was 7.11% and 7.30% slower on Q4_K and 6.47% and 5.67% slower on Q5_K. These percentages weight the width-four, six and eight medians by 61, 80 and 158 calls respectively. No packed variant won any comparison by width, offset, process and weight format.

[Nsight Systems](../benchmarks/v53-nodes.csv) measured 3.515 ms across the two format-specific graph spans for 40 width-eight layers in the control, versus 3.778 ms for arm 7 including packing. The [reader](../tools/trace53.py) matches the first graph launch after each profiler start and excludes a second correctness replay of Q5_K. Tiny overlaps in reported kernel timestamps are retained in the table. Graph spans use the first start and last end.

[Nsight Compute](../benchmarks/v53-counters.csv) isolated the second matching Q4_K kernel at width eight. The control and arm 1 had identical launch geometry, 64 registers per thread, zero local load sectors and approximately 61% occupancy.

| Counter | Control | Packed arm 1 |
| --- | ---: | ---: |
| Instructions | 34,873,856 | 34,520,064 |
| Global load sectors | 12,657,996 | 38,989,971 |
| DRAM read | 52.70 MB | 52.71 MB |
| L1/TEX hit rate | 87.14% | 95.87% |
| L1/TEX throughput | 63.67% | 89.23% |
| Global memory instruction throttle, cycles per issue | 0.26 | 1.26 |
| Profiled duration | 89.50 µs | 96.64 µs |

The higher hit rate accompanied roughly three times the number of requested sectors. Disassembly of the packed Q4_K specialization still contained 266 scalar global load instructions. Reading a single field from a packed record can leave adjacent lanes 16 bytes apart. The next replay requests explicit four-value loads in PTX to test that explanation.

## Forcing vector loads on the wide path

The [second wide replay](../benchmarks/v53-vector.csv) keeps the lane-major packing and requests an explicit `ld.global.v4.f32` for each four-element record. Each lane consumes all four components in the original FP32 order before loading another record. In the matching arm 1 specialization the compiled scalar global load count fell from 266 to 42, while the 128-bit load count increased from 56 to 112. These are static instruction counts for that Q4_K kernel. The executed counts below are profiler measurements.

With the dot loop fully unrolled, arm 6 won all 24 comparisons across formats, widths, offsets and processes. Arm 12 launches exactly that kernel and includes one pack per layer. It also won all 24 comparisons.

| Weights | Run | Control, µs | Vector kernel, µs | Pack and kernel, µs | Saving including pack |
| --- | --- | ---: | ---: | ---: | ---: |
| Q4_K | A | 83.30 | 77.59 | 78.36 | 5.92% |
| Q4_K | B | 83.25 | 77.65 | 78.61 | 5.58% |
| Q5_K | A | 86.49 | 80.18 | 81.63 | 5.62% |
| Q5_K | B | 86.61 | 80.00 | 81.64 | 5.74% |

Nsight Compute measured 12,644,850 global load sectors, 32,444,928 executed instructions, 52.76 MB read from DRAM, 43.87% L1/TEX throughput and 83.68 µs for the same width-eight Q4_K launch in arm 6. Registers remained at 64 per thread and local load sectors remained zero. The profile includes the effect of full unrolling. Compare arm 1 with arm 1 in the two separate replays to isolate the load change at the original unroll depth. Compare within each executable because the runs used different clocks.

The optional `--vector-gate` dispatch chooses arm 12 at widths four, six and eight. On the main CUDA stream it reuses verification scratch for at most 8 × 2,048 FP32 values, or 64 KiB. The original input remains available for any concurrent expert fill on the side stream. Both streams write to distinct route slots and join before the down projection. Neither the expert weight layout nor the number of resident experts changes.

## Initial integration

With only short gates enabled, a restored diagnostic checked 58,016 draft scores and 4,725,840 target candidates. The queued rollback test compared all 248,320 logits after divergent continuations in each of 58 cases, including both starting state buffers. It also verified 179,796 weight planes over 59,932 forced expert loads.

The [short-gate comparison](../benchmarks/v53-saved.csv) used the same executable in both orders. The two controls delivered 313.00 and 315.32 tok/s, with the candidate at 315.43 and 315.48 tok/s. This is a 0.41% pooled improvement on the restored prefix. The two orders differ substantially in effect size. This comparison provides no evidence about fresh prefill.

## Check the kernels locally

Follow the [build and model instructions](../benchmarks/README.md) from the repository root. The CUDA replays require the local 150K prefix fixture, a free GPU and the model weights. The Python reports work from the published tables.

```powershell
cmake -S . -B build/packs53 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/packs53 --parallel 2 --target spec150 blockcost verify selector_test host_workers
ctest --test-dir build/packs53 -R '^(verify|selector_test|host_workers)$' --output-on-failure
cmake -S . -B build/gates53 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/gates53 --parallel 2 --target input_gate short_gate vector_gate
.\build\gates53\input_gate.exe --expert-panels
.\build\gates53\short_gate.exe --expert-panels
.\build\gates53\vector_gate.exe --expert-panels
.\build\packs53\blockcost.exe --short-gate-rollback
.\build\packs53\blockcost.exe --vector-gate-rollback
python tools/gate53.py
python tools/trace53.py
```

The vector rollback command exercises both changes. For the actual speculative executable the two switches are independent. Remove both to restore the v52 dispatch. The original [v4-slim arguments](../benchmarks/v4-args.json) remain available.

### Nsight commands

The [trace reader](../tools/trace53.py) checks executable identity, arm selection, grid sizes and graph launch correlation IDs. The first recordings predate the addition of defaulted specialization flags to the template. New builds include the extra template parameters. Use new output labels if preserving previous recordings.

```powershell
$ns = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe'
$metrics = 'dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed.sum,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,smsp__inst_executed_pipe_xu.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum'
$oldArm = $env:Q4_PROFILE_ARM
try {
    foreach ($arm in 0,7) {
        $env:Q4_PROFILE_ARM = "$arm"
        $base = "profiles/v53-graph$arm"
        Get-FileHash build/gates53/input_gate.exe | ConvertTo-Json > "$base.hash"
        & $ns profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o $base build/gates53/input_gate.exe --expert-panels-profile
        & $ns export --type sqlite -o "$base.sqlite" "$base.nsys-rep"
    }
    foreach ($arm in 0,1,6) {
        $env:Q4_PROFILE_ARM = "$arm"
        $kind = if ($arm -eq 6) { 'vector' } else { 'input' }
        $base = "profiles/v53-$kind$arm"
        ncu.bat --profile-from-start off --kernel-name-base function --kernel-name tiledGate --launch-skip 1 --launch-count 1 --metrics $metrics --section SpeedOfLight --section LaunchStats --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis --export $base "build/gates53/${kind}_gate.exe" --expert-panels-profile
        ncu.bat --import "$base.ncu-rep" --page raw --csv --print-units base > "$base-raw.csv"
    }
} finally {
    $env:Q4_PROFILE_ARM = $oldArm
}
python tools/trace53.py --export
```
