# CUDA expert gates for one to eight verification positions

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

## Combining both changes

The [restored prefix comparison](../benchmarks/v53-combined.csv) uses one binary in both orders. Control selects the v52 paths. The candidate enables `--short-gate --vector-gate`. Each process emitted the same 2,131 visible tokens and six EOS stops over 518 verification rounds, accepting 1,613 of 1,918 proposals. Each recorded 855 expert misses and 95,864 KV misses.

| Order | Control, tok/s | Both changes, tok/s | Difference |
| --- | ---: | ---: | ---: |
| Control first | 313.35 | 318.16 | +1.54% |
| Candidate first | 315.16 | 317.82 | +0.84% |
| Pooled | 314.25 | 317.99 | +1.19% |

The slowest reply rose from 295.10 to 298.03 tok/s. Verification fell from 11.513 to 11.370 ms per round. The [breakdown by width](../benchmarks/v53-restored-widths.csv) shows a mean saving per process of 12.04 ms on 219 short rounds and 62.36 ms on 299 wide rounds. The two wide comparisons saved 79.98 and 44.75 ms respectively. Mean sampled GPU clocks were higher on the candidate at 1,691 versus 1,673 MHz. Even the earlier short-only change saved 23.53 ms on average on the unchanged wide path. The difference between builds includes that run-to-run variation.

In the combined build, the selector and candidate list checks matched 58,016 scores and 4,725,840 candidates. The vector rollback test repeated all 58 divergent continuations and 179,796 plane comparisons with both changes enabled. The Q5_K wide specialization in the standalone executable contains 192 static 128-bit loads, two local loads and one local store. The zero local load sector count in the Q4_K replay cannot be extended to Q5_K without a separate measurement.

## Two empty-cache starts

Each unprofiled process used the [same 150,000 input tokens and 512 output reserve](../benchmarks/v53-args.json), including the original seed and sampling schedule. The first answer follows full prefill. Five follow-ups reuse the prefix within that process. Only the two gate flags differ from v52. The two starts delivered 312.70 and 312.48 tok/s. Combined, the 4,250 visible intervals took 13.596 s at **312.59 tok/s**. This is 1.01% above v52 and 104.74% above v4-slim. The pooled target is 305.351 tok/s and every stream must also reach 300 tok/s.

| Seed | Visible tokens | Start A, tok/s | Start B, tok/s | Time to save A / B, ms |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 380 | 299.67 | 299.53 | 1.38 / 1.98 |
| 17 | 483 | 293.13 | 292.50 | 37.67 / 41.19 |
| 18 | 349 | 325.24 | 322.36 | 0 / 0 |
| 19 | 284 | 317.77 | 316.58 | 0 / 0 |
| 20 | 365 | 298.35 | 302.87 | 6.70 / 0 |
| 21 | 270 | 380.97 | 377.80 | 0 / 0 |

The [remaining deficit](../benchmarks/v53-seed-widths.csv) across the five misses fell from 153.87 ms on v52 to 88.92 ms. Seed 17 accounts for 78.86 ms. Its 482 intervals require 133 verification rounds. The two starts averaged 12.38 ms per round, against a 12.08 ms budget. On all twelve replies [target verification](../benchmarks/v53-cost.txt) took 11.576 ms of the observed 13.124 ms per round. Phase counters include EOS work beyond the last visible token.

The [fresh prefill measurements](../benchmarks/v53-prefill.csv) were 153.79 and 156.93 s, followed by another 1.32 s before the first token. Model loading took 9.10 and 8.73 s separately. Both starts made the same 36 sweep copies totaling 17,515,413,504 bytes as v52. The gates change generation only. The mean prefill difference of 1.03 s from v52 is smaller than the spread between starts. Median warm time to first token was 0.33 ms.

[Host and GPU samples](../benchmarks/v53-host.txt) showed PCIe 3.0 ×8 under load. Median GPU receive rates during generation were 440 and 389 MiB/s in 16 samples per process. Application counters estimated 2.51 MB per fresh visible interval and 0.895 MB per reused interval. These counters describe requested payload, and device samples include other activity. Each process had 819 expert misses and 95,864 KV misses, matching v52 with the same [verification schedule](../benchmarks/v53-fixed-widths.csv). The different starting cache in the restored trial changes expert misses.

Free device memory was 692 MiB at the ends of replies. Peak sampled WDDM allocations per process were 22.37 GiB dedicated and 23.03 GiB shared. The peak working set was 45.90 GiB with at least 69.84 GiB of system RAM available in the samples. End-of-stream readings cannot rule out a smaller transient margin.

All 4,262 visible IDs, rendered bytes and twelve EOS stops matched v52 and the frozen baseline. The [quality tests](../tests/quality.py) reproduced the existing failures. Seed 17 fails an assertion in its own answer. With the self-tests removed for that answer, each implementation passed 100 integer cases. Seeds 17, 19 and 20 still failed the fractional probe. The gate switches remain optional.

## Where warm replies saved time

The [timing analysis](../tools/warm52.py) pairs each visible burst with the corresponding verification round in v52. It uses the [same routing checks](GRAPH_SETUP.md#warm-replies-in-the-two-fresh-starts) on both builds before assigning expert requests from the earlier routing record. A gap includes draft, verification, prior replay and CPU scheduling. Faster gaps can have multiple causes. Each start contributes 424 warm rounds.

| Batch | Expert misses | Rounds per start | Total saved A / B, ms | Median saved per gap A / B, µs |
| --- | --- | ---: | ---: | ---: |
| 1–3 positions | None | 133 | 3.88 / 5.36 | 18.9 / 43.3 |
| 1–3 positions | At least one | 45 | 5.75 / 1.13 | 102.4 / 8.4 |
| 4–8 positions | None | 87 | 19.44 / 15.94 | 202.1 / 159.4 |
| 4–8 positions | At least one | 159 | 41.60 / 25.87 | 289.9 / 132.6 |

For seed 17, 49 of the 54 wide rounds with misses ran faster in each start. Their total savings differed considerably at 27.17 and 9.74 ms. This comparison covers the same 369.12 MB of requested expert data in each reply. It supplies no evidence of reduced PCIe traffic.

The warm timing model estimates 135.42 and 139.34 µs per decimal MB after controlling for seed and width, prior replay length and distinct expert count. On seed 17, [restoring experts evicted before their first use](PAGE_BUDGET.md#expert-cache-misses) accounted for an estimated 21.38 and 22.00 ms. Even eliminating that entire modeled cost falls short of the measured deficits of 37.67 and 41.19 ms. The other 211.25 MB consists of first requests for experts missing at startup. A different starting placement could change those loads. Any cache policy has to include the cost of bringing weights in and displacing other experts.

Holding every other cost fixed, the [width analysis](../tools/width48.py) puts the largest remaining deficit at 2.84% of verification time if every width improves equally, or 4.33% if only widths four and above improve. These are required reductions in total verification time, including work outside the gate. The next test should measure the down projection and attention separately from expert transfers.

## Four-turn agent session

The [74-file cache review](../benchmarks/sessions.csv) started with 192,574 occupied tokens and finished at 199,194. Prefill took 209.52 s. Median follow-up time to first token was 1.80 s. The whole process took 252.71 s, including model load, prompt work and 24.33 s of visible streaming. That gives 17.87 output tokens per second of process time and 185.38 tok/s during visible generation.

| Reply | Visible tokens | v52 tok/s | v53 tok/s | Stop |
| --- | ---: | ---: | ---: | --- |
| 1 | 1,536 | 175.93 | 176.74 | Limit |
| 2 | 612 | 185.60 | 186.87 | EOS |
| 3 | 1,185 | 195.29 | 197.01 | EOS |
| 4 | 1,182 | 185.62 | 185.43 | EOS |

The single session saved 109 ms of streaming over v52, a 0.45% increase in pooled rate. It matched all 4,515 output IDs and bytes, four recorded task checks and all stop conditions. The first answer still contains the earlier arithmetic error and ends at its output limit.

Of 2,420 verification rounds, 1,694 used only one or two positions. The [width comparison](../benchmarks/v53-session-widths.csv) puts batches of at least four positions at 24.80% of verification time in this session and 71.07% in the fixed study. The draft accepted 2,094 of 3,042 proposals. The active link was PCIe 3.0 ×8. The engine requested 22.33 GB of expert data and 3.45 GB of KV data, unchanged from v52. Each turn ended with at least 812 MiB of device memory free.

[Within-reply pacing](../benchmarks/v53-pacing.csv) also varies. The slowest 64-interval window on the fixed prompt moved from 221.20 to 221.14 tok/s. Gaps longer than 20 ms fell from 16 to 10. For the agent investigation the slowest window moved from 115.67 to 116.18 tok/s and the long gap count fell from 35 to 31. The windows overlap and their counts do not represent independent trials.

## Integrated CUDA graphs

Four [Nsight Systems recordings](../benchmarks/v53-critical.csv) use the same executable as the combined test. The [reader](../tools/critical53.py) verifies the saved arguments and binary hash, then checks the launch shapes and gate template arguments across 40 layers in each of four verification graphs. The recorded widths in order were three, eight, four and one. Each graph had 24 Q4_K layers and 16 Q5_K layers. These are short profiled samples from a restored prefix.

| Capture order | Gate plus packing, ms | Lookup to down projection, ms | Copy and cold gate active, ms | Overlap with resident gate, ms |
| --- | ---: | ---: | ---: | ---: |
| Control | 7.665 | 10.262 | 2.940 | 1.050 |
| Both changes | 7.524 | 10.458 | 3.163 | 0.851 |
| Both changes | 7.473 | 10.191 | 2.947 | 0.841 |
| Control | 7.693 | 10.292 | 2.938 | 1.049 |

The second column sums resident gate and input packing durations. The next column measures the elapsed GPU time from lookup start until the down projection begins, including waits for the side stream. The last two columns use only the intervals of the copy and cold gate kernels, excluding idle time between them. Adding overlapping columns would count some work twice.

At width eight, packing plus the gate took 3.296 and 3.298 ms, down from 3.478 and 3.484 ms. At width four, the first candidate recording had a 281.95 µs gap between the end of packing and the start of the gate on layer 5, counting from zero. The cold gate spanned this interval. In the repeat the maximum gap at that width was 0.16 µs. The traces cannot establish why the delay occurred. The full lookup interval regressed in the first pair and improved in the second. Both results remain in the table.

For scale, the candidate runs spent 4.742 and 4.727 ms on expert down projections, 4.430 and 4.404 ms in `jointPanel` and 1.016 and 1.006 ms in `attendTile`. These last two figures measure specific kernels. They exclude the rest of each projection or attention block.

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
python tools/check53.py
```

The vector rollback command exercises both changes. For the actual speculative executable the two switches are independent. Remove both to restore the v52 dispatch. The original [v4-slim arguments](../benchmarks/v4-args.json) remain available.

### Reproduce the fixed comparison

Run the following from the repository root after building the targets above. The first two reports read the published tables. The final command runs both fresh processes and returns an unsuccessful qualification status if any reply misses its floor. Use a new label to preserve a previous local recording.

```powershell
python tools/check53.py
python tools/width48.py --v53
.\tools\qualify-spec150.ps1 -Label v53-live-both -Exe build/packs53/spec150.exe -GroupDraft -HostSix -SplitFill -DraftWorkspace -ByteGate -JointPanels -StaticQ8 -SingleGate -PageFilter -InterleaveGate -MultiRow -LaneMixer -BiasGate -DraftTiles -SignedDown -SignedHead -FinishDown -TensorWindow -FinishGate -FinishPanel -TileNorm -GroupThree -ShiftGate -TileHead -RowQ8 -ScorePanel -RoutePanel -PanelDown -ColdSeparate -PromptExperts -WidthMs '8,9.5,11,12.5,15.5,18.5' -MarginalRate 250 -DualGate -BatchQ8 -GraphList -QueueCommit -MaskRoutes -HotExperts -FloatMatrices -HcVec -HostPack -Loan -FastAttention -Panels -ScalarFast -RouteCodes -BatchedRouter -HostWorkers 8 -HostLoad -WideSweep -Quad -Calibrated -PromptVocab -SourceRanks benchmarks/python314.ids -Vocab 24576 -RotateState -FutureKV -PleRows -MixRows -QueueReplay -LaneSelector -DirectJournal -PrimeGraphs -ShortGate -VectorGate -FusedVerification
```

### Reproduce the agent and trace reports

The published data support all four Python commands below. The agent launcher also needs the frozen 74-file history and local reference runs. The [benchmark guide](../benchmarks/README.md) describes which fixtures stay on the test machine.

```powershell
python tools/pace_report.py --v53
python tools/warm52.py --v53
python tools/critical53.py
python tools/check53.py
.\tools\bench-agent.ps1 -Case cache -Tag both -Candidate build/packs53/spec150.exe -SourceRanks benchmarks/python314.ids -DraftRows 24576 -WidthMs '8,9.5,11,12.5,15.5,18.5' -MarginalRate 250 -RotateState -FutureKV -PleRows -MixRows -QueueReplay -LaneSelector -DirectJournal -PrimeGraphs -ShortGate -VectorGate -Frozen
```

To record the integrated graphs again on a machine with the original `results/v53-plain` and `results/v53-both` process archives, run the following in a fresh output directory layout. The profiler script preserves existing captures and fails if a label exists.

```powershell
foreach ($label in 'v53-plain','v53-both','v53-both-repeat','v53-plain-repeat') {
    $arm = $label -replace '-repeat$',''
    .\tools\profile19.ps1 -Arm $arm -Label "$label-nsys" -DraftRows 24576
    if ($LASTEXITCODE) { throw "Trace failed for $label" }
}
python tools/critical53.py export
```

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
