# Q8 projections for small verification batches

[Performance history](PERFORMANCE.md) · [CUDA code](../src/split_output.cuh) · [Projection measurements](../benchmarks/v41-matrices.csv) · [Recalculate the results](../tools/check41.py)

## Where the time goes

In a [four-round Nsight Systems capture](../benchmarks/v41-scalar.txt), the v40 verifier spent 7.633 ms on matrix products out of 32.916 ms of summed kernel time. The largest individual projections were the DeltaNet input (3.916 ms over 120 calls), output (2.126 ms over 160 calls) and attention input (1.181 ms over 40 calls). The diagnostic forced a single position, used 32,768 draft rows to leave room for tracing, and kept all 248,320 target rows. It recorded 3,724 kernels. Kernel durations can overlap.

The same 4,096-input, 2,048-output Q8 projection runs in all 40 layers. At one position the packed dot product is already efficient. At two positions the control uses a general kernel. At width eight each warp computes two rows across all eight positions and finishes each sum separately. The [v40 head experiment](TILED_HEAD.md) suggested testing the value of sharing activation loads and reducing multiple outputs together on these smaller matrices.

## What changed

The new kernel loads a vector for each position, then reuses the vectors while it walks the selected rows. The loop keeps a separate accumulator for each row and position. Each lane still multiplies the FP32 input by the block scale before multiplying by the signed code. The [distributed warp reduction](../src/warp_finish.cuh) preserves the original XOR addition order. Padded lanes at width six do not store results.

The output test also splits positions among neighboring warps, so different warps read the same weights and fewer activations. Another variant turns a signed byte into an unsigned one by flipping the high bit, puts it in the low byte of the FP32 representation of 2²³, and subtracts 2²³ + 128. Neither approach earned a place in the live dispatch. All selected variants compute the entire batch in one warp per row group and use the existing signed bytes.

### Two isolated screens

The [output benchmark](../tests/split_output.cu) tests 18 variants and the control at all six widths. The [joint input benchmark](../tests/joint_panel.cu) tests ten variants and the control at five batched widths. Each uses real Q8 weights and deterministic synthetic FP32 inputs. Each variant must match the original projection bit for bit. Timings include activation packing for the kernels that require it.

Output timings cover 64 launches through CUDA graphs per pass, alternating order over ten passes. Joint input timings cover 32 launches per pass, alternating order over eight passes. Four weight buffers keep the working set larger than L2. The table shows the mean of the two pass medians per configuration in microseconds, plus the percentage saved in each screen. The [complete table](../benchmarks/v41-matrices.csv) includes all 676 medians, including slower variants.

| Projection | Width | Arm | v40 µs | New µs | Saved A | Saved B |
|---|---:|---:|---:|---:|---:|---:|
| DeltaNet input | 8 | 2 | 55.85 | 53.45 | 4.20% | 4.43% |
| Attention input | 4 | 7 | 32.22 | 30.86 | 4.29% | 4.17% |
| Attention input | 8 | 8 | 44.84 | 43.33 | 3.70% | 3.05% |
| DeltaNet output | 2 | 1 | 17.17 | 14.42 | 16.02% | 16.01% |
| Attention output | 2 | 1 | 17.24 | 14.53 | 15.87% | 15.57% |
| DeltaNet output | 6 | 6 | 20.87 | 19.85 | 4.88% | 4.85% |
| Attention output | 6 | 6 | 20.93 | 19.88 | 5.21% | 4.81% |
| DeltaNet output | 8 | 7 | 26.90 | 22.98 | 14.61% | 14.53% |
| Attention output | 8 | 7 | 27.06 | 23.08 | 14.72% | 14.71% |

Only launch shapes that saved more than 3% in both screens use the new path. The single-position control won for both output matrices. The width-three improvements were below 2%. The change needs no persistent device allocation and does not change expert selection, KV storage or prompt processing.

### Hardware counters

[Nsight Compute](../benchmarks/v41-counters.txt) replayed one width-eight DeltaNet output projection for each kernel in the initial screen. The control used 128 threads per block, two rows per warp and an unroll factor of two. The candidate used 64 threads, two rows and an unroll factor of four. Register usage fell from 79 to 72 per thread. Warp cycles per issued instruction fell from 9.38 to 6.36 and SM throughput rose from 30.96% to 42.33%. Achieved occupancy was about 25.5% for both, with zero recorded local or shared spilling requests.

Those individual launches took 34.05 and 23.81 µs under profiling. The timing table above comes from separate runs without a profiler. Multiplying the timing differences by the [observed v40 width counts](../benchmarks/v40-session-widths.csv) and the 30 DeltaNet and ten attention layers gives an estimated 88 µs per round saved on the fixed fixture and 39 µs on the agent workload. These are estimates of work in the projections alone.

## Integrated checks

The integrated path passed the six-width checkpoint comparison with 5,959,680 logits per width. The 29 rejection cases matched 66,181,120 bytes of state and 7,201,280 divergent logits. The eviction test checked 89,898 weight planes across 29,966 forced expert loads.

Four [saved-prefix processes](../benchmarks/v41-saved.txt) ran the same executable in control, candidate, candidate, control order. Each produced 2,131 visible tokens and six EOS stops. Generation reached 281.31, 284.72, 284.96 and 283.97 tok/s respectively. Pooling by visible streaming time gives 282.63 for the control and 284.84 for the candidate. Both orders favored the change, but the difference between controls was larger than the pooled improvement. Proposal schedules, stops, rollbacks, expert and KV fills, generated IDs and rendered bytes matched.

## Reproduction

Run `python tools/check41.py` at the repository root with assertions enabled to check the published timing tables and reproduce the estimated savings. This needs only the Python standard library. For a new screen with [local weights](../benchmarks/README.md#model-files), use a configured CUDA build directory and run one process at a time.

```powershell
cmake --build build --parallel 2 --target split_output row_panel blockcost spec150
.\build\split_output.exe
.\build\row_panel.exe
.\build\blockcost.exe --row-q8-profile
.\build\blockcost.exe --row-q8-rollback
```

The two block tests and the Systems trace require the local prefix archives. The output screen uses the following CSV columns in order — tensor name, width, arm, pass, output count and microseconds per projection. The joint input test labels each field. The export script expects two sets of logs called `results/v41-full-{a,b}.csv` and `results/v41-joint-{a,b}.csv`. Run `python tools/check41.py export` to turn the raw sample logs into medians. Keep newly measured files separate from published records.

The diagnostic commands below use the original label for each capture. Choose unused names when repeating them. Nsight Compute profiles arm seven after skipping the first six candidate kernels in the profiler range.

```powershell
.\tools\profile19.ps1 -Arm v40-tile -Label v41-scalar32 -Scalar
$sections = '--section','SpeedOfLight','--section','LaunchStats','--section','Occupancy','--section','WarpStateStats','--section','MemoryWorkloadAnalysis'
ncu.bat --profile-from-start off --kernel-name-base function --kernel-name panelQ8 --launch-count 1 @sections --export profiles/v41-out-base build/split_output.exe --profile
ncu.bat --profile-from-start off --kernel-name-base function --kernel-name splitOutput --launch-skip 6 --launch-count 1 @sections --export profiles/v41-out-rows build/split_output.exe --profile
```

For the [fixed 150K protocol](../benchmarks/README.md#fixed-150k-experiment), add `--row-q8` to the [v40 arguments](../benchmarks/v40-args.json). The control uses the same executable with that switch removed. The ordinary CLI and v4-slim fallback are unchanged.
