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

## Two fresh starts at 150K

Each process evaluated the full 150,000-token coding fixture with 512 output positions reserved, used the 65,536-row proposal head, and verified against the full target. One fresh reply and five prefix hits gave 2,131 visible tokens and 545 verification rounds per start. The [stream records](../benchmarks/coding150k.csv) and [fingerprints](../benchmarks/recordings.json) match the original v4-slim answers. All six seeds reached EOS. The assertion failure for seed 17 and fractional probe failures for 17, 19 and 20 remain.

| Seed | v40 pooled tok/s | v41 start A | v41 start B | v41 pooled tok/s | ms per round | Budget at 300 tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 16, fresh | 254.55 | 256.12 | 256.32 | 256.22 | 14.645 | 12.508 |
| 17 | 264.88 | 266.30 | 264.95 | 265.62 | 13.055 | 11.559 |
| 18 | 289.03 | 291.74 | 290.30 | 291.02 | 14.407 | 13.976 |
| 19 | 282.75 | 282.71 | 280.38 | 281.54 | 13.403 | 12.578 |
| 20 | 272.34 | 273.09 | 271.94 | 272.51 | 14.060 | 12.772 |
| 21 | 337.28 | 339.35 | 331.19 | 335.22 | 15.432 | 17.244 |

The last two columns divide total visible streaming time and the time allowed for the same visible intervals by the observed number of rounds. Seed 16 needs 2.14 ms less per round to clear 300 tok/s at the same acceptance rate.

The processes reached 279.27 and 277.53 tok/s. Across the 4,250 intervals, **278.40 tok/s** represents 82.35% over v4-slim. The 0.53 tok/s gain over v40 is smaller than the 1.73 tok/s difference between v41 starts. The measured first replies both improved. Only seed 21 cleared 300 tok/s.

[Verification time](../benchmarks/v41-widths.csv) fell by 48.54 ms across the two starts. Width eight accounted for 38.67 ms of that change. Width six was 1.09 ms slower despite the faster isolated output projection. Total visible streaming time fell by 29.22 ms. [Round accounting](../benchmarks/v41-cost.txt) includes terminal EOS work. At the same acceptance rate the pooled goal needs 12.77 ms per round, compared with 14.01 ms measured.

### Hardware readings

[Fresh prefill](../benchmarks/v41-prefill.csv) averaged 157.57 seconds. The 0.05-second difference from v40 is small relative to the 2.66-second spread across starts. Each prefill still scheduled 52 uploads totaling 25.30 GB. Mean time to first token was 158.90 seconds excluding model load. Including that wait, the two fresh requests delivered 2.37 tok/s.

Each process requested 1.957 GB of expert fills and 0.773 GB of KV data during generation. [Hardware samples](../benchmarks/v41-host.txt) showed the active PCIe link at Gen3 ×8. Median device receive rates during generation were 354 and 402 MiB/s. GPU utilization medians were 100% in prefill and 98% in generation. CUDA reported 748 MiB free at each response boundary. Sampled WDDM usage peaked at 22.32 GiB dedicated and 23.07 GiB shared per process. Shared memory includes mapped host backing, and samples cannot exclude transient paging.

## Could different expert capacities save PCIe traffic?

The [offline replay](../tools/capacity41.py) varied how the existing memory budget was divided among 40 layers. It retained 96 protected experts per layer and the existing heat and eviction rules. A layer received at least 192 slots for the fixed workload or 160 for the longer investigation. Every expert selected for a block stayed resident until that block finished.

Within a layer, raise each prior probability to a power and renormalize. Divide those values by the expert's byte size raised to the price exponent. This orders additional slots across layers. The control uses 1 for both exponents. Smaller powers make the distribution flatter. A price exponent of zero gives no weight to expert size.

The fixed replay used v38 route records and the agent replay used a v34 route capture. The archived outputs and width counts matched v40. Using the v40 capacities and default replacement policy reproduced all six per-reply fill counts and byte totals and all four per-turn counts and totals. The measurements below are simulated requests in decimal GB. The agent total includes known tool inputs as well as generation. No recorded routes or answers entered the live verifier.

| Power | Price exponent | Fixed first reply | Fixed total | Agent generation | Agent total |
|---:|---:|---:|---:|---:|---:|
| 1, control | 1 | 0.909 | 1.957 | 13.119 | 24.676 |
| 1 | 0 | 0.922 | 1.961 | 13.128 | 24.610 |
| 3 | 1 | 0.896 | 1.909 | 13.619 | 25.382 |
| 0.5 | 1 | 0.929 | 2.066 | 12.544 | 24.202 |
| 0.25 | 0 | 0.951 | 2.076 | 12.578 | 24.022 |

Across the [21 settings](../benchmarks/v41-capacity.csv), no alternative reduced verification traffic on both workloads. The best fixed policy saved 2.42% of the requested bytes but raised agent generation traffic. The best agent generation policy saved 4.38% there but raised fixed traffic. The live cache policy stays unchanged. This study does not establish a latency improvement.

## Four-turn coding investigation

The v41 process read a 192,574-token opening history from 74 files, then handled tool feedback and follow-up questions about CUDA expert eviction. The session finished at 199,194 occupied tokens. The [four replies](../benchmarks/sessions.csv) matched v40 on all 4,515 generated IDs, rendered output, stops and turn checks. The first reply still reached its 1,536-token cap and contained a calculation error.

| Measurement | v40 | v41 |
|---|---:|---:|
| Fresh prefill | 212.09 s | 211.93 s |
| Median follow-up first token | 1.98 s | 1.97 s |
| Four-turn visible generation | 170.82 tok/s | 171.36 tok/s |
| Follow-ups including first-token waits | 131.21 tok/s | 131.77 tok/s |
| Target verification | 22.028 s | 21.973 s |
| Streaming time over 4,511 intervals | 26.408 s | 26.324 s |

Streaming took 84 ms less. One process per build leaves uncertainty around a 0.32% gain. The full v41 process took 257.24 seconds or 17.55 tok/s when including startup, prompt processing and response waits. The minimum reported free VRAM at turn boundaries was 860 MiB.

The [per-width data](../benchmarks/v41-session-widths.csv) shows why the longer session benefits from narrow kernels. Of 2,497 rounds, 1,159 used width one and 727 used width two. Verification at width two took 33.33 ms less across the session. Width eight appeared in only 39 rounds. Both builds accepted 2,017 of 2,697 proposals, recorded 11,816 expert misses and requested 24.68 GB of expert weights and 3.40 GB of KV data.

The agent launcher accepts `-Case cache -Tag out -RowQ8 -Candidate build/live41/spec150.exe`. An exact comparison depends on the frozen local history. Choose a fresh tag when repeating the run.

## Reproduction

Run `python tools/check41.py` at the repository root with assertions enabled to check the published timing tables and reproduce the estimated savings. The default command needs only the Python standard library. For the integrated comparison, run `python tools/check41.py timing`. Regenerating the capacity table with `python tools/capacity41.py` requires the original route archives and NumPy. For a new screen with [local weights](../benchmarks/README.md#model-files), use a configured CUDA build directory and run one process at a time.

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
