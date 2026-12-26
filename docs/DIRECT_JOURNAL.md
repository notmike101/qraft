# Direct DeltaNet journal writes

A speculative block needs the raw input projections again whenever the target keeps only part of the block. In v50 each of the 30 DeltaNet layers wrote its projections to scratch, copied them into the journal, updated a causal convolution in place and then normalized the result. The v51 experiment writes the projection result into the existing journal. A single kernel prepares the inputs for the recurrence in scratch. The raw gate values stay in the journal for the output gate.

The switch is `--direct-journal` in `spec150`. Omit it for the previous path. The change applies to journaled verification at widths 2, 3, 4, 6 and 8 and to partial replay. Single-token generation and prompt ingestion keep their existing kernels. All experts and all 248,320 target logits remain available. The DFlash2 proposal table has 24,576 rows.

## How parallel preparation preserves the prefix

Each verification block starts with a snapshot of the last three input rows. The [preparation kernel](../src/linear.cuh) runs a block of 128 threads for each position and head. When a convolution tap falls before position zero, the kernel reads it from that snapshot. Otherwise the tap comes from the projection journal. Both inputs remain unchanged throughout verification and replay.

For example, after verifying eight positions and keeping only the first, replay reads the three snapshot rows and the first new row. The new history contains the two most recent snapshot rows and that one new row. A rejected position never supplies a tap. Only the block for the final position writes history for its head. A zero-length commit restores the snapshot directly.

The convolution expression, per-head FP32 reduction order, beta and decay expressions are unchanged. The [engine](../src/engine.cuh) still runs the recurrence in token order and uses the same two state banks. The target stream owns the scratch arrays during replay. The draft stream has its own scratch. Separate graph keys distinguish each path in both verification and replay.

Each multi-position round avoids 60 device-to-device copies and 30 preparation launches. For width 8, that is 30 × 8 × (12,288 + 64) × 4 = 11,857,920 bytes of copy payload. The projection still writes those values once and the new kernel reads the required taps. This change does not reduce expert or KV transfers over PCIe.

## Reproducing the checks

Use the [build setup](../README.md) and a local 150K fixture. Run the CPU tests and the two rollback tests before timing.

```powershell
cmake -S . -B build/live51 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/live51 --parallel 2 --target spec150 blockcost verify selector_test host_workers
ctest --test-dir build/live51 -R '^(verify|selector_test|host_workers)$' --output-on-failure
build/live51/blockcost.exe --direct-journal-rollback
build/live51/blockcost.exe --queued-journal-rollback
```

The first test compares the complete recurrent state immediately after rollback, then compares the logits for a divergent token. The second submits that token without a host wait and compares both state and logits after it. Each test includes both state banks and all prefix lengths, with empty expert directories before verification. The reference evaluates the committed tokens one at a time.

[Both rollback modes](../benchmarks/v51-rollback.txt) passed 58 cases each. Each checked 66,181,120 state bytes per case and 14,402,560 divergent logits overall. Each forced 59,932 expert loads and checked all 179,796 planes. Minimum free VRAM was 670 MiB in each run.


## Timed runs from the saved prefix

The four [restored runs](../benchmarks/v51-saved.csv) used one executable. The order was off, on, on, off. All four generated the same six replies in 518 verification rounds, with 1,613 of 1,918 proposals accepted, 855 expert misses and 95,864 KV misses. They used the saved-prefix allocation, which fits fewer experts than the fresh runs.

| Direct journal | Pooled tok/s | Slowest reply | Verification ms/round | SM MHz |
| --- | ---: | ---: | ---: | ---: |
| Off | 305.09 | 284.35 | 11.860 | 1,635 |
| On | 311.67 | 288.83 | 11.591 | 1,680 |
| On | 312.05 | 286.64 | 11.571 | 1,680 |
| Off | 308.84 | 285.39 | 11.710 | 1,695 |

Pooled across the two runs per setting, throughput rose from **306.95 to 311.86 tok/s** (+1.60%). Verification fell from 11.785 to 11.581 ms per round. The clocks are medians of 12 late high-utilization device samples. The new path was faster in both orders. Clock variation limits how precisely this sample can isolate its effect. Use `python tools/check51.py` to recalculate the table.

## Nsight Systems

Two [node traces](../benchmarks/v51-trace.csv) covered the same four rounds at 150K. The [trace reader](../tools/trace51.py) checks the executable hash, command arguments, target widths, draft table, graph identities, kernel order and device copy counts. Each interval below starts when the input projection ends and stops when the recurrence begins. It includes launch gaps and device copies, summed over the 30 layers.

| Width in trace order | Previous path, µs | Direct journal, µs | Device copies removed |
| ---: | ---: | ---: | ---: |
| 3 | 215.33 | 75.10 | 60 |
| 8 | 260.20 | 86.85 | 60 |
| 4 | 241.76 | 84.54 | 60 |
| 1 | 74.91 | 75.17 | 0 |

Across the capture, device-to-device copies fell from 221 to 41. The partial replay after the eight-position batch kept one token. It ran 71 kernels in 372 µs, down from 101 in 392 µs. The replay can overlap drafting, so this difference cannot simply be added to the forward savings.

There is a discrepancy in the profiler byte counts. Nsight attributed 9,695,232 copy bytes to the width-three preparation intervals. The argument sizes in the engine account for 4,446,720 bytes there. Width eight also differs by 4,096 bytes. The CSV preserves both counts. The interval measurements use timestamps, independent of byte attribution. Individual kernel and copy timestamps can overlap slightly on the same stream. Copy midpoints assign each transfer to a layer.

Recreate the captures with the archived local run identities and unused profile names. Each label writes an Nsight Systems report and SQLite export under `profiles/`.

```powershell
.\tools\profile19.ps1 -Arm v51-base -Label v51-base-nsys -DraftRows 24576
.\tools\profile19.ps1 -Arm v51-journal -Label v51-journal-nsys -DraftRows 24576
python tools/trace51.py export
```


## Nsight Compute

The [width-six capture](../benchmarks/v51-ncu.txt) used a separate `blockcost` executable. Before capture, it compared all 5,959,680 target logits for 24 positions at each of six widths against single-token evaluation. Every comparison was bitwise equal.

The fifth matching launch ran 384 blocks of 128 threads. It used 26 registers per thread, with zero local spilling requests. Achieved occupancy was 33.15% with enough blocks for 0.39 waves per SM. L1/TEX and L2 hit rates were 56.12% and 77.92%. The leading stall was a dependency on L1/TEX data, 11.4 out of 25.01 warp cycles per issued instruction. The short grid and limited independent work are worth considering before increasing register pressure to optimize this kernel.

The profiler made 15 passes, backing up device state to host RAM. One device-wide sample during profiling showed only 577 MiB free. This diagnostic uses extra memory. Use the independent unprofiled serving runs to check the 640 MiB free-memory requirement. The profiled duration of 4.83 µs is specific to this launch and replay method.

```powershell
ncu.bat --profile-from-start off --kernel-name-base function --kernel-name prepareJournal --launch-skip 4 --launch-count 1 --metrics dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum --section SpeedOfLight --section LaunchStats --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis --export profiles/v51-journal build/live51/blockcost.exe --direct-journal-profile *> profiles/v51-journal-ncu.log
ncu.bat --import profiles/v51-journal.ncu-rep --page details
ncu.bat --import profiles/v51-journal.ncu-rep --page raw --csv
```

## Two independent 150K starts

The [fixed workload](../benchmarks/coding150k.csv) uses exactly 150,000 occupied tokens and a 512-token generation reserve. Both processes loaded the two-shard UD-Q4_K_XL model and evaluated the full prompt once. Each then served five more requests from its own prefix cache. The settings in [v51-args.json](../benchmarks/v51-args.json) add only `--direct-journal` to [v50](../benchmarks/v50-args.json). Neither process used a profiler.

**307.971 visible tok/s pooled** is 101.716% above the 152.67543 tok/s v4-slim baseline. Both processes individually exceeded 305.351 tok/s. Seven of twelve replies reached 300 tok/s, leaving the per-stream requirement open. The candidate stays opt-in. The [v4-slim arguments](../benchmarks/v4-args.json) and [reproduction instructions](../benchmarks/README.md) remain available.

| Measurement | Start A | Start B |
| --- | ---: | ---: |
| Cold load | 8.948 s | 8.959 s |
| Fresh prefill | 153.724 s | 157.157 s |
| First token, excluding load | 155.025 s | 158.442 s |
| Fresh generation | 286.57 tok/s | 287.13 tok/s |
| Five warm replies pooled | 314.01 tok/s | 311.94 tok/s |
| Six replies pooled | 308.74 tok/s | 307.21 tok/s |

The 4,250 intervals between visible tokens took 13.800 s, down from 13.959 s on v50. That is a 1.15% increase in rate. Each process verified 518 rounds, accepting 1,613 of 1,918 proposals. Mean [verification time](../benchmarks/v51-cost.txt) fell from 11.876 to 11.739 ms per round. The [six-width histograms](../benchmarks/v51-fixed-widths.csv), rollback counts and requested transfers matched v50.

The two fresh requests averaged 2.40 tok/s including the wait for the first token. Across all twelve requests that rate was 13.02 tok/s. Mean prefill took 155.44 s, or 965 input tok/s. The 0.25 s difference from v50 is smaller than the 3.43 s spread between the two [prefill runs](../benchmarks/v51-prefill.csv). No prefill speedup is established.

[Output hashes](../benchmarks/recordings.json) and the raw comparison agreed on all 4,262 visible IDs, text bytes and twelve EOS stops. This preserves existing errors too. All six functions passed 100 integer cases per start. One generated assertion failed on seed 17 and the additional fractional-input check failed on seeds 17, 19 and 20.

## Remaining time by seed

| Seed | v50 pooled tok/s | A tok/s | B tok/s | v51 pooled tok/s | ms/round | Budget at 300 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 283.37 | 286.57 | 287.13 | 286.85 | 14.056 | 13.440 |
| 17 | 286.51 | 290.80 | 289.51 | 290.15 | 12.490 | 12.080 |
| 18 | 318.31 | 323.18 | 320.44 | 321.80 | 13.188 | 14.146 |
| 19 | 309.73 | 315.02 | 312.78 | 313.89 | 13.066 | 13.671 |
| 20 | 296.64 | 300.26 | 299.85 | 300.06 | 13.479 | 13.481 |
| 21 | 370.66 | 376.05 | 369.71 | 372.85 | 14.429 | 17.933 |

Seed 20 missed by 0.60 ms in start B despite averaging above 300 across the two processes. Seed 16 needs 59.22 and 56.64 ms less time respectively. Seed 17 needs 50.84 and 58.19 ms. Run `python tools/width48.py --v51` on the [recorded widths](../benchmarks/v51-seed-widths.csv) to check the 225.49 ms total deficit across five replies. With the same schedule and all other costs held fixed, a uniform 5.15% reduction in verification time would cover the largest shortfall. A change limited to width eight would need 12.96%.

## Memory and PCIe

[WDDM samples](../benchmarks/v51-host.txt) peaked at 22.37 GiB dedicated and 23.031 GiB shared in each process. At reply boundaries the minimum free VRAM was 694 MiB, 54 MiB over the 640 MiB requirement. These checks do not establish a continuous minimum between samples. Median GPU utilization was 100% in prefill and 98% in generation. During generation the GPU ran at median SM clocks of 1,650 and 1,620 MHz. The process used about 0.95 logical CPU cores on average.

Each start requested 1,728,929,792 bytes across 819 expert misses and 785,317,888 bytes across 95,864 KV misses. Device-wide PCIe receive samples during generation had medians of 518 and 458 MiB/s on Gen3 ×8. Short sampled bursts and driver traffic make these rates different from dividing requested bytes by wall time.

The [adaptive trace](../benchmarks/v51-trace.csv) verifies the complete path. Expert products were 26.93% of summed kernel time, other matrix products 20.04%, residual mixing 12.48%, drafting 10.79% and DeltaNet plus convolution 3.97%. Kernel time can overlap. These percentages describe the four profiled rounds only.
