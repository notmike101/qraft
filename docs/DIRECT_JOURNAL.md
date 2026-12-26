# Direct DeltaNet journal writes

A speculative block needs the raw input projections again whenever the target keeps only part of the block. In v50 each of the 30 DeltaNet layers wrote its projections to scratch, copied them into the journal, updated a causal convolution in place and then normalized the result. The v51 experiment writes the projection result into the existing journal. A single kernel prepares the inputs for the recurrence in scratch. The raw gate values stay in the journal for the output gate.

The switch is `--direct-journal` in `spec150`. Omit it for the previous path. The change applies to journaled verification at widths 2, 3, 4, 6 and 8 and to partial replay. Single-token generation and prompt ingestion keep their existing kernels. All experts and all 248,320 target logits remain available. The DFlash2 proposal table has 24,576 rows.

## How parallel preparation preserves the prefix

Each verification block starts with a snapshot of the last three input rows. The [preparation kernel](../src/linear.cuh) runs a block of 128 threads for each position and head. When a convolution tap falls before position zero, the kernel reads it from that snapshot. Otherwise the tap comes from the projection journal. Both inputs remain unchanged throughout verification and replay.

For example, after verifying eight positions and keeping only the first, replay reads the three snapshot rows and the first new row. The new history contains the two most recent snapshot rows and that one new row. A rejected position never supplies a tap. Only the block for the final position writes history for its head. A zero-length commit restores the snapshot directly.

The convolution expression, per-head FP32 reduction order, beta and decay expressions are unchanged. The [engine](../src/engine.cuh) still runs the recurrence in token order and uses the same two state banks. The target stream owns the scratch arrays during replay. The draft stream has its own scratch. Separate graph keys distinguish each path in both verification and replay.

Each multi-position round avoids 60 device-to-device copies and 30 preparation launches. For width 8, that is 30 Ã— 8 Ã— (12,288 + 64) Ã— 4 = 11,857,920 bytes of copy payload. The projection still writes those values once and the new kernel reads the required taps. This change does not reduce expert or KV transfers over PCIe.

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

| Width in trace order | Previous path, Âµs | Direct journal, Âµs | Device copies removed |
| ---: | ---: | ---: | ---: |
| 3 | 215.33 | 75.10 | 60 |
| 8 | 260.20 | 86.85 | 60 |
| 4 | 241.76 | 84.54 | 60 |
| 1 | 74.91 | 75.17 | 0 |

Across the capture, device-to-device copies fell from 221 to 41. The partial replay after the eight-position batch kept one token. It ran 71 kernels in 372 Âµs, down from 101 in 392 Âµs. The replay can overlap drafting, so this difference cannot simply be added to the forward savings.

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

The profiler made 15 passes, backing up device state to host RAM. One device-wide sample during profiling showed only 577 MiB free. This diagnostic uses extra memory. Use the independent unprofiled serving runs to check the 640 MiB free-memory requirement. The profiled duration of 4.83 Âµs is specific to this launch and replay method.

```powershell
ncu.bat --profile-from-start off --kernel-name-base function --kernel-name prepareJournal --launch-skip 4 --launch-count 1 --metrics dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum --section SpeedOfLight --section LaunchStats --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis --export profiles/v51-journal build/live51/blockcost.exe --direct-journal-profile *> profiles/v51-journal-ncu.log
ncu.bat --import profiles/v51-journal.ncu-rep --page details
ncu.bat --import profiles/v51-journal.ncu-rep --page raw --csv
```
