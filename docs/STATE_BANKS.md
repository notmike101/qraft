# Rotating DeltaNet state and staging prefill in future KV rows

The verifier needs the committed state after a rejection. The prefill pass needs space to hold activations while it reuses each layer's weights across many chunks. Both changes use buffers that Warpwren already allocates. They have separate switches and operate at different times.

## State ownership during verification

With `--rotate-state`, the 60 MiB DeltaNet matrix in the rollback journal doubles as a second state buffer. Each speculative batch reads the committed matrix and writes to the other buffer. Acceptance switches the active buffer. A partial replay starts from the original state and overwrites the speculative result. Rejecting everything keeps the original. A scalar update works in place. The same FP32 recurrence computes every result.

A stream-ordered byte selects the source inside the captured graph. It stays unchanged through partial replay. The convolution, pooling and embedding tails still use a 3,266,560-byte snapshot and restore. Before saving a checkpoint or lending the journal to bulk draft work, the engine copies the active matrix back if needed. Reset and checkpoint restore select the primary buffer.

## Saved 150K comparison

Four processes loaded the same saved prefix in opposite orders, using one executable, the same 24,576 draft rows and all 248,320 target logits. Each process generated six replies with 2,125 visible token intervals. These trials exclude fresh prefill.

| Run order | Pooled tok/s | Slowest tok/s | Verify ms per round |
| --- | ---: | ---: | ---: |
| Original | 295.94 | 274.93 | 11.5134 |
| Rotating | 300.87 | 280.19 | 11.3632 |
| Rotating | 301.74 | 280.19 | 11.3457 |
| Original | 298.32 | 277.94 | 11.4433 |

Pooled across both orders, throughput rose from 297.13 to 301.31 tok/s (+1.41%). Each process ran 544 rounds, including 103 scalar steps, 441 multi-position snapshots and 131 restores. Multiplying 572 copies by 62,914,560 bytes gives **35,987,128,320 bytes less device-to-device copying** in those operations. This estimate excludes checkpoint work. All four processes requested the same expert and KV bytes, with 841 expert misses and 93,935 KV misses.

Run `python tools/check46.py` to check [the 24 streams](../benchmarks/v46-saved.csv) against the published output hashes. With the original logs and binaries, `python tools/check46.py saved` also compares prompt IDs, executable hashes, generated IDs, rendered output, stopping conditions, widths and cache requests.

## Correctness checks

The `blockcost` executable compared 5,959,680 logits at each width of 1, 2, 3, 4, 6 and 8. The rollback test started in both banks, poisoning the primary bank when the alternate held the committed state. All 58 cases matched 66,181,120 bytes of state per case and a total of 14,402,560 logits on divergent continuations. Forced cache misses exercised 59,932 loads and 179,796 weight-plane comparisons.

```powershell
.\build\blockcost.exe --rotate-state-profile
.\build\blockcost.exe --rotate-state-rollback
```

## Prefill storage

With `--future-kv`, late attention layers temporarily lend unoccupied cache rows to the prefill pass. A 256-token residual plane is 8 MiB, the size of 4,096 KV rows. The engine parks the draft weights in host memory and keeps 19 planes in their GPU allocation for packed inputs. The old input arena, remaining parked space and local scratch hold 93 residual planes on the measured configuration.

Only attention layers that run during the final, ordered pass can lend storage. If a sweep borrows H planes, they store the first H chunks. Their addresses start after the first H chunks of future KV writes. The ordered pass reads all H residuals before any write can reach those addresses. The planner reduces the sweep size as the cache fills. It preserves the entire occupied prefix and output reserve. The `verify` test checks bounds, layer order and disjoint live ranges across 24,600 layouts and checks the 150K schedule.

## Nsight Systems

Two captures used the same executable, 24,576 proposal rows and four forced width-eight verifications. Each recorded 4,920 kernel launches including 160 routed gates, four full target heads and two partial replays. The 180 DeltaNet calls took 2.225 ms in place and 2.245 ms with rotation. The savings came from the journal.

| State handling | Logical bytes per copy | Six journal spans, summed |
| --- | ---: | ---: |
| Snapshot and restore | 66,181,120 | 0.9213 ms |
| Rotate and copy tails | 3,266,560 | 0.0421 ms |

In both traces, Nsight reported two equal-size copy activities per graph launch under one correlation ID. The code issues one journal copy per verifier or replay. The table measures from the first start to the last end in each group and counts the buffer once. Adding all activity bytes would double the logical payload.

```powershell
.\tools\profile19.ps1 -Arm v46-base -Label v46-ref-trace -DraftRows 24576 -WidthEight
.\tools\profile19.ps1 -Arm v46-rotate -Label v46-rot-trace -DraftRows 24576 -WidthEight
python tools/trace46.py
```

These commands use local saved processes and write new captures. The capture labels must be unused. Only the unprofiled runs contribute to reported token rates.

## Two independent 150K starts

The [v46 arguments](../benchmarks/v46-args.json) add only `--rotate-state` and `--future-kv` to [v45](../benchmarks/v45-args.json). Both unprofiled processes evaluated the same 150,000 prompt tokens with 512 output positions reserved. Each restored the complete prefix five times. All 4,262 visible IDs, rendered bytes and 12 EOS stops matched the frozen v4-slim outputs. The width counts, acceptances, rollback counts and cache requests also matched v45.

| Metric | Start A | Start B |
| --- | ---: | ---: |
| Model load | 8.83 s | 8.96 s |
| Fresh prefill | 153.38 s | 156.88 s |
| Fresh first token, excluding load | 154.67 s | 158.16 s |
| Median prefix-hit first token | 0.327 ms | 0.367 ms |
| Six replies, pooled | 296.95 tok/s | 295.56 tok/s |
| Five warm replies, pooled | 301.24 tok/s | 299.74 tok/s |
| Minimum free GPU memory at reply boundaries | 692 MiB | 692 MiB |

The [segments](../benchmarks/v46-prefill.csv) ended at positions 68,864, 119,296, 149,760 and 150,000. The [storage log](../benchmarks/v46-sweeps.csv) shows 176, 104 and 26 borrowed planes across the three sweeps. Each sweep scheduled 12 uploads. The 240-token tail used the regular path. Scheduled layer-weight uploads fell from 72 to 36, or 35.03 to 17.52 GB per start. Other transfers still occur. Both mean prefill and time to first token improved by about 1.54 seconds. The difference between the two new prefill times was larger than the mean improvement over v45.

[GPU and host samples](../benchmarks/v46-host.txt) showed PCIe Gen3 ×8 under load, with median GPU utilization of 100% during prefill and 98% during generation in each run. The peak sampled temperature was 77.69 °C. Prefill used about 0.07 logical CPU cores on average, compared with 2.7–2.8 during loading. WDDM peak dedicated and shared process memory were 22.37 and 23.03 GiB. The engine intentionally backs experts and KV data in host memory. Shared usage alone cannot establish paging. Generation requested 3.399 GB of expert weights and 1.539 GB of KV rows across both starts. These counts exclude other PCIe traffic.

### What is left to save

The twelve replies took 14.346 seconds to stream, down from 14.499 on v45. That yields **296.255 tok/s** across 4,250 intervals, a 94.04% increase from v4-slim and 1.07% from v45. Warm replies pooled at 300.488 tok/s. Fresh replies pooled at 278.200 tok/s after the first token and 2.408 tok/s including the initial waits. Only four streams met 300 tok/s.

| Seed | v45 pooled tok/s | v46 A | v46 B | v46 pooled tok/s | Mean ms/round | Budget at 300 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 274.85 | 278.66 | 277.74 | 278.20 | 13.761 | 12.761 |
| 17 | 278.33 | 280.45 | 280.45 | 280.45 | 12.454 | 11.643 |
| 18 | 306.52 | 311.56 | 308.29 | 309.92 | 13.368 | 13.810 |
| 19 | 290.03 | 294.52 | 294.97 | 294.75 | 12.469 | 12.251 |
| 20 | 285.58 | 289.65 | 285.99 | 287.81 | 13.313 | 12.772 |
| 21 | 357.14 | 362.14 | 360.87 | 361.50 | 14.591 | 17.582 |

Reaching 305.351 pooled tok/s requires saving 427.33 ms over both starts. Reaching 300 in every stream is stricter. The slowest stream needs 8.01% higher throughput. Seed 17 needs up to 112.01 ms less time even though seed 16 had the lowest rate. A [round](../benchmarks/v46-cost.txt) averaged 13.185 ms, of which 11.562 ms went to target verification. The remaining work is concentrated in the target kernels, particularly expert and matrix products.

The independent integer tests passed. The generated assertion failure on seed 17 and fractional-input failures on seeds 17, 19 and 20 remain. The outputs establish parity on this workload only. The original v4-slim settings are still available via the [replay instructions](../benchmarks/README.md#fixed-150k-experiment).

```powershell
python tools/check46.py budget
python tools/sweep46.py
```

Both commands use checked-in records. With the original run files, `python tools/check46.py fixed` checks all four v45 and v46 processes, including the settings, token arrays, output bytes and exact work. The raw outputs, models and profiler captures stay local.

## Four-turn coding investigation

The frozen history covers 74 files, with tool feedback and follow-up questions about expert eviction. The same v46 binary started at 192,574 tokens and ended at 199,194. The agent used 13 host layers. Its four sweeps comprised 269, 247, 170 and 65 chunks, with 176, 154, 77 and zero borrowed planes. Two shorter steps handled the remaining 318 tokens. Compared with v45, scheduled uploads fell from 120 to 60 (58.38 to 29.19 GB) and observed prefill fell from 210.29 to 209.48 seconds. This is one session per build.

| Turn | Context after reply | Visible tokens | v45 tok/s | v46 tok/s |
| --- | ---: | ---: | ---: | ---: |
| Cache trace | 194,110 | 1,536 | 168.71 | 170.40 |
| Traffic analysis | 195,328 | 612 | 179.47 | 180.78 |
| Throughput bound | 197,260 | 1,185 | 186.50 | 188.34 |
| Handoff | 199,194 | 1,182 | 178.72 | 179.67 |

The [four replies](../benchmarks/sessions.csv) pooled at 178.67 tok/s, up 0.84% from 177.18. Follow-ups averaged 138.18 tok/s including the waits for the first token. The median follow-up wait was 1.84 seconds. Including loading, fresh prefill and all four responses, the process delivered 17.73 tok/s in 254.69 seconds.

All 4,515 visible tokens, rendered bytes, stop conditions, cue checks and cache requests matched v45. The first answer hit its length cap and retained a calculation error. The other three ended at EOS. GPU headroom at reply boundaries stayed at or above 812 MiB. Requests totaled 21.995 GB of expert weights and 3.419 GB of KV data.

In the [width breakdown](../benchmarks/v46-session-widths.csv), widths one and two handled 1,908 of 2,525 rounds. Widths four and above consumed 23.96% of target verification time here and 70.68% on the fixed task. The agent advanced 1.79 visible intervals per round, compared with 3.91 on the fixed prompt. The two benchmarks differ in task, context, reuse and proposal acceptance.

Use `python tools/check46.py agent` with the original logs and `python tools/sweep46.py` with the published data. The [agent replay guide](../benchmarks/README.md) describes how to run a new investigation.

## Counter check on a width-six block

Nsight Compute sampled the fifth matching recurrence kernel in the width-six `blockcost` capture. The first attempt with rotation stopped at the 640 MiB free-memory check. Both profile modes now reserve an additional 256 MiB **in the diagnostic executable only**, which placed nine layers on host memory. The reruns used the same binary, recorded all six exact-width checks and left 1,106 and 1,030 MiB free respectively. These diagnostic runs do not contribute to the generation rates.

| Counter | In place | Rotating |
| --- | ---: | ---: |
| Duration | 14.34 µs | 15.14 µs |
| Warp instructions executed | 1,798,144 | 1,843,200 |
| Registers per thread | 37 | 37 |
| Achieved occupancy | 75.68% | 76.14% |
| L1/TEX hit rate | 82.18% | 76.78% |
| L2 hit rate | 71.50% | 71.03% |
| DRAM read | 2.33 MB | 2.30 MB |

The bank selector added 2.51% more instructions. The two isolated kernels had similar occupancy. A single replay cannot establish a production timing difference of less than a microsecond. The Systems traces and the unprofiled comparison above measure the effect of eliminating journal copies.

```powershell
$metrics = 'dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed.sum'
foreach ($arm in 'inplace','bank') {
    $symbol = if ($arm -eq 'bank') { 'bankDelta' } else { 'delta' }
    $mode = if ($arm -eq 'bank') { '--rotate-state-profile' } else { '--cold-separate-profile' }
    ncu.bat --profile-from-start off --kernel-name-base function --kernel-name $symbol --launch-skip 4 --launch-count 1 --metrics $metrics --section SpeedOfLight --section LaunchStats --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis --export "profiles/v46-$arm" build/blockcost.exe $mode
}
```
