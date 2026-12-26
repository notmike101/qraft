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
