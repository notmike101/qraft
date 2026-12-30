# Reusing expert weights for the final prompt rows

[Source](../src/engine.cuh) · [Planner](../src/prefill_chunks.h) · [Staged draft control](STAGED_DRAFT.md) · [Prior independent evaluation](QUALIFICATION.md)

**v222 is experimental.** The first fixed start had one reply at 299.265291 tok/s. The other eleven passed the 300 tok/s floor. Keep this result even though the fixed mean and both long-prompt prefill means passed. No release.

## Where the time went

The 192,574-token review used three layer sweeps of 312, 286 and 153 complete chunks. Expert panels require at least 64 actual positions. A remainder of 62 made the old planner leave another 256 positions out of the sweep and run batches of 128 and 190. These two batches loaded all three routed matrices on each of 13 host-backed layers. The [Nsight Systems comparison](../benchmarks/v222-traffic.csv) covers the beginning of the final sweep to the start of draft restoration. Opening the range before the sweep charges the new path for all the extra computation it absorbed.

| Measurement | v220 | v222 |
|---|---:|---:|
| Final sweep wall, s | 31.585 | 32.087 |
| Time after the sweep, s | 2.335490 | 0.000024 |
| Entire range, s | 33.921 | 32.087 |
| H2D outside kernel execution, s | 2.065 | 0.109 |
| Large copies after sweep | 78 | 0 |
| Explicit H2D in entire range, bytes | 20,039,243,512 | 7,389,222,648 |

The 733,944 bytes of input for the last 318 tokens moved into the bulk transfer. The remaining 12,650,020,864 bytes disappeared. These are CUDA transfer records. Real device RX estimates include other work and sampling error. See [paired transfer and wall differences](../tools/tail222.py). Profile timings are diagnostic. All qualification measurements below come from unprofiled processes.

## How the flag works

`--sweep-tail` keeps every original batch width and the original window schedule. It reserves one full residual plane per extra batch using the existing future-KV planner and checks the input staging limit. If there is insufficient room, the ordinary forward calls handle the tail. No position is padded, omitted or restored. The last review sweep uses 72 borrowed planes instead of 70. The 150K history needs one 240-row tail.

Host workers gather exactly the contiguous input rows. The extra batches execute after full chunks at each layer, with separate residual planes and the ordinary projection dispatch. They never replay the 256-row graph. The last batch uses the same single-position output head as the ordinary forward path before synchronization. Decoder scratch, recurrent journal, RNG, draft history, expert residency and context capacity are unchanged. The default path stays selectable by omitting the flag.

The first compile exposed an old staging diagnostic. Its zero-tail default was restored. The five native CPU tests include a [planner check](../tests/verify.cpp) across lengths 64 through 262,144. All [591 device instruction signatures](../benchmarks/v222-instructions.csv) match v220. [Nsight replay](../tools/session222.py) compared 61,623,680 route bytes, the complete draw audit, rendered bytes, token IDs, stop states and 2,429 review verification rounds. See [checksums](../benchmarks/v222-checks.csv), [sweeps](../benchmarks/v222-sweeps.csv), [kernel grids](../benchmarks/v222-shapes.csv), [audit](../benchmarks/v222-audit.csv), [targets](../benchmarks/v222-targets.csv) and [exclusive time](../benchmarks/v222-verification.csv).

## Matched requests

The 00:33 Central freeze used one [fixed configuration](../benchmarks/v222-args.json) and its [agent equivalent](../benchmarks/v222-agent.args). Fixed order was v57, v147, v220, v222 then the reverse. Review started in the opposite order. The original v57 executable retained its historical protected expert budget. The three modern arms used the same v222 executable. Only the last arm enabled tail reuse. All arms retained the historical sampling settings, 640 MiB minimum free VRAM, every expert, full target head and unchanged model precision.

| Workload | Arm | Mean prefill s | Mean process s | Pooled tok/s | Fixed minimum or agent follow-ups |
|---|---|---:|---:|---:|---:|
| Fixed | v57 | 159.463 | 180.933 | 312.722 | 298.448 |
| | v147 | 119.438 | 140.571 | 316.100 | 299.512 |
| | v220 | 117.547 | 138.531 | 318.191 | 301.398 |
| | v222 | 116.978 | 138.115 | 317.130 | 299.265 |
| Review | v57 | 213.271 | 256.403 | 186.589 | 143.375 |
| | v147 | 159.508 | 201.460 | 192.270 | 148.536 |
| | v220 | 157.411 | 199.549 | 193.835 | 149.759 |
| | v222 | 154.853 | 196.909 | 193.293 | 149.253 |

Against v220 the review saved 3.151 and 2.131 s through exit. Both fixed and review generation were slightly slower than v220. The review opening took 154.472 and 155.233 s. Its mean clears the threshold by only 147 ms. The fixed starts took 116.864 and 117.093 s. A 482-interval stream took about 3.94 ms too long to meet the individual threshold. At 127 rounds, that is about 31 microseconds per round. The verifier averaged 11.218 ms that turn versus 11.134 and 11.054 in the controls. Such a small difference needs independent repetition.

All 36 starts completed. All 176 replies matched the controls, including the same [task failures](QUALIFICATION.md#independent-coding-tasks-and-near-capacity-replay). Across all 34 distinct turns, decode work also matched the staged draft in v221. The lowest candidate headroom was 715.898 MiB. The following mean process times include all follow-ups.

| Case | v57 s | v222 s | v57 → v222 pooled tok/s |
|---|---:|---:|---:|
| Async batch | 228.901 | 170.478 | 288.47 → 289.04 |
| Mail | 230.575 | 172.905 | 266.30 → 268.76 |
| Ledger | 302.358 | 225.737 | 193.39 → 195.74 |
| Rollout | 301.702 | 227.319 | 211.56 → 219.28 |
| Hot experts | 315.321 | 239.245 | 183.46 → 188.56 |

## Reproduce

Use the [benchmark guide](../benchmarks/README.md). The local paired launcher is `./tools/qualify.ps1 -Tail`. Add `-Step N` for one new run. This requires private archives, a verified artifact manifest and unused labels. For the public checks run the following from the repository root with assertions enabled.

```powershell
python tools/isa222.py
python tools/session222.py
python tools/qualify.py --tail
python tools/decision221.py --tail
python tools/tail222.py
```

Inspect [all starts](../benchmarks/v222-attempts.csv), [per-turn results](../benchmarks/v222-trials.csv), [work and cache requests](../benchmarks/v222-work.csv), [resource samples](../benchmarks/v222-resources.csv), [clocks](../benchmarks/v222-clocks.csv), [power integrals](../benchmarks/v222-power.csv) and [means and standard deviations](../benchmarks/v222-summary.csv). The process clock includes startup and exit. Warm TTFT excludes loading. Follow-up speed includes each wait. See [v221](QUALIFICATION.md) for task scoring.
