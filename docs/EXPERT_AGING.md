# Retaining experts across verification batches

[Performance history](PERFORMANCE.md) · [Offline replay](../tools/age34.py) · [All 56 replay results](../benchmarks/v34-aging.csv)

## Why count rows?

A speculative step can send one, two, three, four, six or eight positions through the target. The original cache gives the same weight to old history after any of these steps. A long tool response processed in groups of eight can therefore leave old routing decisions influential for many more input tokens than a difficult passage generated one token at a time.

[Magnitude's expert horizon](https://github.com/magnitudedev/magnitude/blob/b4f484fe059f2fe03c0264643d7c1508761b053b/inference/engine/executor/src/experts/horizon.rs) and [reuse accounting](https://github.com/magnitudedev/magnitude/blob/b4f484fe059f2fe03c0264643d7c1508761b053b/inference/engine/executor/src/experts/reuse.rs) motivated testing how the clock affects retention. Warpwren's experiment counts all positions processed by the target, including proposals that will later be rejected. The cache has to serve those positions before it knows which proposals the sampler will accept.

For an expert with score `h`, used by `n` of the `b` positions in a layer, [the lookup](../src/residency.cuh) computes one of two scores.

| Setting | Next score |
|---|---|
| Existing verifier | `0.999 * h + n` |
| Experimental `--row-aging` | `0.999^b * h + (n > 0)` |

An expert used by several positions within one batch occupies a single resident slot and needs at most one fill. The second policy credits that use once. Both policies keep the protected slots, exclude all currently requested experts from eviction and select the lowest scoring remaining resident on a miss. The engine retains all weights in host backing and applies the same eight routed experts per position. It never removes an expert from the model.

## Offline comparison

Replay uses fixed routes, the original layer capacities and the original calibration prior mixed with prompt counts. The control reproduces the observed fill totals. The fixed fixture comes from v23 and the four-turn agent investigation from v21. The latter starts at 192,574 tokens and ends at 199,194. They use older verification schedules. All sizes are decimal GB of requested expert weights. The fixed replay begins after prefill. Agent input includes follow-up tool text.

| Replay | Protected per layer | Control GB | Row aging GB | Control misses | Row aging misses |
|---|---:|---:|---:|---:|---:|
| Fixed 150K | 96 | 1.964 | 1.959 | 937 | 935 |
| Fixed 150K | 16 | 1.962 | 1.955 | 936 | 933 |
| Agent | 96 | 24.720 | 23.750 | 11,837 | 11,372 |
| Agent | 16 | 20.928 | 19.996 | 9,998 | 9,555 |

At 96 protected slots, the experimental rule minimized agent verification traffic among the tested settings, from 13.164 to 12.872 GB. Faster decay per batch with a factor of 0.995 and one credit gave a smaller total of 23.608 GB, including 12.925 GB during verification. The difference between retaining 16 and 96 slots was larger than the difference between clocks. The live experiment keeps 96 to isolate the change.

The historical route captures are local research fixtures. With those present, run `python tools/age34.py results/new-aging.csv` with NumPy installed and a new destination. The script does not supply routing hints to the engine. The table measures requested data volume. It excludes transfers for KV pages, overlap with compute, hardware counters and elapsed time.

## Trying the policy

Build `spec150` and use the [multi-turn command](../benchmarks/README.md#new-multi-turn-investigation) with `--row-aging`. Use a new label. Add `--route-trace` to record the selected experts for an audit. Leave route tracing off when timing the engine. Omitting `--row-aging` restores the previous cache rule. The experimental flag requires ranked expert placement, masked routes and batched quad routing. The stock CLI and v4-slim use their existing policy.

The [CPU regression tests](../tests/aging34.py) run with `python tests/aging34.py` and NumPy. They cover protected slots, all 64 active selections, repeated requests, the clock and credit rule, and the minimum number of replaceable slots. [The live comparison](../tools/check34.py) additionally requires local session archives and the route capture. It replays both policies on the candidate routes, checks the control totals on every turn, and compares the candidate counts with each layer’s measured miss count.

## Live test on the four-turn cache investigation

The v33 control and v34 experiment used the same 192,574-token opening and finished at 199,194 tokens. Both kept 96 protected experts per layer and 8,138 slots across the model. The candidate recorded every route to check the replay. The [four measured turns](../benchmarks/v34-turns.csv) are separate from the uninstrumented [session results](../benchmarks/sessions.csv).

| Metric | v33 control | v34 with route recording |
|---|---:|---:|
| Expert fills | 11,816 | 11,364 |
| Follow-up input weights | 11.558 GB | 10.895 GB |
| Verification weights | 13.119 GB | 12.839 GB |
| Total expert requests | 24.676 GB | 23.735 GB |
| Fresh prefill | 213.12 s | 212.17 s |
| Median follow-up time to first token | 2.00 s | 1.96 s |
| Three follow-up requests, including generation | 23.020 s | 22.879 s |
| Pooled generation | 168.37 tok/s | 168.64 tok/s |
| Minimum free GPU memory at turn boundaries | 860 MiB | 860 MiB |

The engine requested **941,645,824 fewer bytes** of expert weights, a 3.82% reduction. The first turn cost about 30 MB extra. All three follow-ups saved transfers. Most savings came from ingesting follow-up inputs, where demand fell 5.73%. Verification demand fell 2.13%. The [traffic breakdown](../benchmarks/v34-traffic.csv) splits the measured turn totals by phase using replay. The replay matched all 160 measured layer and turn counts for v34 and all four control totals.

The 4,515 visible token IDs, rendered bytes, tool feedback, 2,497 rounds, 2,017 accepted proposals out of 2,697, and 415,384 KV requests matched. The first reply still reached the output cap and contained the same arithmetic error. One pair with route capture on only one side cannot establish a 0.16% speed difference. The option stays off by default.
