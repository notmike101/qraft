# Signed Q8 projections with compact attention

[Replay the study](../benchmarks/README.md#v143-combined-prefill) · [v137 selection and attention](COMPACT_ATTENTION.md) · [v142 signed projections](SIGNED_PROMPT.md) · [Live priorities](OPTIMIZATION_ROADMAP.md#next-projection-experiment)

## v143 question

Can the attention savings from v137 and the Q8 savings from v142 survive in a single run? The separate Nsight Systems sweeps saved 0.952 s and 0.741 s against the same archived v131 control. Adding those values would suggest 1.693 s. That calculation ignores clocks, contention and other changes during each capture.

Use the [original v142 executable](../benchmarks/v142-instructions.csv) on both sides of the timing comparison. It already includes the two v137 kernels. Keep the v131 paired-value settings and change just three switches together.

| Switch | Eligible work |
| --- | --- |
| `--signed-prompt` | Sign extension of the second byte in three large Q8 projection shapes |
| `--bounded-values` | Four-component attention values with the two-block register bound |
| `--prompt-filter` | Exact shared-memory selection with overflow fallback to the original row |

The [binary fingerprint](../benchmarks/v143-checks.csv) matches v142. No new allocation, precision, model, sampler, drafting, eviction or rollback settings enter this comparison. Both arms keep row aging off. A combined test cannot isolate the contribution of each switch. It also cannot settle v137's separate whole-process regression.

## Nsight Systems

The new four-turn capture matched every byte of the archived 61,623,680-byte routing record and 879,547-byte target draw record. The [launch checks](../tools/session143.py) count 60,080 signed projections, 7,510 bounded attention kernels and 7,510 pairs of selection kernels. The first export identified a short-name collision between the selector and an earlier route compactor. We applied the existing v137 grid and block check to v143 and revalidated the original trace. No second capture or timing selection was necessary.

The first seven rows below partition each sweep total across the three traced sweeps. Wall time in a kernel family includes overlap with copies and excludes simultaneous execution with a different kernel. The “other” row includes concurrent kernels. Positive savings favor the combined candidate.

| GPU interval in seconds | v131 | v137 | v142 | v143 | v131 − v143 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8 | 71.845 | 72.150 | 71.144 | 72.337 | −0.491 |
| Attention values | 9.319 | 8.684 | 9.317 | 8.741 | +0.578 |
| Selection | 1.500 | 0.649 | 1.499 | 0.652 | +0.847 |
| Routed gate | 23.263 | 23.354 | 23.260 | 23.583 | −0.320 |
| Routed down | 16.754 | 16.823 | 16.752 | 17.026 | −0.272 |
| No kernel active | 1.860 | 1.875 | 1.863 | 1.905 | −0.045 |
| Other | 25.956 | 26.012 | 25.924 | 26.215 | −0.259 |
| **Sweep total** | **150.499** | **149.547** | **149.758** | **150.460** | **+0.039** |
| Three large Q8 products, summed | 49.638 | 49.847 | 48.960 | 49.786 | −0.148 |
| H2D outside kernels | 1.006 | 1.040 | 1.009 | 1.035 | −0.029 |

The final two rows overlap the partition. Across Q8, attention values and selection, the measured saving was 0.934 s. The rest of the sweeps took 0.895 s longer, including 0.591 s more for unchanged gate and down kernels. The first sweep lost 0.281 s, then the second and third saved 0.178 and 0.143 s. The largest projection's median improved early (1,306.7 to 1,289.7 µs) and regressed late (1,335.1 to 1,345.3 µs). There is no evidence here for directly adding the two isolated gains.

[Reconciled intervals](../benchmarks/v143-joint.csv) · [Disjoint timeline](../benchmarks/v143-timeline.csv) · [Per-sweep totals](../benchmarks/v143-sweeps.csv) · [Q8 products](../benchmarks/v143-products.csv) · [Input-width specific windows](../benchmarks/v143-phase.csv) · [Target verification](../benchmarks/v143-targets.csv)

### Matched requests

Eight independent unprofiled starts used the same executable. Each fixed process opened with 150,000 tokens and produced six replies. Each four-turn review started with 192,574 tokens across 74 files and finished at 199,194 occupied. Cold TTFT uses the request timer. Whole process includes model loading and teardown. Streaming pools first-to-last visible intervals. Follow-up rates include waits for the three tool responses.

| Metric | Fixed control | Fixed v143 | Review control | Review v143 |
| --- | ---: | ---: | ---: | ---: |
| Load, s | 8.949 | 9.007 | 7.384 | 7.385 |
| Tokenization, ms | 25.486 | 26.567 | 96.696 | 106.286 |
| Fresh prefill, s | 117.156 | 115.934 | 154.806 | 152.666 |
| Cold TTFT, s | 118.469 | 117.243 | 156.244 | 154.088 |
| Warm TTFT mean, ms | 10.550 | 10.502 | 1,664.748 | 1,667.878 |
| Warm TTFT worst, ms | 10.800 | 10.560 | 1,743.872 | 1,743.539 |
| Whole process, s | 138.494 | 136.973 | 196.769 | 194.369 |
| Pooled visible tok/s | 315.696 | 317.438 | 193.304 | 193.491 |
| Slowest reply, tok/s | 299.388 | 299.462 | 182.254 | 182.288 |
| Follow-ups with waits, tok/s | — | — | 149.588 | 149.599 |
| Minimum reported free MiB | 753.332 | 751.332 | 877.203 | 877.332 |

Positive savings favor the candidate. Clocks and energy cover the observed prefill polling window. They are sensitive to start order and thermal conditions.

| Pair in execution order | Prefill control → test, s | Saved prefill / TTFT / process, s | Mean SM MHz | Board kJ |
| --- | ---: | ---: | ---: | ---: |
| Review, candidate first | 154.742 → 150.809 | +3.934 / +3.938 / +4.114 | 1,336 → 1,360 | 45.44 → 44.62 |
| Fixed, control first | 117.049 → 116.115 | +0.934 / +0.935 / +1.047 | 1,341 → 1,336 | 34.15 → 33.85 |
| Fixed, candidate first | 117.263 → 115.752 | +1.511 / +1.518 / +1.997 | 1,337 → 1,340 | 34.14 → 33.80 |
| Review, control first | 154.869 → 154.522 | +0.347 / +0.376 / +0.686 | 1,334 → 1,317 | 45.36 → 45.13 |

[Every request](../benchmarks/v143-trials.csv) · [Process records](../benchmarks/v143-attempts.csv) · [Thermal samples](../benchmarks/v143-clocks.csv) · [Power windows](../benchmarks/v143-power.csv) · [Verification widths](../benchmarks/v143-rounds.csv)

### Decision

Both execution orders improved fresh prefill, TTFT and process duration on both workloads. The mean prefill changes were 1.223 s fixed and 2.140 s review. The mean process changes were 1.522 s fixed and 2.400 s review. The review effect varied substantially. The first candidate ran 23.57 MHz faster than its matched control, while the second ran 16.80 MHz slower. In the latter pair the first sweep lost 42 ms and the last saved 380 ms. Across ten v131 settings starts per workload, [sample standard deviations](../tools/variation142.py) were 0.240 s fixed and 0.754 s review. Keep the complete observed times as the decision metric.

The [clock summary](../benchmarks/v143-clock-summary.csv) recorded software thermal slowdown in 2,076 of 2,091 prefill polls with no hardware slowdown or power brake active at a poll. All four candidate prefill windows used slightly less board energy. The [review hardware samples](../benchmarks/v143-hardware.csv) showed Gen 3 ×8, median PCIe receive rates of 14,038 and 13,671 KiB/s, peaks above 10.8 million KiB/s, 23,351 MiB peak device usage and over 66 GiB of host memory available. Keep the 640 MiB reply guard and all thermal protections.

All 40 replies matched inputs, IDs, bytes, seeds and stop conditions. All review checks passed. Each review took 2,429 verification rounds with 2,085 of 3,012 proposals accepted, 615 rollbacks, 8,972 expert misses and 445,474 KV misses. Requested expert and KV payloads were unchanged at 18.774 and 3.649 GB per review. Warm review TTFT grew by 3.13 ms on average. Streaming and follow-up changes were too small to establish a generation gain.

**Retain v131 as development control and keep v143 opt-in.** Seed 17 reached only 299.462 tok/s in the first candidate run and 299.388 in the reverse control. Each arm cleared the 300 tok/s floor for 11 of 12 fixed replies. The control also missed the 316 pooled gate. Both prefill and both agent goals remain open. Keep v57 and v4-slim unchanged. No independent transfer or unseen workload qualification was attempted.
