# Register pressure and exact sparse selection

[Four-component integration that regressed](VALUE_QUADS.md#v133-integration) · [CUDA values](../src/value_quads.cuh) · [CUDA selector](../src/short_list.cuh) · [Reproduction](../benchmarks/README.md#v134-through-v137-compact-attention)

## v134 register pressure

The sparse-only replay in v132 used 128 registers per thread. The integrated v133 kernel had to handle dense rows too. It used 181 registers and its split took 0.686 s longer in the review. Can the same calculation recover two resident blocks per SM with the dense branch present?

Compare the production v131 split and combine against three variants in [the same executable](../tests/query_tiles.cu). Use the same 90 real selections, two synthetic numeric seeds, 12 balanced passes and three repetitions per pass. Check bitwise partials, outputs and fences before timing. Collect Nsight Compute separately on nine split calls per arm.

| Variant | Registers | Achieved occupancy | Median split + combine change | Faster comparisons |
| --- | ---: | ---: | ---: | ---: |
| v131 paired values | 128 | 32.05% | Reference | — |
| Four components, dense branch included | 181 | 16.24% | +6.19% | 0/180 |
| Same body with `__launch_bounds__(256,2)` | 128 | 32.22% | **−5.06%** | **180/180** |
| Specialize the dense branch | 128 | 32.32% | −4.96% | 180/180 |

[Events](../benchmarks/v134-tiles.csv) · [Paired medians](../benchmarks/v134-summary.csv) · [Compute counters](../benchmarks/v134-compute.csv) · [Instructions](../benchmarks/v134-instructions.csv) · [Sweep estimates](../benchmarks/v134-estimate.csv)

The v131 kernels matched the original instructions. Factoring the four-component body into an inline function changed the auxiliary unbounded kernel's hash from `dfe301` to `dba60c`, even though both have 8,248 instructions. Treat that arm as a diagnostic. Use commit `858c13d` for an exact v133 build. No arm showed local load or store sectors in the sample. The bounded variant saved 5.07% and 5.18% by order, 4.99% and 5.26% by seed. Keep the original dense logic and explicitly request the register budget. The two extrapolations suggest 0.47–0.51 s of review savings. Compute Sanitizer reported zero errors in the sampled replay.

## v135 exact candidate sets

[Basalt PR 4986](https://github.com/jesdga95/basalt/pull/4986) by iggerask and [PR 5027](https://github.com/jesdga95/basalt/pull/5027) by HyacinthLo suggested testing sampled cutoffs, bounded candidate storage and exact fallback at long context. Qraft uses its own implementation and FP32 score ordering. All measurements below are local.

Test on [nine captured panels](../benchmarks/v98-samples.csv) at 38,400, 116,736 and 190,464 tokens in layers 3, 19 and 39. For each of the 2,304 rows, establish the top 512 using all nonnegative FP32 score bits. Resolve ties by earliest ID, then emit in position order. All 1,179,648 IDs matched the capture. Keep scores at or above each proposed threshold. A pilot samples every nth key and aims for 768 survivors. The full histogram keeps the entire cutoff bin.

| Filter | Median survivors | Range | Fewer than 512 | More than 1,024 |
| --- | ---: | ---: | ---: | ---: |
| Qraft 512 bins | 569 | 512–755 | 0 | 0 |
| Every eighth key | 761 | 603–983 | 0 | 0 |
| Every sixteenth key | 754 | 459–1,105 | 4 | 7 |
| Every 32nd key | 732 | 340–1,336 | 73 | 69 |

[All survivor counts](../benchmarks/v135-filters.csv) · [Reference selection and filters](../tools/filters135.py)

Choose the existing monotone bins. Counting every key in the first pass guarantees at least 512 survivors on sparse rows. The storage limit still needs a fallback for concentrated scores or ties.

## v136 CUDA selection

Use one 512-thread block per query. Compact up to 1,024 survivors in shared memory. Restore position order using contiguous warp ranges and local ranks before four radix passes. Preserve the earliest positions at the threshold. A second kernel reads the original scores for rows over capacity. Leave rows with at most 512 keys untouched. The [test](../tests/score_panel.cuh) checks all scores, positions and guards, plus tied rows spanning positions 1,921–2,176 and 261,889–262,144. The latter forces overflow. Memcheck reported zero errors.

Time the unchanged score panel, selection and fallback launch together. Use two independent processes, 24 balanced passes of eight repetitions and reverse the panel order in the second process. Both reference kernels [match v131](../benchmarks/v136-replay-isa.csv).

| Shared histogram updates | Median change | Best to worst | Faster comparisons |
| --- | ---: | ---: | ---: |
| Direct atomic adds | **−13.61%** | −14.98% to −1.61% | **18/18** |
| Combine matching lanes in coarse pass | −5.54% | −8.19% to +7.16% | 12/18 |
| Combine in coarse and radix passes | −5.01% | −7.82% to +7.82% | 12/18 |

[Events](../benchmarks/v136-short.csv) · [Order comparisons](../benchmarks/v136-summary.csv) · [Compute counters](../benchmarks/v136-compute.csv) · [Estimates](../benchmarks/v136-estimate.csv)

Direct atomic adds saved 13.52% and 13.73% by launch order. In a separate Nsight Compute pass the selector alone averaged 225.38 µs before and 95.56 µs after, including the fallback launch. Global load sectors fell from 5.57 to 1.85 million and warp instructions from 21.32 to 9.10 million. Projected savings were 0.80–0.82 s. Together the isolated probes predict about 1.3 s less review prefill before integration effects.

## v137 integration

Run v131 settings with and without **both** `--bounded-values` and `--prompt-filter`. The split keeps its dense branch and 33 partials. Selection borrows 1 KiB of partial output for 256 counts on the same stream before the split writes it. Partial batches keep the original selector. Neither flag changes verification. There is no persistent allocation. Request comparisons measure the combination. The separate replay results above cannot establish either flag's independent wall-time effect.

The [98 boundary cases](../benchmarks/v137-edges.csv) cover four combine modes, the sparse transition and positions through 262,144. Memcheck reported zero errors and the selector check passed again. The [522 kernel hashes](../benchmarks/v137-instructions.csv) include 518 unchanged v131 kernels and four matching the v134 and v136 probes. The [edge executable](../benchmarks/v137-probe.csv) matched the three production kernels under test.

### Nsight Systems

[Draw and route digests](../benchmarks/v137-checks.csv) · [All target rounds](../benchmarks/v137-targets.csv) · [Disjoint intervals](../benchmarks/v137-timeline.csv) · [Grids](../benchmarks/v137-shapes.csv) · [Sweep and copy accounting](../benchmarks/v137-sweeps.csv) · [Reference](../benchmarks/v137-attention.csv) and [candidate](../benchmarks/v137-periods.csv) windows

| Four-turn review capture | v131 | v137 |
| --- | ---: | ---: |
| Early / middle / late split median, µs | 1,200 / 1,226 / 1,267 | 1,143 / 1,141 / 1,166 |
| Split summed / exclusive / alone, s | 9.320 / 9.319 / 9.230 | 8.685 / 8.684 / 8.599 |
| Selector summed / exclusive / alone, s | 1.500 / 1.500 / 1.481 | 0.650 / 0.649 / 0.641 |
| Scoring and selection exclusive, s | 6.734 | 5.899 |
| Q8 products exclusive, s | 71.845 | 72.150 |
| Gate and down exclusive, s | 40.018 | 40.177 |
| H2D outside kernels, s | 1.006 | 1.040 |
| Three prefill sweeps, s | 150.499 | 149.547 |

Exclusive time includes concurrent copies and excludes concurrent kernels. Alone excludes both. The split and selector saved **1.486 exclusive seconds** together. The 7,510 extra fallback launches consumed 15.60 ms in total, included above. Launch counts do not tell us how many rows overflowed. Whole sweeps saved **0.952 s**. The first sweep took 0.110 s longer. The middle and last saved 0.580 and 0.482 s. Slower Q8 products and gate and down kernels account for 0.464 s of the difference between the local and sweep savings. Both captures transferred 22.338 GB H2D and 185.266 GB D2D. Routes, target draws, widths and graph node counts matched across all 2,429 rounds. Widths one and two still occupied 13.064 GPU seconds.

### Matched requests

Eight independent unprofiled starts used the same executable. Each fixed process opened with 150,000 tokens and produced six replies. Each four-turn review started with 192,574 tokens across 74 files and finished at 199,194 occupied. Cold TTFT uses the request timer. Whole process includes model loading and teardown. Streaming pools first-to-last visible intervals. Follow-up rates include waits for the three tool responses.

| Metric | Fixed control | Fixed v137 | Review control | Review v137 |
| --- | ---: | ---: | ---: | ---: |
| Load, s | 9.030 | 8.883 | 7.413 | 7.461 |
| Tokenization, ms | 25.127 | 23.816 | 96.279 | 94.837 |
| Fresh prefill, s | 117.297 | 116.667 | 155.133 | 153.290 |
| Cold TTFT, s | 118.605 | 117.975 | 156.555 | 154.711 |
| Warm TTFT mean, ms | 10.514 | 10.549 | 1,666.686 | 1,667.567 |
| Warm TTFT worst, ms | 10.549 | 10.745 | 1,741.758 | 1,750.222 |
| Whole process, s | 138.291 | 137.567 | 197.043 | 195.417 |
| Pooled visible tok/s | 317.043 | 316.818 | 193.298 | 193.606 |
| Slowest reply, tok/s | 299.576 | 301.579 | 182.314 | 182.177 |
| Follow-ups with waits, tok/s | — | — | 149.556 | 149.712 |
| Minimum reported free MiB | 753.332 | 751.332 | 877.332 | 877.332 |

Positive savings favor the candidate. Clocks and energy cover the observed prefill polling window. They are sensitive to start order and thermal conditions.

| Pair in execution order | Prefill control → test, s | Saved prefill / TTFT / process, s | Mean SM MHz | Board kJ |
| --- | ---: | ---: | ---: | ---: |
| Review, candidate first | 154.795 → 151.377 | +3.418 / +3.422 / +3.350 | 1,336 → 1,356 | 45.41 → 44.82 |
| Fixed, control first | 117.073 → 116.914 | +0.158 / +0.156 / +0.095 | 1,343 → 1,329 | 34.20 → 33.95 |
| Fixed, candidate first | 117.522 → 116.420 | +1.102 / +1.102 / +1.352 | 1,332 → 1,338 | 34.27 → 33.89 |
| Review, control first | 155.471 → 155.203 | +0.268 / +0.266 / -0.100 | 1,330 → 1,317 | 45.61 → 45.33 |

[Every request](../benchmarks/v137-trials.csv) · [Process records](../benchmarks/v137-attempts.csv) · [Thermal samples](../benchmarks/v137-clocks.csv) · [Power windows](../benchmarks/v137-power.csv) · [Verification widths](../benchmarks/v137-rounds.csv)

All 40 replies matched the input, target IDs, bytes, seeds, task checks and stops. Each review accepted 2,085 of 3,012 proposals with 615 rollbacks, 8,972 expert misses and 445,474 KV misses. The v137 candidate passed both fixed generation gates. One matched control reply missed 300 tok/s. The [clock log](../benchmarks/v137-clock-summary.csv) reports software thermal slowdown in 2,081 of 2,098 prefill samples and hardware thermal slowdown in two, both in the last review. Both larger wins coincided with faster candidate clocks. Keep protections enabled.

**Decision.** Keep both switches available for retesting. Retain v131 as the development control. Fresh prefill and TTFT improved in all four comparisons. Mean process savings were 0.724 s fixed and 1.625 s review. In the reverse review the four request intervals through last token summed to 185.245 s for the control and 184.995 s for the candidate. Time elsewhere in the process grew by 0.349 s, including 0.038 s more loading. That left the whole process 0.100 s slower. The experiment does not establish repeatable process savings or a sustained generation gain. Keep this pair in any replication. Both prefill targets and both agent speed goals remain open. No qualification against v57 or independent tasks is implied.
