# Four-key scoring for fresh prefill

**Decision.** Test `--quad-index` in the [paired request sequence](../benchmarks/README.md#v97-through-v99-projection-and-index-reuse). Keep v57 qualified and v89 as the experimental control. The new scorer cut median time for scoring plus selection by **8.98%** in replay. Scaling the measured differences to v89 sweep counts suggests about **0.55 s** on the review. The measured review gap is **25.16 s**. No new request timing or generation rate follows from this result.

## Two ways to reuse data

The [v89 Systems trace](../benchmarks/v92-exposure.csv) attributed 49.09 s of exclusive kernel time to three large Q8 projections. Scoring and selection together took about 6.68 s. The earlier [attention tile study](QUERY_LOCALITY.md) had already ruled out rearranging selected reads. Here we tested whether sharing weights or keys across more positions reduced work per output while preserving FP32 evaluation order.

Both experiments used two independent processes, nine samples, four arms per sample, a warm-up and 24 measured passes. A [balanced order](../tests/balanced_order.cuh) gave every arm six visits to each slot. The second process reversed sample traversal. Reported changes are ratios of candidate and control medians within each process and sample, then the median across 18 comparisons. Negative means less time. The order columns use the 12 passes in each relative order. These comparisons share inputs and do not represent 18 independent requests. Raw event durations include all observations and endpoint SM clocks. Profiling and memory checks used separate processes.

## v97 projected 32 positions per warp

The [three variants](../tests/span_q8.cu) reused each weight across twice as many positions as the 16-position control. All used the [same nine packed inputs](../benchmarks/v90-compute.csv), spanning the GDN, output and sparse query projections. Each event measured 12 repeats of the product only. All 17,301,504 FP32 words per arm matched the captured reference bit for bit, and the output fences and Compute Sanitizer memcheck passed.

| Arm | Outputs × positions | Unroll / minimum blocks | Registers | Median time change | Control first | Candidate first |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 0 | 4 × 16 | 4 / 3 | 167 | Reference | | |
| 1 | 2 × 32 | 4 / 3 | 167 | +32.61% | +33.03% | +31.85% |
| 2 | 2 × 32 | 2 / 2 | 222 | +31.05% | +30.70% | +30.77% |
| 3 | 4 × 32 | 2 / 2 | 255 | +12.39% | +12.99% | +11.35% |

[Compute counters](../benchmarks/v97-compute.csv) explain why reducing instructions was insufficient. Arm 1 incurred local loads and stores, with median long scoreboard stalls rising from 5.68% to 53.77%. The other arms avoided local traffic but occupancy fell from about 24.5% to 16.5%. Arm 3 saved about 4.7% of instructions while FMA pipeline activity fell from 71.12% to 63.36%. All 54 [sample comparisons](../benchmarks/v97-summary.csv) regressed. Retire these widths.

## v98 tested keys and queries independently

A [synthetic profile](../benchmarks/v97-index.csv) at 190,464 positions showed 49,857,016 global load sectors (1.60 GB requested) and 41.71 MB of DRAM reads for the production arm. These are distinct counters. They neither measure PCIe nor give a direct cache hit rate. The fresh probe matched the 584-instruction v89 scorer. An older local probe had 592 instructions and was excluded.

The [capture](../tests/capture_selection.cuh) recorded actual queries, keys, scores and selected IDs at 38,400, 116,736 and 190,464 positions in layers 3, 19 and 39. The instrumented 74-file review matched all four [turns](../benchmarks/v98-turns.csv), including 4,515 visible tokens, answer bytes, EOS decisions and rollback counts. The [route and draw files](../benchmarks/v98-checks.csv) matched v89 byte for byte. The minimum reported free VRAM at reply boundaries was 762.07 MiB. Capture synchronizes and copies to the host, so exclude its timing.

The [replay](../tests/score_strip.cu) checked **66,428,352 scores and 1,179,648 IDs per arm** plus untouched padding and fences. It included separate zero-score ties at 1,920 and 261,888 starting positions, testing the dense boundary and a full 65,536-entry stride. Memcheck reported zero errors. Each timed event covered eight repetitions of the scorer followed by the unchanged exact selector. All variants used 16-lane groups, stripe 1 and 128 threads per block for scoring.

| Arm | Keys × queries | Registers | Median time change | Control first | Candidate first | Faster comparisons |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 2 × 2 | 119 | Reference | | | |
| 1 | 1 × 4 | 168 | +14.14% | +14.34% | +14.17% | 0/18 |
| 2 | 2 × 4 | 211 | +0.57% | +0.64% | +0.61% | 8/18 |
| 3 | 4 × 2 | 128 | −8.98% | −9.12% | −8.81% | 18/18 |

Arm 2 nearly halved global load sectors but lost occupancy. Arm 3 reduced median scorer instructions from 266.0 to 246.4 million while retaining 31.6% occupancy. Median issue activity rose from 70.77% to 73.97%. At 190,464 positions in layer 39, scorer store sectors fell from 3,049,552 to 1,524,840. The selector still read about 272 MB from DRAM. See [per-kernel counters](../benchmarks/v98-compute.csv) and [timing ranges](../benchmarks/v98-summary.csv).

The [estimate](../benchmarks/v98-estimate.csv) scales the mean of the three layer deltas per sweep by 10 attention layers and 312, 288 or 151 chunks. It predicts 551 and 560 ms saved in the two traversals. This assumes one position represents a whole sweep, including the early dense region. Clock, overlap, launch costs and other cache users can easily change that small difference.

## v99 request candidate

Only the optional 256-position prefill branch changes. It keeps two queries and processes four keys per lane group. It uses the existing [indexPanel](../src/index_panel.cuh) implementation, original scratch buffers, exact selector and existing stream. Narrow decoding, tails and controls keep their original dispatch. Disable the flag to return to v89 settings. Check the [instruction comparison](../benchmarks/v99-instructions.csv) before running.

Compare both complete openings in both orders with the same executable. Require exact routes, draws, selected IDs, output IDs, answers, stops, recurrent rollback and the resource guards. Report prefill, first token, full process time, all fixed replies, review and follow-ups. Use a separate Systems capture to confirm dispatch counts and measure exposed scorer savings. If the wall-clock change is indistinguishable from drift, keep the flag experimental. Do not spend the remaining budget on a sequence of subsecond scorer changes while the large products dominate.
