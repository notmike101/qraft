# Four-key scoring for fresh prefill

**Decision.** Keep `--quad-index` opt-in. The [eight matched starts](#v99-paired-requests) saved 0.596 s on average at 150K. Review prefill improved in one order and regressed in the other. Scoring plus selection saved 0.486 summed seconds in the separate Nsight trace. Keep v57 qualified and v89 settings as the experimental control.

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

## v99 paired requests

[Unprofiled replies](../benchmarks/v99-trials.csv) · [Process order](../benchmarks/v99-attempts.csv) · [Run settings](../benchmarks/v99-settings.csv) · [Clock and power windows](../benchmarks/v99-power.csv) · [Host and device samples](../benchmarks/v99-hardware.csv)

Both sides used the same executable. The candidate enabled only `--quad-index`. Each row represents two independent starts. Fresh prefill and cold TTFT cover the empty opening, with load and tokenization reported separately. Warm TTFT is the mean across five fixed prefix hits or three agent follow-ups per start. Full time includes process startup, every reply and shutdown. Streaming pools the intervals between first and last visible tokens within each reply.

| Workload | Load s | Tokenize ms | Fresh prefill s | Cold TTFT s | Warm TTFT ms | Full s | Stream tok/s | Worst reply tok/s | Follow-ups incl. waits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed, control | 8.880 | 25.51 | 120.900 | 122.207 | 10.53 | 141.824 | 318.627 | 302.400 | |
| Fixed, four keys | 8.909 | 24.76 | 120.304 | 121.615 | 10.51 | 141.205 | 318.725 | 300.461 | |
| Review, control | 7.426 | 110.22 | 161.181 | 162.600 | 1,667.53 | 203.117 | 193.512 | 182.550 | 149.641 |
| Review, four keys | 7.640 | 97.66 | 159.330 | 160.786 | 1,663.18 | 201.497 | 193.282 | 182.360 | 149.605 |

All 40 replies matched the reference inputs, IDs, rendered answers, stopping points and recorded task outcomes. All 12 fixed replies per arm cleared 300 tok/s. Both arms reached 318.6 tok/s or better pooled on fixed. The scorer does not change decode. No decoding improvement can be attributed to it.

| Order | Control / test prefill s | Saved prefill s | Saved TTFT s | Saved full s |
| --- | ---: | ---: | ---: | ---: |
| Review, candidate first | 162.907 / 158.995 | 3.912 | 3.837 | 3.688 |
| Fixed, control first | 121.234 / 120.506 | 0.728 | 0.724 | 0.802 |
| Fixed, candidate first | 120.566 / 120.102 | 0.464 | 0.460 | 0.436 |
| Review, control first | 159.456 / 159.665 | −0.209 | −0.210 | −0.447 |

The first candidate review overlapped a CPU hash check of the original model and dependency files during prefill. This was the first run with the new launcher. Its CUDA module list was collected directly from the live PID. The launcher now hashes before inference and captures the five loaded CUDA libraries on each run. Both artifacts passed validation. Preserve that first pair as a timing caveat. The two review controls differed by 3.451 s. The later pair with no hashing showed no gain. The mean 1.851 s saving is not a reliable effect estimate.

**Resource checks.** The minimum reported free VRAM at reply boundaries for the candidate was 741.65 MiB fixed and 761.29 MiB on review. The 640 MiB guard stayed enabled. The first candidate also showed a transient device-wide free reading of 565 MiB during generation. The largest sampled device use was 24,067 MiB on the first review control. CUDA reply checks, device-wide samples, dedicated allocations and shared mappings describe different quantities. No run failed the reply check. Minimum available host RAM exceeded 65 GiB. PCIe negotiated Gen3 ×8. [Prefill telemetry](../benchmarks/v99-clock-summary.csv) reported software thermal slowdown in 2,157 of 2,170 samples. The control with the slowest opening reached a sampled low of 900 MHz. Clocks and system conditions limit the precision of small timing comparisons.

**Agent cost.** Each review had 4,515 visible tokens, 2,429 rounds, 2,085 accepts from 3,012 proposals, 615 rollbacks, 18.774 GB of expert requests and 3.649 GB of KV requests. The fixed and agent workloads committed 4.19 and 1.86 visible intervals per round respectively. The slowest warm TTFT on the candidate was 1,742.59 ms. [Widths one and two](../benchmarks/v99-verification.csv) still consumed 13.106 s of exclusive target time in the diagnostic, versus a total streaming budget of 15.037 s.

### Nsight Systems audit

A separate four-turn candidate trace reproduced [all 61,623,680 route bytes and 879,547 bytes of draws](../benchmarks/v99-checks.csv) against v89. It used the four-key grid for all 7,510 scorer launches in the three complete prefill sweeps. [The split timeline](../benchmarks/v99-timeline.csv) compares that trace with the earlier v89 trace. Wall time here counts intervals with exactly one kernel active. The last column further excludes simultaneous copies.

| Scoring plus selection | Summed s | Exclusive kernel s | Exclusive without copies s |
| --- | ---: | ---: | ---: |
| v89 | 6.683 | 6.682 | 6.603 |
| v99 | 6.197 | 6.196 | 6.123 |

Scoring fell from 5.184 to 4.695 summed seconds while selection moved from 1.499 to 1.502. Q8 rose from 71.216 to 72.187 summed seconds. The three profiled sweeps took 158.362 s on v99 versus 157.045 s in v89. The profiled processes ran on separate occasions. Use them to identify work and overlap, and use the unprofiled pairs for the decision.

Both traces transferred 22.338 GB host to device during sweeps. On v99, 2.460 of 3.467 copy seconds overlapped kernels. About 1.007 s remained outside GPU kernel time, including first uploads and transitions. This is far short of the 24.33 s review gap even if fully hidden. See [sweep intervals](../benchmarks/v99-sweeps.csv) and [launch shapes](../benchmarks/v99-shapes.csv).

**Decision.** Retain the flag for future combinations and keep it off by default. The fixed prefill improvement repeated and the review result did not. Keep v89 settings as the engineering control. No new near-capacity or unseen-workload qualification is claimed.
