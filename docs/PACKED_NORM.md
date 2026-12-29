# Keeping normalized residuals packed through the mixer

[Reproduction](../benchmarks/README.md#v86-through-v89-down-projections-and-residual-mixing) · [v85 control](QUAD_ROUTES.md) · [Previous experiment](FORMAT_DOWN.md)

Every complete prefill chunk calls the residual mixer twice per block, 80 times in total. On the frozen review, the [v85 trace](../benchmarks/v85-shapes.csv) recorded 60,080 calls over the three layer sweeps. Normalization cost 1.61 summed seconds, the large layout conversion 1.26 s and the final weighted sum 1.43 s. Producing the normalized array directly in the layout consumed by the down projection could eliminate one full read and write. The risk was that reading that layout again during the weighted sum would give the savings back.

## v88 complete mixer probe

The [CUDA probe](../tests/packed_norm.cu) rotates through real attention weights from blocks 0 and 26 and feed-forward weights from 13 and 39. Inputs include zero and tiny branches. The control launches normalization, packing, down projection, activation, packing, up projection and mixing. All seven [instruction fingerprints](../benchmarks/v88-instructions.csv) matched v85. Each arm checks every normalized FP32 word in logical order, all 260 intermediate values per position including the four injection values, the gate and mixed output, plus buffer fences. Compute Sanitizer reported zero errors.

[Four processes](../benchmarks/v88-norm.csv) ran 20 passes per batch size with eight mixer calls per timing. Each [comparison](../benchmarks/v88-summary.csv) pairs the median of ten timings by process, batch and order. Negative percentages mean less time. All arms won all eight pairs per batch size.

| Arm | Change from control | 256 positions | 240 positions |
| ---: | --- | ---: | ---: |
| 1 | Normalize four positions together and write both layouts | −5.299% | −5.032% |
| 2 | Write only packed values and read them directly in the weighted sum | −7.718% | −8.430% |
| 3 | Also pack the first 256 activated values during activation | −8.160% | −9.000% |

[Nsight Compute](../benchmarks/v88-compute.csv) recorded 24 launches at 256 positions. Summing the kernels in a single mixer gave 303.072 μs for the control and 280.416 μs for arm 3. The final weighted sum alone regressed from 23.584 to 26.656 μs. The complete operation reduced global store sectors from 1,148,160 to 886,016, DRAM reads from 61.91 to 51.98 MB and writes from 19.41 to 12.43 MB. Neither path showed local loads.

## v89 integration

The [shared implementation](../src/packed_norm.cuh) retains the original eight terms per thread, warp reductions, branch order, Q8 kernels and injection values. Normalization writes directly to the existing normalized buffer. Only the small packed activation uses routed scratch. Neither buffer grows. The [engine](../src/engine.cuh) restricts this to fresh grouped residual mixers at 256 and 240 positions. Other shapes and decode keep their previous dispatch. Enable `--pack-norm` with `--residual-q8` and folding off. Both arms keep v85 placement and wider gates. Leave `--q6-blocks` off.

[All 494 prior CUDA kernels](../benchmarks/v89-instructions.csv) matched v87. The three new ones matched the selected arm. The rebuilt standalone probe also passed memcheck.

### Nsight Systems on the real review

The [three sweeps](../benchmarks/v89-sweeps.csv) cover 312, 288 and 151 full chunks. The remaining 318 opening tokens are outside these sweep windows. [Matching demangled signatures](../tools/session89.py) identified 80 complete mixers per chunk. Five launches instead of seven removed exactly 120,160 launches. The sweep kernel count fell from 947,771 to 827,611. [Route IDs and speculative draws](../benchmarks/v89-checks.csv) matched byte for byte.

| Mixer timing, seconds | Archived v85 | v89 |
| --- | ---: | ---: |
| Summed kernels | 21.628 | 19.979 |
| Only active kernel, including copy overlap | 21.600 | 19.956 |
| Only active kernel, excluding copies | 21.222 | 19.598 |
| Of the exclusive kernel intervals, time overlapping H2D | 0.379 | 0.358 |
| Exclusive, early / middle / late sweep | 8.906 / 8.327 / 4.367 | 8.239 / 7.678 / 4.038 |

The [mixer partition](../benchmarks/v89-mixer.csv) and the [whole-engine partition](../benchmarks/v89-timeline.csv) are two views of the same trace. The Q8 products appear in both. The entire sweep duration fell from 160.818 to 157.045 s. Unchanged routed kernels also improved by 0.64 s, so attributing the full 3.77 s to the mixer would overstate the benefit. The copy volume was unchanged at 22.338 GB H2D and 183.052 GB D2D. H2D outside kernels took 1.002 s versus 1.007 s. No expert pruning or speculative prefetch was added.

The largest [remaining product](../benchmarks/v89-products.csv) is still 2,048 × 12,288 at 29.44 summed seconds. The [narrow verification rounds](../benchmarks/v89-verification.csv) still cost 13.15 exclusive kernel seconds at widths one and two alone, including 0.98 s in `jointPanel` and 0.92 s in `narrowInput`. The prefill change does not address that generation bottleneck.

## Independent fresh starts

All [eight processes and 40 replies](../benchmarks/v89-trials.csv) used the same executable without profiling. These are the runs in launch order. Each process starts from an empty prompt state. The fixed process saves the first prefill and restores the host checkpoint for the remaining five seeds. The review advances through four turns. Load includes the target loader. Cold TTFT starts after initialization. Wall includes startup and all replies. The phases overlap.

| Process | Model s | Load s | Tokenize ms | Prefill s | TTFT s | Wall s | Pooled tok/s | Minimum tok/s | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| agent89-cache-norm89 | 6.188 | 7.669 | 105.982 | 158.796 | 160.227 | 201.232 | 193.416 | 182.37 | 149.634 |
| agent85-cache-keep89 | 6.172 | 7.652 | 102.248 | 161.333 | 162.759 | 203.611 | 192.799 | 182.00 | 149.119 |
| v89-keep89 | 6.386 | 9.252 | 25.568 | 122.969 | 124.283 | 144.471 | 315.853 | 301.07 | — |
| v89-norm89 | 6.143 | 8.998 | 26.622 | 121.699 | 123.016 | 142.976 | 316.322 | 302.59 | — |
| v89-norm89b | 6.285 | 9.150 | 26.000 | 121.770 | 123.084 | 143.033 | 314.609 | 296.90 | — |
| v89-keep89b | 6.240 | 9.093 | 25.992 | 122.670 | 123.988 | 143.966 | 316.470 | 299.56 | — |
| agent85-cache-keep89b | 5.890 | 7.367 | 101.334 | 161.773 | 163.199 | 204.024 | 192.606 | 181.54 | 149.077 |
| agent89-cache-norm89b | 5.894 | 7.361 | 100.638 | 161.530 | 162.955 | 203.574 | 192.645 | 181.56 | 148.911 |

| Workload | Mean prefill s | Paired savings s | Mean cold TTFT s | Mean process s | Paired process savings s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 150K | 122.820 → 121.734 | 1.271, 0.900 | 124.135 → 123.050 | 144.219 → 143.005 | 1.495, 0.933 |
| 74-file review | 161.553 → 160.163 | 2.536, 0.243 | 162.979 → 161.591 | 203.818 → 202.403 | 2.379, 0.451 |

The direction repeated, but two pairs do not establish a stable effect size. [Mean SM clocks](../benchmarks/v89-power.csv) in the review differed by +0.71% in the first pair and −0.96% in the second. The sampled clock integral fell in all four comparisons. [Software thermal slowdown](../benchmarks/v89-clock-summary.csv) appeared in 2,160 of 2,177 prefill samples, versus five idle indications. Mean sampled GPU utilization exceeded 99.7% for each prefill. The [hardware samples](../benchmarks/v89-hardware.csv) show peak device usage up to 23,614 MiB, at least 66.88 GiB host memory available during prefill and sampled PCIe receive rates up to 11,549,267 KiB/s. These rates do not measure cumulative bytes. At reply boundaries the control and candidate minima were 683.92 and 691.92 MiB fixed, 809.92 and 821.92 MiB review. The 640 MiB guard remains active.

## Streaming and decision

- Fixed generation pooled 316.161 → 315.463 tok/s. The median reply fell from 313.38 to 311.40. Each arm had one miss on seed 17 (299.56 → 296.90). The slowest 64-token window was 222.07 → 222.18 tok/s.
- Review generation pooled 192.703 → 193.029 tok/s. Follow-ups including waits reached 149.098 → 149.272 tok/s. Median and worst follow-up TTFT increased from 1.729 / 1.750 to 1.735 / 1.759 s. The worst 64-token window was 121.47 → 121.36 tok/s. Follow-up throughput fell in the reverse pair. No consistent generation improvement is established.
- All IDs, bytes, stops and task outcomes matched. The frozen review covers 192,574 to 199,194 tokens. Each run accepted 2,085 of 3,012 proposals in 2,429 rounds with 615 rollbacks. The same 8,972 expert and 445,474 KV misses required 18.774 and 3.649 GB respectively. Candidate verification averaged 20.516 s, draft 2.707 s, sampling 72 ms and rollback 11 ms. Verification alone exceeds the 15.037 s streaming budget.

**Retain v89 for prefill experiments only.** Preserve v85 as the switch-off control, v57 as the qualification reference and v4-slim as fallback. Replay agreement does not establish correctness on new tasks. Keep the independent histories and near-capacity suite separate until a candidate passes the initial gates.
