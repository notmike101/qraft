# Four value components per thread

[CUDA path](../src/value_quads.cuh) · [Replay](../tests/query_tiles.cu) · [v131 control](VALUE_PAIRS.md) · [Reproduction](../benchmarks/README.md#v132-and-v133-four-value-components)

## v132 replay

The prior [Systems trace](../benchmarks/v131-timeline.csv) put 9.319 exclusive seconds in the attention split. Each v131 block assigns two 128-thread teams to two independent splits. Doubling the number of values per thread could halve the number of probability reads again, at the cost of a longer sequence of dependent loads. Test four 64-thread teams. Each warp scores 32 keys for four query heads in groups of eight and computes softmax for two heads. Preserve the dot products, XOR reductions and position order of all FP32 accumulators. Each team still writes the same 258 floats per head. Split 32 runs the old tail path.

Use all 90 selections from the [previous study](QUERY_LOCALITY.md) and deterministic numeric inputs. Two process seeds, 132 and 133, each cover nine positions and ten sparse layers. Check used partials, skipped entries, fences and final outputs before timing. Time the split and combine together with CUDA events on 12 balanced passes of three repetitions. The median is over 180 matched comparisons. Each comparison uses the ratio of within-case timing medians. None of these timings include other model work.

[All 8,640 event records](../benchmarks/v132-tiles.csv) · [Comparisons by order](../benchmarks/v132-summary.csv) · [Weighted estimates](../benchmarks/v132-estimate.csv) · [Instruction hashes](../benchmarks/v132-instructions.csv) · [Nsight Compute](../benchmarks/v132-compute.csv)

| Value assignment | Median change | Faster cases | Warp instructions, M | Shared load wavefronts, M | Global load / store sectors, M | DRAM read MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v131 paired values | — | — | 275.85 | 17.17 | 86.89 / 4.97 | 638.73 |
| Four adjacent | −5.19% | 180/180 | 258.31 | 8.75 | 110.88 / 9.04 | 662.11 |
| Two pairs spaced 128 components apart | **−5.53%** | **180/180** | 258.24 | 8.74 | 77.32 / 4.97 | 659.97 |
| Four adjacent, unroll four groups | −0.17% | 102/180 | 262.63 | 8.74 | 110.88 / 9.04 | 658.84 |

Counter means cover nine separate split launches per arm. Every arm used 128 registers, with no observed local loads or stores. The two separated pairs keep each warp's stores contiguous despite the 258-float stride. They cut global load sectors by 11% but increased DRAM reads by 3.3%. Mean long-scoreboard stalls increased from 38.03% to 40.93% of active warps. This metric describes dependencies and cannot be subtracted from the critical path.

The v131 control matched both production kernels byte for byte. All candidates matched bitwise, including 34,609,152 used partials and 1,048,576 outputs per case. Compute Sanitizer reported zero errors on the sampled layer at 190,464. Advance the separated pairs. They won by 5.46% with the control first and 5.53% in the reverse order. Multiplying the mean differences per sweep by layout-matched call counts projects **0.520 and 0.548 s** less time in the full review. Even a perfectly repeatable gain of that size would cover under 3% of the remaining prefill gap.

## v133 integration

Add `--quad-values` on top of `--pair-values` for a nine-block x dimension. The first eight blocks each own four splits. Block eight handles the tail. Through 2,051 tokens each block calls the original dense path four times with synchronization. Dispatch at the query level keeps mixed batches valid. Generation and verification retain the previous attention implementation. The change adds no persistent storage.

The [edge tests](../benchmarks/v133-edges.csv) passed 98 cases with four combine modes, including 2,051–2,053 and the last four positions through 262,144. Compute Sanitizer reported zero errors on both boundaries. [All 518 existing kernels](../benchmarks/v133-instructions.csv) retained their SM 86 instructions and the [new production kernel](../benchmarks/v133-probe.csv) matched the boundary test. The [routing and draw files](../benchmarks/v133-checks.csv) matched v131 byte for byte for the full review. All [2,429 target rounds](../benchmarks/v133-targets.csv) matched widths and graph node counts.

### Nsight Systems

| Review measurement | v131 | v133 |
| --- | ---: | ---: |
| Early / middle / late median split, µs | 1,200 / 1,226 / 1,267 | 1,273 / 1,307 / 1,368 |
| Split summed across 7,510 calls, s | 9.320 | 10.006 |
| Split exclusive including concurrent copies, s | 9.319 | 10.005 |
| Split alone, s | 9.230 | 9.909 |
| Exclusive Q8 products, s | 71.845 | 71.100 |
| Exclusive gate and down, s | 40.018 | 39.672 |
| H2D outside kernels, s | 1.006 | 1.007 |
| Three sweeps, s | 150.499 | 149.846 |

[Reference windows](../benchmarks/v133-attention.csv) · [Candidate windows](../benchmarks/v133-periods.csv) · [Kernel counts](../benchmarks/v133-shapes.csv) · [Disjoint intervals](../benchmarks/v133-timeline.csv) · [Sweep and copy totals](../benchmarks/v133-sweeps.csv)

The affected interval regressed by 0.686 s. Unchanged kernels got faster in this capture, including a 0.745 s reduction in Q8. Both traces transferred 22.338 GB H2D and 185.266 GB D2D. The overall sweep time alone would have hidden the regression. The integrated kernel used 181 registers per thread versus 128 in the sparse replay according to `cuobjdump --dump-resource-usage`. With 256 threads and 65,536 registers per SM, that allows only one resident block instead of two. Test the mechanism directly.

### Matched requests

Run eight independent starts of the same binary with v131 settings and the single extra flag on the candidate. Each fixed run has six replies. Each review has four turns, opening with the same 74 files and ending at 199,194 occupied tokens.

| Metric | Fixed control | Fixed v133 | Review control | Review v133 |
| --- | ---: | ---: | ---: | ---: |
| Load, s | 9.054 | 9.194 | 7.380 | 7.339 |
| Tokenization, ms | 24.96 | 27.86 | 97.68 | 99.67 |
| Fresh prefill, s | 117.277 | 116.997 | 154.730 | 154.048 |
| Cold TTFT, s | 118.584 | 118.309 | 156.148 | 155.466 |
| Warm TTFT, ms | 10.53 | 10.53 | 1,668.05 | 1,664.69 |
| Process, s | 138.422 | 138.240 | 196.745 | 195.804 |
| Pooled visible tok/s | 317.021 | 317.356 | 193.292 | 193.489 |
| Slowest reply, tok/s | 301.346 | 300.545 | 182.049 | 182.066 |
| Follow-ups with waits, tok/s | — | — | 149.538 | 149.679 |
| Minimum reported free MiB | 753.33 | 753.33 | 877.33 | 877.33 |

| Pair | Prefill control → candidate, s | Saved prefill / TTFT / process, s | Mean SM MHz control → candidate |
| --- | ---: | ---: | ---: |
| Review, candidate first | 154.676 → 152.492 | +2.185 / +2.189 / +2.345 | 1,339 → 1,370 |
| Fixed, control first | 117.241 → 116.900 | +0.341 / +0.340 / −0.147 | 1,337 → 1,351 |
| Fixed, candidate first | 117.312 → 117.094 | +0.218 / +0.212 / +0.512 | 1,337 → 1,349 |
| Review, control first | 154.785 → 155.605 | −0.820 / −0.825 / −0.462 | 1,339 → 1,336 |

[Every reply](../benchmarks/v133-trials.csv) · [Start order](../benchmarks/v133-attempts.csv) · [Clock windows](../benchmarks/v133-power.csv) · [All samples](../benchmarks/v133-clocks.csv) · [Verification widths](../benchmarks/v133-rounds.csv)

All 40 replies matched IDs, bytes, task results, stop decisions, accepted proposals, rollback counts and expert and KV demand. The candidate ran at higher mean clocks in each prefill win and lower clocks in the loss. Both arms met the fixed generation gates. **Keep v131 as the development control.** The review gain changed sign and one fixed process regressed. Keep the v133 flag off. A small pooled generation difference without a change to verification provides no evidence of a sustained improvement.
