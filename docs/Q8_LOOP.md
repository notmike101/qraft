# Where the large Q8 loops wait

[Replay protocol](../benchmarks/README.md#v202-through-v205-q8-loop-replay) · [Source samples](../tools/sites202.py) · [CUDA variants](../tests/carry_q8.cu) · [Analysis](../tools/carry203.py)

## Scope and controls

Three full-width Q8 products accumulated **49.313 s** in [v147](../benchmarks/v147-products.csv) and **49.844 s** in [v192](../benchmarks/v192-products.csv) during prefill of the same 192,574-token review. Those are sums of launch durations from Nsight Systems. Some work overlaps. Cutting 10% across these products would remove about 4.9–5.0 summed seconds before integration costs. Use the complete request to determine the exposed saving.

The [v90 capture](PROJECTION_ISSUE.md#capturing-the-correct-projection) supplies real activations, packed weights and reference outputs from positions 38,400, 116,736 and 181,248. Each panel contains 256 rows. Both control kernels match all 2,704 SM86 instructions of the [v201 executable](../benchmarks/v201-instructions.csv) and [v90 replay](../benchmarks/v90-instructions.csv). These tests replay resident operands. They exclude model load, packing, the router, host transfers and concurrent work.

## v202 instruction samples

Nsight Compute sampled the program counters where a warp waited while its scheduler issued nothing. [Four sites](../benchmarks/v202-hot.csv) near the start of the unrolled loop stood out. At offsets `0x610` and `0x620` two I2F instructions consume signed codes. At `0x630` HADD2 converts a scale and at `0x640` FMUL consumes the first activation and converted scale. A sample locates the consumer. It cannot independently attribute each wait to a specific producer.

| Product (inputs × outputs) | Four sites / long scoreboard | Share | Four sites / all non-issue samples |
| --- | ---: | ---: | ---: |
| DeltaNet input 2,048 × 12,288 | 3,143 / 5,425 | 57.94% | 23.29% |
| Attention query 2,048 × 8,192 | 2,337 / 3,921 | 59.60% | 24.44% |
| Output 4,096 × 2,048 | 2,100 / 3,188 | 65.87% | 32.29% |

Use the fixed 1,024-cycle run above. The first [capture](../benchmarks/v202-captures.csv) used automatic intervals and dropped 464 bytes in one launch. Its corresponding long-scoreboard shares were 59.52%, 61.71% and 66.25%. Keep both [site breakdowns](../benchmarks/v202-sites.csv). Neither denominator measures request time or recoverable cycles.

## Matched replay

Both screens used two independent processes, reversing panel and launch order in the second. Each of 24 passes per panel used one row of a balanced four-arm schedule, with 12 consecutive calls per CUDA event. Every arm occupied every slot six times. Compare medians within a panel and direction. Also split on which arm ran first, leaving 12 events per arm in each half. Repetitions within one process share clocks and cache history.

Each executable checked 17,301,504 FP32 words per arm byte for byte and 64 sentinel words after every output. Compute Sanitizer memcheck returned zero errors for both. The two sets of 36 Nsight Compute launches ran separately from the 3,456 timed events. The weighted estimates below multiply each panel's relative change by the corresponding full-width product duration for its shape and phase in each review trace. Phase starts are 0, 79,872 and 153,088. All included calls have 256 rows. A positive delta means slower. The intervals span both processes and both traces.

## v203 carrying operands across iterations

Try to hide the wait by loading the first code word and pair of packed scale words, the first activation vector, or both during the previous iteration's last 128-feature group. Guard the last iteration. Keep the lane map, rounded products, accumulation order and final scatter unchanged.

| Arm | Median registers | Issue active | Long scoreboard | Per-panel time change | Weighted change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 control | 167 | 81.27% | 6.13% | — | — |
| 1 code and scales | 168 | 77.62% | 8.44% | +3.90 to +5.84% | +2.49 to +2.68 s |
| 2 activation | 162 | 80.12% | 7.34% | +0.96 to +2.74% | +0.71 to +0.84 s |
| 3 both | 168 | 76.32% | 5.45% | +5.58 to +7.67% | +3.35 to +3.47 s |

All 54 comparisons lost. Even the smallest order-split weighted penalty was 0.606 s. The [counter medians](../benchmarks/v203-compute.csv) are across nine launches per arm. Long scoreboard here measures stalls per active warp, a different population from the v202 samples. Arm 3 reduced that metric and executed 0.08% fewer instructions by median, yet dispatch stalls rose from 13.36% to 17.54% and issue activity fell. No local load or store sectors appeared. Reject all three variants.

[Events](../benchmarks/v203-events.csv) · [Paired comparisons](../benchmarks/v203-summary.csv) · [Weighting](../benchmarks/v203-weighted.csv) · [Instruction fingerprints](../benchmarks/v203-instructions.csv)

## v204 longer loops

Can fewer loop entries save time without manually carrying values? Unlike [v167](SIGNED_PROMPT.md#v167-loop-unrolling), this varies the unroll factor of the original `zippedPrompt` kernel with its original signed byte conversion. The grid, weights, 128 threads per block and output tile stay fixed. The block count here is the compiler's minimum blocks per SM launch bound.

| Arm | Groups / blocks | Registers | Issue active | Long scoreboard | Time change | Weighted change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 4 / 3 | 167 | 81.28% | 6.10% | — | — |
| 1 | 8 / 3 | 167 | 80.43% | 4.80% | −4.78 to +5.63% | −0.30 to +1.02 s |
| 2 | 16 / 3 | 162 | 47.91% | 4.22% | +56.41 to +70.68% | +30.54 to +32.18 s |
| 3 | 8 / 4 | 128 | 80.76% | 8.92% | −5.67 to +6.90% | −0.84 to +0.17 s |

Arm 2 executed 1.21% fewer instructions by median but the static kernel grew from 2,704 to 9,656 or 9,720 instructions. Nsight Compute attributed 515,074 of 622,986 non-issue samples to `no_instructions`, up from 660 of 30,160. This is consistent with an instruction supply problem. The sample alone cannot isolate an instruction-cache miss. Reject this variant. Arm 1 lost 13 of 18 comparisons and all six output projections. Arm 3 raised median occupancy from 24.52% to 32.79%. Both eight-group variants changed sign across processes. Retest arm 3 separately because it won 10 of 18 comparisons and its weighted estimates depended heavily on which launch came first.

[Events](../benchmarks/v204-events.csv) · [Paired comparisons](../benchmarks/v204-summary.csv) · [Weighting](../benchmarks/v204-weighted.csv) · [Counters](../benchmarks/v204-compute.csv) · [Instruction fingerprints](../benchmarks/v204-instructions.csv)

## v205 isolated eight-group comparison

The sixteen-group kernel took substantially longer than the others, making the launch that preceded a measurement a potential confounder. The separate [two-arm build](../tests/span_q8.cu) keeps only control and v204 arm 3. Both match their recorded SM86 instructions. The rebuilt v203 target also matches all eight original kernels after adding the separate v204 build option. Memcheck again reported zero errors.

Each of four independent processes warms up for one pass, then runs 24 timed passes over all nine panels. Odd seeds reverse the panels. Even arm IDs are control, odd IDs are candidate. The schedule alternates ABBA and BAAB so both sides have the same mean slot. Each event covers 12 calls. Within a quartet compare the two means, then take the median percentage change over quartets. The [3,456 events](../benchmarks/v205-events.csv) include SM clock samples at both endpoints. The [summary](../benchmarks/v205-summary.csv) and [trace weighting](../benchmarks/v205-weighted.csv) retain both orders. Clock samples can miss transitions within an event. No clock correction or outlier removal was applied.

| Process | DeltaNet median | Query median | Output median | v147 estimate | v192 estimate |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 forward | +0.083% | +0.507% | +1.358% | +0.274 s | +0.279 s |
| 1 reverse | +0.062% | +0.385% | +1.391% | +0.251 s | +0.255 s |
| 2 forward | −0.050% | +0.482% | +1.306% | +0.261 s | +0.267 s |
| 3 reverse | +0.044% | +0.408% | +1.373% | +0.232 s | +0.237 s |

The shape columns are medians over the three panel changes. Weighting uses all nine panel changes independently. Before-event clocks ranged from 1,200 to 1,560 MHz. The candidate lost all 12 query and 12 output comparisons and won only 4 of 12 DeltaNet comparisons. The control-first estimates range from +0.178 to +0.281 s and the candidate-first estimates from +0.222 to +0.379 s. Reject the variant. Higher occupancy did not increase useful throughput.

These experiments did not change the engine. There is no new cold prefill, TTFT, generation, PCIe or full-session measurement. Keep the [v201 live results](LIVE_PHASE.md) separate. Retain v147 as development control and v57 as qualified fallback. No release.
