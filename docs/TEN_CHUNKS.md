# Ten chunks per expert window

[Eight-chunk control](EIGHT_CHUNKS.md) · [Schedule and cost model](../tools/window152.py) · [Tile counts](../benchmarks/v152-groups.csv) · [Costs](../benchmarks/v152-cost.csv) · [Reproduction](../benchmarks/README.md#v151-through-v153-routed-product-experiments)

## v152 route replay and capacity

After the [wider Q6_K down test](EIGHT_CHUNKS.md#v151-testing-a-wider-q6_k-down-projection), keep the same gate and down tile shapes and group more positions before dispatch. Ten chunks give each expert 2,560 possible positions per window. Larger groups should reduce small residual grids. The proposal leaves attention and recurrence in their existing order and applies to layers 2–39. The engine keeps its original prefill configuration.

### Storage proposal

Keep the 210 MiB sweep allocation. Reserve 84 MiB for eight extra residual planes and ten FFN inputs. Reserve 6 MiB for ten chunks of input records (5.635 MiB). Moving the records frees the up buffer and low end of the activation buffer after input projection. Keep the mixer coefficients above that region through injection. The down inputs require 43.500 MiB in a 43.660 MiB region, leaving 164 KiB.

The gate panel requires 166 MiB. Propose lending its start to the 2.5 MiB of router logits before staging. The logits must be dead on the same stream before any panel write. With the list, schedule, choices, coefficients and shared gate scalar, the aligned loan is 168.706 MiB. Fixed and review have 169.777 and 182.094 MiB available in the combined attention partials and scores. These byte counts still require live-range checks in an integrated build.

Keep 120 MiB in the sweep pool, 80 permanent planes, a 22-plane input reserve, the 312-chunk cap and the existing future-KV drain rule. At 112 MiB the review would require four sweeps, increasing weight transfers. Use only two multi-chunk sizes to limit graph keys. Prefer as many tens as possible while consuming all even remainders with eights, then run the odd singleton normally.

| Opening | Proposed chunks per sweep | Tens / eights / singles per eligible layer | Weight transfers |
| --- | --- | ---: | ---: |
| Fixed | 312 / 208 / 65 | 52 / 8 / 1 | 36 |
| Review | 312 / 283 / 156 | 67 / 10 / 1 | 45 |

### Measured work and modeled change

Verify the private route fingerprint against v147, then reconstruct every six- and eight-chunk control count against v145. Both review schedules group 750 chunks across 38 layers, totaling 58,368,000 assignments each. The singleton moves from the last sweep to the middle sweep. Count every short tail and preserve the rank of each route. Use per-layer and per-grid v147 elapsed time scaled by active tiles. Exclude list construction, staging and changes to launch, transfer, cache and graph behavior.

| Grid | Control tiles | Ten-chunk plan tiles | Modeled saving, s |
| --- | ---: | ---: | ---: |
| Gate 32 | 1,529,033 | 1,576,377 | −0.496 |
| Gate 16 | 354,885 | 300,564 | +0.341 |
| Gate 8 | 407,465 | 338,311 | +0.283 |
| Gate 4 | 451,851 | 370,515 | +0.247 |
| Down 16 | 3,412,951 | 3,453,318 | −0.170 |
| Down 8 | 407,465 | 338,311 | +0.197 |
| Down 4 | 451,851 | 370,515 | +0.153 |

The seven grids together save an estimated **0.557 s** in this model. This supports testing complete strips. Only independent matched requests can establish an actual prefill improvement.

## v153 testing equal amounts of routed work

[Shared product source](../src/window_products.inl) · [CUDA strip](../tests/group_span.cu) · [Raw timing events](../benchmarks/v153-strip.csv) · [Per-case comparisons](../benchmarks/v153-summary.csv) · [Nsight Compute](../benchmarks/v153-compute.csv)

Each arm reads the same 10,240 positions, as five windows of eight chunks or four of ten. Compare eight layers, five review offsets from 0 to 181,248 and two independent process seeds. Each CUDA event averages three strips. Ten passes per case alternate launch order. Time grouping, lists, staging, gate and up, activation, down and ranked scatter. Model loading, attention, routing decisions, graph setup and sampling are outside these events. Weights and routes come from the frozen review setup. FP32 inputs are synthetic.

The [instruction audit](../benchmarks/v153-instructions.csv) matched all 517 shared kernels to v147 and identified 19 new capacity specializations. All 176 layer, start and seed cases including six constructed distributions per layer and seed matched the 167,772,160 ranked output words per strip and preserved the fences. Compute Sanitizer memcheck reported zero errors on layers 2 and 25. The standalone case uses the proposed panel and activation limits and checks the aligned loan. It reads precomputed choices and cannot test the lifetime of the router logits or the token records.

### Timing

Negative changes favor ten chunks. Compare medians of ten paired passes, or five per order. Observations within a process share weights, hardware and thermal conditions.

| Group | Faster | Median change | Eight first | Ten first |
| --- | ---: | ---: | ---: | ---: |
| All | 80/80 | −1.677% | −1.683% | −1.727% |
| Seed 153 | 40/40 | −1.732% | −1.739% | −1.737% |
| Seed 154 | 40/40 | −1.628% | −1.657% | −1.707% |
| Q4_K gate, Q5_K down | 20/20 | −1.712% | −1.815% | −1.809% |
| Q4_K gate, Q6_K down | 20/20 | −1.682% | −1.692% | −1.736% |
| Q5_K gate, Q6_K down | 40/40 | −1.673% | −1.655% | −1.714% |

The slowest improvement was 0.750% and the largest was 3.445%. Scaling the 38.836 s [v147 routed interval](EIGHT_CHUNKS.md#v147-integration) by the median suggests about 0.65 s if every window benefited equally. The proposed review still uses ten eight-chunk windows per eligible layer. Startup, clock variation, sweep boundaries and singleton placement can offset a gain of this size. Keep the v152 active-tile estimate separate.

### Counter comparison

The two Nsight Compute captures covered 216 launches at position 130,816. Gate includes staging the short inputs, while preparation includes initial staging and grouping. Grid times are sums under profiling. The table counts DRAM bytes read on the GPU separately from logical load requests and PCIe traffic.

| Layer, chunks | Preparation ms | Gate ms | Down ms | Total ms | Warp instructions, billions | DRAM read GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2, eight | 1.781 | 23.276 | 15.080 | 40.136 | 15.309 | 6.401 |
| 2, ten | 1.758 | 22.860 | 14.836 | 39.454 | 15.035 | 5.630 |
| 25, eight | 1.745 | 24.204 | 19.190 | 45.139 | 17.901 | 7.203 |
| 25, ten | 1.771 | 23.701 | 19.009 | 44.480 | 17.601 | 6.258 |

Ten chunks reduced DRAM reads by about 12.0% and 13.1% on the two layers. Global load sectors were close, changing from 8.241 to 8.248 billion and 8.584 to 8.560 billion. Fewer windows can improve cache reuse without reducing all logical activation loads.

### Near-capacity planning

A fixed reservation of 22 input planes leaves 80 permanent residual planes. With 253,952 occupied tokens in a 262,144-token arena, this would split 991 full sweep chunks into 312, 312, 224, 140 and 3. The [host planner](../src/prefill_chunks.h) tries 19 input planes only when it can finish the whole remaining sweep. This frees three residual planes and allows a final 143-chunk sweep. The reservation stays at 22 on both development openings. The caller must derive the parked residual offset and input limit from the same decision. These are [planner tests](../tests/verify.cpp), with no inference on the held-out tasks.

### Decision

Advance ten chunks to opt-in integration testing. Keep v147 as the development control and v57 qualified. Require the original route bytes, target draws, rollback and full output parity. Recheck scratch ownership, the 640 MiB guard, graph counts and transfer amounts on a complete review before new paired starts. No full-request gain is established by these strips.

## v154 integration

[Verifier](../tests/spec150.cu) · [Engine](../src/engine.cuh) · [Reproduction](../benchmarks/README.md#v154-ten-chunk-integration) · [Trace checks](../benchmarks/v154-checks.csv) · [Stages](../benchmarks/v154-stages.csv) · [Exclusive timeline](../benchmarks/v154-timeline.csv)

**Question.** Will fewer short route groups reduce the time to a usable reply once the larger primary grids and changed sweep boundaries are included?

The verifier accepts `--ten-chunks` on top of `--eight-chunks`. The ten-chunk specialization reserves 90 MiB, leaving 120 MiB for the sweep. Eight extra residuals and ten FFN inputs consume 84 MiB. The last 6 MiB holds token records. The engine checks the exact 176,900,608-byte attention loan and bounds the 43.5 MiB activation below the live mixer, with 164 KiB to spare. The router finishes consuming logits before the gate overwrites them on the same stream. One planner decision determines both input capacity and residual offset. The 19-plane fallback near capacity has host coverage only. Both measured contexts used 22 planes. All 543 original [CUDA kernels](../benchmarks/v154-instructions.csv) matched v147 and the 19 additions matched v153.

The first two layers still run singly. The other 38 use 52 tens and eight eights per layer for fixed, 67 tens and ten eights for review, and one single chunk each. Full chunks split 312/208/65 and 312/283/156. The tail and all eight selected ranks remain intact. Fixed captured 33 graphs and review 43 on both arms. The ten-chunk path lost 28 and 30 MiB of free memory respectively at reply boundaries. Its tightest unprofiled margin over the 640 MiB guard was 39.33 MiB.

### Nsight Systems review

All 61,623,680 selected experts and the full draw log matched v147 byte for byte. The [four turns](../benchmarks/v154-profile-turns.csv) had 2,429 rounds, 2,085 accepted proposals of 3,012, 615 rollbacks, zero fallbacks and a minimum 750.76 MiB free. The independent [stage audit](../tools/route154.py) matched every window against its layer, grid shape and duration. Measured seconds below come from separate profiles at different clocks.

| Review cost in seconds | v147 | v154 |
| --- | ---: | ---: |
| Gate 32 and down 16, summed | 30.289 | 31.455 |
| Other five product grids, summed | 7.280 | 6.160 |
| All seven, summed | 37.569 | 37.615 |
| All full routed windows including gaps | 38.836 | 38.889 |
| Exclusive routing including single chunks | 41.741 | 41.900 |
| Exclusive Q8 | 71.339 | 72.767 |
| Three sweep spans | 148.525 | 150.138 |

The v152 model predicted 0.557 s saved. The seven measured grids instead cost 0.046 s more. Unchanged Q8 work slowed by 1.427 s, so the difference between these traces alone cannot isolate the effect. The [sweeps](../benchmarks/v154-sweeps.csv) moved the same 22.338 GB H2D and 185.266 GB D2D. H2D occupied 3.469 s with 0.639 s outside kernels. Copy and kernel totals overlap. Use independent launches for latency.

### v154 matched requests

Eight independent unprofiled starts used the same executable. Each fixed process opened with 150,000 tokens and produced six replies. Each four-turn review started with 192,574 tokens across 74 files and finished at 199,194 occupied. Cold TTFT uses the request timer. Whole process includes model loading and teardown. Streaming pools first-to-last visible intervals. Follow-up rates include waits for the three tool responses.

| Metric | Fixed control | Fixed v154 | Review control | Review v154 |
| --- | ---: | ---: | ---: | ---: |
| Load, s | 9.020 | 8.996 | 7.423 | 7.453 |
| Tokenization, ms | 23.799 | 23.921 | 94.581 | 94.714 |
| Fresh prefill, s | 117.907 | 117.402 | 155.291 | 153.385 |
| Cold TTFT, s | 119.224 | 118.718 | 156.719 | 154.815 |
| Warm TTFT mean, ms | 10.524 | 10.513 | 1,671.754 | 1,663.835 |
| Warm TTFT worst, ms | 10.575 | 10.565 | 1,755.653 | 1,747.357 |
| Whole process, s | 139.074 | 138.542 | 197.370 | 195.168 |
| Pooled visible tok/s | 316.794 | 316.980 | 193.212 | 193.435 |
| Slowest reply, tok/s | 301.547 | 299.148 | 182.444 | 182.388 |
| Follow-ups with waits, tok/s | — | — | 149.323 | 149.660 |
| Minimum reported free MiB | 707.332 | 679.332 | 831.332 | 801.332 |

Positive savings favor the candidate. Clocks and energy cover the observed prefill polling window. They are sensitive to start order and thermal conditions.

| Pair in execution order | Prefill control → test, s | Saved prefill / TTFT / process, s | Mean SM MHz | Board kJ |
| --- | ---: | ---: | ---: | ---: |
| Review, candidate first | 155.190 → 151.983 | +3.207 / +3.204 / +3.552 | 1,319 → 1,349 | 45.09 → 44.67 |
| Fixed, control first | 118.004 → 117.609 | +0.395 / +0.399 / +0.396 | 1,318 → 1,315 | 33.87 → 33.88 |
| Fixed, candidate first | 117.810 → 117.194 | +0.616 / +0.613 / +0.668 | 1,319 → 1,323 | 34.13 → 33.84 |
| Review, control first | 155.392 → 154.788 | +0.604 / +0.604 / +0.851 | 1,319 → 1,319 | 45.25 → 45.05 |

[Every request](../benchmarks/v154-trials.csv) · [Process records](../benchmarks/v154-attempts.csv) · [Thermal samples](../benchmarks/v154-clocks.csv) · [Power windows](../benchmarks/v154-power.csv) · [Verification widths](../benchmarks/v154-rounds.csv)

### Decision after both orders

All 40 replies matched on input, IDs, bytes, seeds and stops. Both review pairs improved time to first token and time through exit. Review prefill averaged 1.906 s faster. The larger gain came from a start running 30.05 MHz faster. Multiplying elapsed time by observed mean clock as a sensitivity test gives +0.165% for that pair and −0.439% for the reverse. The 0.604 s reverse saving at a 0.67 MHz deficit is more representative of what the change might deliver at similar clocks. Eight historical and current v147 starts have sample standard deviations of 0.422 s fixed and 1.119 s review. With two starts per arm these estimates remain uncertain.

Both fixed pairs saved time, averaging 0.505 s of prefill and 0.532 s through exit. Seed 17 reached **299.995494 and 299.148463 tok/s**. Both miss the unrounded 300 floor. The matched control passed 12/12. Neither pair establishes a causal slowdown in generation. Review verification averaged 20.483 s and drafting 2.704 s, compared with 20.512 and 2.707 s for the control. Review expert and KV requests stayed at 18.774 and 3.649 GB. Fixed used 507 rounds with 1,624 of 1,944 accepted and 160 rollbacks.

[Hardware samples](../benchmarks/v154-hardware.csv) recorded peak candidate device use of 23,549 MiB fixed and 23,427 MiB review. The candidate had software thermal slowdown in 1,042 of 1,049 prefill samples, with no hardware thermal or brake flags. No clock or power setting changed.

**Keep v154 opt-in.** Preserve v147 as the development control and v57 as the qualified build. Real agent generation, both prefill targets, individual fixed replies and independent validation remain open. The near-capacity planner test cannot establish actual inference headroom.
