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
