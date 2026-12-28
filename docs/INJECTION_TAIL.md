# Four injection outputs on Ampere

[Magnitude PR 965](https://github.com/magnitudedev/magnitude/pull/965) describes splitting a narrow projection across the prompt positions. Qraft has its own FP32 reduction and a different launch geometry. This independent probe tests the scheduling idea using Qraft's existing packed operands. No external code or weights were copied.

## Where the empty warps are

The [v78 trace](../benchmarks/v78-products.csv) spent 8.606 s on 60,080 down projections of 8,192 inputs to 260 outputs during the full review sweeps. Each warp computes four outputs for eight positions. The current 128-thread block covers sixteen outputs. In the seventeenth block only one warp has valid outputs. The others exit before products. At 256 positions the grid contains 544 blocks with 2,080 useful warps. Reassigning them can remove 24 blocks, or 4.41%. It saves no multiply-adds and block count alone does not predict elapsed time.

[Probe source](../tests/prompt_tail.cuh) · [All 640 samples](../benchmarks/v79-tail.csv) · [Nsight Compute](../benchmarks/v79-compute.csv) · [Offline audit](../tools/tail79.py)

All layouts use the same weight bytes, pack, FP32 products, lane ownership and XOR reduction. Each run compares the outputs including the four injection values and guard areas against the original kernel before starting the event timer. Each measured launch includes packing. The harness rotates four weight addresses and alternates forward and reverse order. Negative changes below mean less time. Each cell compares 80 pairs over four seeds.

| Assignment | 256 median | Faster pairs | 240 median | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| 1. Keep main blocks, split only the tail over positions | −0.917% | 54 | +0.289% | 29 |
| 2. Advance positions before output groups for every warp | +124.777% | 0 | +98.633% | 0 |
| 3. Advance output groups before positions across block boundaries | −1.626% | 54 | +0.090% | 38 |

For layout 3 at 256 positions, the forward median was −2.826% and the reverse median +0.102%. Even extrapolating the pooled median to every full-size product would suggest only about 0.14 s on the review. That estimate ignores the order effect and is not a measured request saving.

## Locality and decision

With 256 positions, layout 2 raised occupancy from 32.18% to 36.88%. Product instructions differed by less than 0.1%, all three comparisons used 96 registers per thread and each product generated 19,701,760 global load sectors. Yet layout 2 raised L2 read sectors from 6.42 million to 16.47 million and long scoreboard stalls from 22.19% to 83.25%. Sampled DRAM reads decreased slightly. That is consistent with losing reuse nearer the SM while adjacent warps visit different activation positions. Layout 3 used 6.09 million L2 read sectors against 6.42 million in its control.

**Reject all three for integration.** The original control stays in the engine. None demonstrated a consistent gain across sizes and both orders. No request-speed or generation claim follows from this test. Use the locality result to screen changes to the more expensive grouped products. Preserve neighboring warps' access to the same activation rows when testing weight reuse.
