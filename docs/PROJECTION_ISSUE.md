# Measuring the issue limit of the large Q8 products

[Replay instructions](../benchmarks/README.md#v90-and-v91-projection-replay-and-shared-gate-inputs) · [Systems windows](../benchmarks/v90-systems.csv) · [Compute counters](../benchmarks/v90-compute.csv) · [Issue budget](../benchmarks/v90-budget.csv)

The v89 review spent 49.10 summed kernel seconds in three large Q8 shapes. Can we save several seconds by scheduling independent FMUL and FFMA instructions differently? The [instruction census](FORMAT_DOWN.md#can-large-q8-products-share-scale-work) showed how much arithmetic the kernels execute. We needed to measure how often a warp actually waits for that arithmetic.

## Capturing the correct projection

Grid dimensions alone mix unrelated products. The 4 × 16 × 128 grid includes both the 256-column residual up product and the 2,048-column attention query. The 4 × 16 × 32 grid also includes a shorter reduction. The old [grid-only median](../benchmarks/v89-periods.csv) of 132 μs early in prefill for the former grid cannot represent query latency. Filtering by input width, specialization and grid gives **865 μs** for the query. The [new analysis](../tools/issue90.py) checks the ordered layer and chunk sequence against all 60,080 corresponding grid launches in v89.

An attempt to profile the full process with an invocation skip spent over 200 s before reaching even the first selected grid. The GPU showed zero utilization in six consecutive samples while profiler traffic continued. We stopped that diagnostic. It supplies no timing or counter result.

The [capture target](../tests/capture_q8.cuh) runs the complete frozen four-turn session. It executes five chosen windows directly on the same stream, outside graph capture, to write private copies of the packed weights, activations and expected output. The rest of prefill keeps its normal graph dispatch. The [route and draw files](../benchmarks/v90-checks.csv) matched v89 byte for byte. All four generated ID sequences and rendered replies matched the v89 reference. The [turn counts](../benchmarks/v90-turns.csv) and stop conditions matched and free VRAM remained at least 815.92 MiB at reply boundaries. The diagnostic includes synchronization and disk writes. Exclude its timings from benchmark results.

The [standalone replay](../tests/replay_q8.cu) checks **17,301,504 FP32 words** and buffer fences against those actual outputs. Compute Sanitizer found no memory errors. Both [compiled Q8 kernels](../benchmarks/v90-instructions.csv) matched the v89 machine code in both executables. The nine dynamic instruction counts agreed with the earlier disassembly. No precision, operand order or route changes were required.

## What the counters show

| Projection | Median time early / middle / late in v89, μs | Replay issue active | Fixed-latency wait | Long scoreboard | FMA pipe active | Global load / L2 read sectors, millions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GDN 2,048 × 12,288 | 1,243 / 1,307 / 1,321 | 81.60% | 4.36% | 5.06% | 71.27% | 217.06 / 63.61 |
| Query 2,048 × 8,192 | 865 / 865 / 883 | 81.42% | 4.35% | 5.46% | 71.09% | 144.70 / 42.29 |
| Output 4,096 × 2,048 | 418 / 435 / 440 | 80.39% | 4.28% | 7.17% | 71.08% | 72.35 / 20.63 |

The time column is from Nsight Systems in the original v89 profile, within five seconds either side of each selected launch. Samples correspond to tokens 38,400, 116,736 and 181,248 in the layer-major sweeps. Counter columns show medians across the three replays of each shape. Replay clocks ranged from 1,682 to 1,767 MHz. Running one product at a time changes clocks and cache state. The replay cannot measure end-to-end latency. Local load and store sectors were zero. The warp stall percentages use active warps as their denominator and cannot be added up as critical-path time.

## Optimistic budget at sustained clocks

For the same instruction stream, divide executed warp instructions by four issue slots per SM per clock, 82 SMs and the observed clock rate. This assumes every slot can always issue. Using [the two unprofiled v89 review starts](../benchmarks/v89-thermal.csv), the early, middle and late median clocks were 1,402.5, 1,353.75 and 1,342.5 MHz. Applying each rate separately to **all** three shapes over the entire review gives 38.98, 40.38 and 40.72 s. These are idealized scenarios. They exclude unavailable instruction pipelines, stalls and transitions, and the clocks come from separate runs.

Even eliminating all unused issue slots at the middle rate leaves roughly 40 of the 49 summed seconds. Reducing a single class of dependency stalls recovers much less. We therefore deferred simple instruction reordering. A future large Q8 change should demonstrate fewer executed instructions at identical rounded products and reductions. The next test targets [the routed gate](SHARED_GATE.md), where weight and activation dependencies were more frequent.

## v156 exact scale reuse

[Aligned groups](../benchmarks/v156-scales.csv) · [Permutation results](../benchmarks/v157-permutation.csv) · [Reproduction](../benchmarks/README.md#v155-through-v157-offline-experiments)

Each group of 32 input columns has one FP16 scale per output row. Identical scale bits permit reuse of the rounded FP32 activation × scale vector across rows, with a separate integer code and accumulator for each row. Count exact matches in the nine hashed early, middle and late v90 samples. Hold reduction order fixed. Use the [v154 product times](../benchmarks/v154-products.csv) of each corresponding sweep as weights. These three shapes took 50.302 summed seconds.

| Aligned output rows | Duplicate scales across samples | Instruction-proportional opportunity, s |
| ---: | ---: | ---: |
| 4 | 0.65–0.91% | 0.170 |
| 16 | 3.13–4.33% | 0.826 |
| 64 | 12.09–15.99% | 3.120 |
| 256 | 36.71–44.13% | 8.853 |
| All | 81.83–96.41% | 19.648 |

Each duplicate saves at most 256 warp multiplies per 256-position launch. Divide by the corresponding v90 Nsight Compute instruction count and multiply by v154 elapsed time. The sensitivity assumes zero overhead, equal instruction prices and one representative layer per phase. It does not predict a measured speedup. Materializing every distinct scaled FP32 vector across all 256 positions would require 799–1,489 MiB per sampled projection, before indexing or addressing. Only four rows currently share registers in a warp.

## v157 static row permutation

The [greedy test](../tools/permutation157.py) starts each group with the first unassigned row and adds the row sharing the most scales already present at matching column groups. It uses weights alone and fixes that grouping across the entire reduction. Every permutation inverted exactly. This checks the layout, with no engine dispatch or changed arithmetic.

Reused scale fractions rose to 5.51–5.74% for GDN, 5.37–5.49% for query and 3.11–3.35% for output. Even with free selection that prices at 1.050 s across the three shapes. Charging one instruction to decide reuse per additional row and 16 positions leaves 0.056 s. Output alone goes negative in all three phases. That excludes metadata, scatter, register pressure and packing. Reject the proposed dynamic selection in a four-row warp. A larger sharing scheme needs its own accounting of movement and synchronization before implementation.

## v159 accounting for 64-row reuse

[Tile counts](../benchmarks/v159-sharing.csv) · [Estimator and boundary cases](../tools/sharing159.py)

The v156 estimate assumed free exchange of rounded FP32 products across the 64 rows. Keep four outputs per warp and use 16 warps per block. At the [measured 167 registers per thread](../benchmarks/v90-compute.csv), 512 threads would require 85,504 registers before allocation granularity. A block with a 65,536-register limit would have to use at most 128 registers per thread. Model eight adjacent positions instead of 16. Whether a compiled kernel would meet that bound is unknown.

For each group of 32 columns, the first warp with a given scale produces its scaled vector. Count same-warp duplication as free. Store each vector shared by multiple warps once, and load it once for each additional warp. Each shared vector contains 32 lanes × eight floats, so the model charges two 128-bit instructions per thread for each load or store. The maximum shared allocation observed was 15–18 KiB per tile. The general bound is 32 KiB. At least 99.97% of the sampled tile groups needed sharing. Charge two barriers each, one for publication and one before overwriting shared memory.

| Cumulative cost assumption | Instruction-proportional saving over the three review shapes |
| --- | ---: |
| All reuse free | 3.120 s |
| Include shared loads and stores | 1.730 s |
| Include both barriers, one instruction per warp per barrier | 0.405 s |
| Also charge one selection instruction per row per eight positions | −2.246 s |

The model extrapolates 253.76 TB of logical shared traffic. It excludes metadata loads, bank conflicts, barrier waits, additional code loads for smaller position groups and any occupancy loss. This is an analytical screen using nine captured weight sets and measured launch counts. Reject the proposed shared-vector design before implementation. A future version would need a different way to select and exchange values.

## v165 and v166 packed code loads

[Replay source](../tests/prompt_cache.cuh) · [Reproduction](../benchmarks/README.md#v165-through-v167-wide-q8-replay) · [Instruction checks](../tools/cache165.py) · [First pass](../benchmarks/v165-summary.csv) · [Load controls](../benchmarks/v166-summary.csv)

The three large products occupied 50.062 summed seconds in the [v162 review trace](../benchmarks/v162-products.csv). A 2% reduction would recover about one second if fully exposed. Does the [streaming hint used at narrow verification widths](NARROW_INPUTS.md#v161-matched-requests) also help wide prompt projections? Keep 16 positions, four output rows, FP32 activation times scale before accumulation, the lane reduction order and the original weight format. Change the load policy only on 32-bit code words. The compiler may change other instructions.

Use the nine v90 samples across the three shapes at positions 38,400, 116,736 and 181,248. Each arm matched 17,301,504 FP32 outputs and retained all fences. Both Compute Sanitizer memchecks reported zero errors. In each build two unprofiled processes visit the samples in opposite orders. Use 24 balanced passes per sample after warm-up, twelve products per CUDA event. Compute percentage changes between median times in each of the 18 sample and process pairs, including twelve passes per relative order. Positive changes mean slower execution.

| Build and code load | Median | Control first | Candidate first | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| v165 L1 bypass | +2.990% | +2.977% | +3.041% | 0/18 |
| v165 streaming | +3.065% | +3.024% | +3.004% | 0/18 |
| v165 L1 no allocation | +3.053% | +3.138% | +2.970% | 0/18 |
| v166 ordinary load in test loop | +0.870% | +0.846% | +0.772% | 0/18 |
| v166 streaming | +3.020% | +2.997% | +2.937% | 0/18 |
| v166 read-only | +2.912% | +2.913% | +2.887% | 0/18 |

The [first instruction audit](../benchmarks/v165-opcodes.csv) exposed a confound. All three hinted versions increased executed instructions per warp from 9,760 to 9,810 for 2,048 inputs and from 19,188 to 19,290 for 4,096. In the [Compute pass](../benchmarks/v165-compute.csv) median issue activity for 2,048 inputs fell from 81.46% to 79.58–79.68%. Median L2 read sectors stayed within 1% of the control. None of the 36 launches had local loads or stores.

The [second audit](../benchmarks/v166-opcodes.csv) keeps the same test loop and measures an ordinary load alongside the streaming and read-only variants. The production and streaming fingerprints each match across both builds. The ordinary test loop differs from production despite using the same load opcode. It executed 9,759 and 19,183 instructions per warp, used 168 registers versus 167 and ran slower. [Streaming](../benchmarks/v166-compute.csv) still took more instructions. Both builds agree on the scale and activation loads, FMUL and FFMA counts. All 72 dynamic instruction counts match the disassembly. There is no evidence for a gain from any tested dispatch. Reject them before integration. These are isolated event times on prepacked model samples, with no claim about measured request latency.

## v171 packing four output rows together

[Implementation](../tests/row_words.cuh) · [Event times](../benchmarks/v171-row.csv) · [Matched medians](../benchmarks/v171-summary.csv) · [Instruction hashes](../benchmarks/v171-replay-isa.csv) · [Nsight Compute](../benchmarks/v171-compute.csv) · [Estimates](../benchmarks/v171-estimate.csv) · [Reproduction](../benchmarks/README.md#v171-four-row-packing)

The three large [v147 products](../benchmarks/v147-products.csv) accounted for 49.313 summed seconds on the review. In v70 the paired words belonged to consecutive feature groups of one row. This experiment instead groups the four output rows that a warp always consumes together. A single 128-bit code load can replace four 32-bit loads. Two 128-bit scale loads can replace four 64-bit loads. Keep the codes signed, the scales in FP16, the FP32 rounding of activation × scale, the subsequent multiply and accumulate and the XOR reduction unchanged. The largest temporary matrix occupies 25.5 MiB for both planes. The original stays available for decode.

The two unmodified GPU kernels matched v147. All four arms matched 17,301,504 reference FP32 words and output fences each. Compute Sanitizer reported zero errors. Two processes reversed sample order, with each arm occupying each timing slot six times per input. Each event averaged 12 products on the same panel. Add one measured packing cost divided by the corresponding v147 sweep length of 312, 286 or 153 chunks. Each cell compares medians across 24 passes for one process and one input. Positive changes mean longer time.

| Packed planes | Median GDN setup, µs | Faster cells | Median time change | Control first / candidate first | Range across cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| Codes | 67.58 | 0/18 | +2.64% | +2.53% / +2.38% | +1.80% to +3.92% |
| Scales | 17.41 | 0/18 | +0.90% | +0.86% / +0.85% | +0.04% to +1.51% |
| Both | 71.68 | 0/18 | +2.89% | +2.81% / +2.75% | +2.14% to +4.18% |

For GDN, packing both reduced median executed warp instructions from 479.72 million to 476.68 million and global load sectors from 217.06 million to 215.48 million. Median issue activity fell from 81.41% to 78.82%, FMA pipe activity from 71.11% to 69.53%. Register count went from 167 to 168. Fewer load instructions saved too little to overcome lower issue activity. Even the cheapest variant, scales only, projects 0.493 and 0.455 s of extra product time at v147 call counts. Those estimates exclude graph effects and contention. **Reject all three before integration.** Keep the production packing, defaults and qualification record.

## v182 sharing scales across exponents

Can FP16 scales that differ by sign or a power of two reuse the same FP32 multiplication? The [counter](../tools/powers182.py) groups equal absolute binary significands in each 32-input group, including subnormals, and counts zero separately. It checks lossless decomposition of all scales in the nine private v90 weight samples. This is an optimistic count. Moving a sign and exponent to a code could affect signed zeros, underflow and rounding. No inference path uses the transformation.

The [counts](../benchmarks/v182-significands.csv) reproduce the exact-scale counts in v156. The timing model weights avoided warp multiplies by the [v90 instruction counts](../benchmarks/v90-compute.csv) and [v147 control product times](../benchmarks/v179-packs.csv) in the three v179 review sweeps. Those products occupied 49.306 s of sole-kernel time. The table gives estimated GPU seconds saved at constant instruction issue rate before charging for reuse.

| Rows compared | Exact scale | Shared significand | Extra saving |
| ---: | ---: | ---: | ---: |
| 4 | 0.167 | 0.255 | 0.088 |
| 16 | 0.809 | 1.226 | 0.417 |
| 64 | 3.057 | 4.520 | 1.463 |
| 256 | 8.674 | 11.905 | 3.231 |

At four rows the extra gain is 88 ms even with free exponent handling. At 64 rows the [sharing counts](../benchmarks/v182-sharing.csv) imply 368.0 TB of shared-memory traffic over the review, using the eight-position model from [v159](#v159-accounting-for-64-row-reuse). The 4.520 s estimate drops to 2.544 s after vector moves and 1.245 s after barriers. One decision instruction per row and scale group brings it to **1.354 s slower**, before metadata, exponent adjustment or register pressure. The 256-row estimate assumes free exchange across even more warps. Reject this schedule before implementing a product kernel. These figures model instruction costs only.
