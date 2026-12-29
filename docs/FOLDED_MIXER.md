# Folded Q8 products in the packed residual mixer

[Probe](../tests/fold_mixer.cu) · [Timing samples](../benchmarks/v113-mixer.csv) · [Paired summaries](../benchmarks/v113-summary.csv) · [Nsight Compute](../benchmarks/v113-compute.csv) · [Reproduction](../benchmarks/README.md#v113-folded-residual-mixer)

## Why test the mixer again?

The [v112 review trace](../benchmarks/v112-products.csv) contains 60,080 complete residual mixers across the three sweeps. The two Q8 products took 8.610 and 8.189 summed kernel seconds. [Normalization, activation and combination](../benchmarks/v112-shapes.csv) added 1.202, 0.200 and 1.706 s. The 19.907 s total includes the products counted in Q8. It is a sum of kernel durations, so its change must be checked against exclusive GPU time and request latency. The up projection and attention query share a grid. The [accounting script](../tools/mixer113.py) distinguishes them by input width.

[Earlier folding](FOLDED_Q8.md) shortened a Q8 reduction by moving a permutation to a separate pack kernel. [Packed normalization](PACKED_NORM.md) removed that pack operation. We tested whether the down projection could produce the permuted panel directly, then whether keeping all four branches together could eliminate the global gate array. Nothing in this experiment changes the model, data types or the engine defaults.

## Comparing the complete operation

Each row adds one change to the previous row. Time changes compare each arm with arm 0. Each batch size has four fresh processes with different input seeds and two sample orders per process. In each order we paired the median of ten timings per arm, each timing averaging eight full mixers. Two warm-up passes were excluded. The activations are synthetic, including zero and tiny branches. The four sets of real Q8 weights and norms cover the attention mixers at layers 0 and 26 and FFN mixers at 13 and 39. These are isolated CUDA event measurements.

| Arm | Operation | 256 positions, median (range) | 240 positions, median (range) |
| ---: | --- | ---: | ---: |
| 0 | v105 packed normalization and ordinary products | Reference | Reference |
| 1 | Permute the activated panel and use the three-stage folded up reduction | −2.12% (−2.39 to −1.98%) | −1.87% (−2.03 to −1.72%) |
| 2 | Produce both the activated panel and normal low record inside the down projection | −4.31% (−4.73 to −4.11%) | −4.15% (−4.32 to −3.79%) |
| 3 | Evaluate the gates and combine the four branches in one block | **−11.81%** (−11.91 to −11.73%) | **−10.69%** (−10.92 to −10.41%) |

Arm 3 won all 16 comparisons. At 256 positions the median reductions in time were 11.77% with the control first and 11.85% with the candidate first. Its incremental saving over arm 2 was 7.83%. Multiplying the 256-position median by 19.907 s suggests a **2.35 s** opportunity on review. This projection ignores different clocks, graph overhead, surrounding cache state and concurrency. No v113 request has been measured.

## Arithmetic and memory checks

The down warp owns four adjacent channels across eight tokens. It preserves the 260-value record and leaves the last four injection values unactivated. For the first 256 channels it also stores the activated value in the packed scratch panel at token index `token ^ ((column & 28) >> 2)`. The permutation stays within eight tokens and pairs with the first three XOR steps of the up reduction. The product still multiplies each FP32 input by the scale before multiplying by the code and accumulating. K lanes and addition order are unchanged.

In arm 3 the four warps of a block evaluate four corresponding columns of the four residual branches across 16 tokens. They publish sigmoid values to 1,024 bytes of shared memory. After a block barrier, 64 threads read them in the original branch order and compute the weighted sum. This removes the global gate write and subsequent read, each 8 MiB at 256 positions.

All five [control kernel fingerprints](../benchmarks/v113-instructions.csv) and the existing folded up kernel matched v112. The [shared harness](../tests/mixer_probe.cuh) checked buffer fences and bitwise equality for the normalized rows, all 260 values including the injection channels and the final outputs. This covers 2,688,000 FP32 words per 256-position mixer and 2,520,000 per 240-position mixer. Arms 1 and 2 also compared the full intermediate gate. Arm 3 checked that the entire unused gate buffer retained its sentinel. Compute Sanitizer memcheck reported zero errors for both the original and new probes.

### Nsight Compute at 256 positions

| Arm | Launches | Time μs | Warp instructions, millions | DRAM read MB | DRAM write MB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5 | 281.184 | 93.964 | 51.972 | 12.533 |
| 1 | 5 | 274.304 | 90.042 | 52.037 | 12.587 |
| 2 | 4 | 269.760 | 90.042 | 53.118 | 12.712 |
| 3 | 3 | 250.112 | 90.456 | 43.427 | 8.055 |

The combined up kernel used 128 registers per thread, the same as the control up projection. Its long-scoreboard stall fraction rose from 3.45% to 8.78%. The combined kernel took 111.136 μs against 111.328 μs for the original up kernel plus 26.720 μs to combine. All 17 launches recorded zero local load sectors. These counters are from a separate profiling process. Cache effects mean that the logical traffic avoided need not equal the measured DRAM change.

## Engine trial

Take arm 3 forward as a separate opt-in experiment against v105. Share the two kernel definitions with the probe. Restrict dispatch to the existing packed normalization path with 240 or 256 positions. Check that the eliminated gate output has no later consumers and that the panel and low records remain live through their consumers. Keep short shapes, generation, graph rollback, cache placement and scratch capacities unchanged. Leave general Q8 folding, Q6_K folding and the packed recurrent reader disabled.

Require the original five and the two new kernel fingerprints, bitwise probe results, Compute Sanitizer, Systems evidence for all normalizations and both products, and frozen route and draw hashes. Price the full combined operation once in the timeline. Compare independent fixed and review starts in both orders. Keep all timing and headroom observations, including failed trials. Reject a gain confined to isolated mixer measurements.

## v114 engine integration

[CUDA implementation](../src/folded_mixer.cuh) · [Benchmark instructions](../benchmarks/README.md#v114-mixer-integration) · [Machine code](../benchmarks/v114-instructions.csv) · [Rebuilt probe](../benchmarks/v114-probe.csv)

The engine and the probe now call `packed_norm::applyFolded`. Enable `--fold-mixer` with `--pack-norm` on the v105 configuration. The branch inherits its 256- or 240-position, non-decoding, non-final, non-post-injection and Q8 shape checks. General `--fold-q8` and the unrelated `--fold-q6` experiment are off. Dispatch is fixed before graph capture.

The three launches use the existing stream and scratch. Normalization produces the same packed FP32 values. The down product writes the 260-column low record, including the four live injection values, and places the activated panel in the previously idle routed buffer. Only the up product reads that panel. The later projection receives the combined result in `a.input`. The separate mixed-panel path that consumes `a.gate` is decode-only. The fused prompt path has no need to write the intermediate gate. No capacity, graph retirement, rollback or memory floor changes were made.

All 505 previous engine kernels matched v112. The two additions matched v113. The rebuilt four-arm probe matched all nine relevant v113 instruction fingerprints. Its bitwise checks on both batch sizes and all four layers passed under Compute Sanitizer memcheck with zero errors. The earlier Nsight Compute measurements above describe these same instructions.

### Nsight Systems on the full review

[Sweep ranges](../benchmarks/v114-sweeps.csv) · [Mixer intervals](../benchmarks/v114-mixer.csv) · [All kernel families](../benchmarks/v114-timeline.csv) · [Products](../benchmarks/v114-products.csv) · [Ten-second samples](../benchmarks/v114-periods.csv) · [Audit hashes](../benchmarks/v114-checks.csv)

The profile covered all four turns. The 61,623,680 prefill route bytes and 879,547 sampler audit bytes matched v105 exactly. All turn IDs, rendered replies, stops and speculative counters matched. There were 60,080 complete mixers during the three prefill sweeps. Their launch count fell from 300,400 to 180,240. Total launches inside the sweeps fell from 805,081 to 684,921.

| Time within sweeps, s | Archived v105 | v114 | Saved |
| --- | ---: | ---: | ---: |
| Mixer summed kernel duration | 19.991 | 18.071 | 1.920 |
| Mixer as only active kernel | 19.967 | 18.054 | 1.913 |
| Mixer as only active kernel without copies | 19.608 | 17.730 | 1.878 |
| Other Q8 as only active kernel | 54.378 | 54.857 | −0.479 |
| Routed stages as only active kernel | 42.668 | 42.990 | −0.322 |
| All sweeps, elapsed | 154.867 | 154.010 | 0.857 |

The three mixer rows overlap. The [partition](../tools/sweep114.py) counts each interval only once, with folded products charged to the mixer. Product timings for 8,192 → 260 and 256 → 8,192 now include activation and combination respectively. The unchanged query and expansion shared a grid in the control. Demangled names distinguish them. The first, middle and last sweeps saved 0.785, 0.734 and 0.394 s of exclusive mixer time. In the ten-second samples the folded down median went from 142.24 to 146.53 to 147.01 μs. Combined up went from 132.83 to 136.38 to 136.70 μs.

Host-to-device traffic stayed at 22.338 GB and device-to-device traffic at 185.266 GB. Host copies outside all kernels occupied 1.007 s in v105 and 1.008 s in v114. Other operations absorbed over half the mixer difference in these two profiled starts. Only the matched unprofiled pairs can establish a full-request improvement.

### v114 paired requests

[All 40 replies](../benchmarks/v114-trials.csv) · [Process starts](../benchmarks/v114-attempts.csv) · [Settings](../benchmarks/v114-settings.csv) · [Follow-up waits](../benchmarks/v114-waits.csv) · [Widths](../benchmarks/v114-rounds.csv) · [Chunk times](../benchmarks/v114-chunks.csv)

Eight independent starts used one binary, toggling only `--fold-mixer`. The review started from an empty state, evaluated the full 192,574-token opening and continued through three frozen tool responses. Each fixed process evaluated 150,000 tokens from empty state and restored its host checkpoint for the remaining five seeds. All 40 replies matched the reference IDs, rendered bytes, stops and task checks. Prefill, cold TTFT and full process time improved in both orders on both workloads.

| Workload and setting | Model s | Load s | Tokenize ms | Prefill s | Cold TTFT s | Warm TTFT ms | Process s | Pooled tok/s | Minimum tok/s | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed control | 6.290 | 9.206 | 24.28 | 120.915 | 122.229 | 10.59 | 142.120 | 317.244 | 301.113 | |
| Fixed folded | 6.262 | 9.173 | 24.72 | 119.387 | 120.698 | 10.52 | 140.507 | 317.199 | 299.655 | |
| Review control | 5.949 | 7.569 | 114.90 | 159.489 | 160.906 | 1,670.61 | 201.637 | 193.171 | 182.026 | 149.405 |
| Review folded | 5.934 | 7.426 | 95.39 | 157.244 | 158.675 | 1,670.46 | 199.074 | 193.335 | 182.118 | 149.453 |

Times are means. Load includes model setup. TTFT starts at the request after setup. Warm TTFT covers later replies. Worst review follow-up TTFT fell from 1,760.06 to 1,745.33 ms. Process time includes startup, all requests and exit. Pooled rates divide total visible intervals by total streaming time. Follow-ups include first-token waits. Minimum rates cover entire replies. The slowest 64-interval windows with folding reached 221.97 tok/s fixed and 121.92 on review.

| Order | Control / folded prefill s | Saved prefill s | Saved TTFT s | Saved process s | Folded minus control SM clock |
| --- | ---: | ---: | ---: | ---: | ---: |
| Review, folded first | 158.883 / 155.545 | 3.339 | 3.312 | 3.640 | +10.32 MHz |
| Fixed, control first | 120.569 / 119.177 | 1.392 | 1.391 | 1.688 | −2.85 MHz |
| Fixed, folded first | 121.260 / 119.597 | 1.663 | 1.670 | 1.537 | +2.56 MHz |
| Review, control first | 160.094 / 158.944 | 1.150 | 1.150 | 1.485 | −9.41 MHz |

Savings use unrounded timings. At 150K the prefill mean improved by 1.527 s (1.26%). On review it improved by 2.245 s (1.41%). Every complete sweep improved, including the first fixed and second review pairs with lower sampled clocks. Two pairs per workload cannot establish the size of the effect precisely. The control and candidate review prefill ranges overlap.

[Hardware logs](../benchmarks/v114-hardware.csv) report peak device use of 23,488 MiB, at least 66.70 GiB available host RAM and a PCIe Gen3 ×8 link. The largest sampled RX and TX rates were 11,118,896 and 1,358,837 KiB/s. Minimum free device memory at reply boundaries was 739.71 / 749.71 MiB fixed and 865.71 / 877.71 MiB review for control / candidate. The 640 MiB guard stayed active. [Mean prefill activity](../benchmarks/v114-power.csv) ranged from 99.69 to 99.81% at 298.26–303.52 W. [Software thermal slowdown](../benchmarks/v114-clock-summary.csv) was present in 2,137 of 2,156 samples. No clock or power overrides were applied.

Every review used 2,429 rounds, accepted 2,085 of 3,012 proposals, rolled back 615 times and requested 18.774 GB of expert and 3.649 GB of KV transfers. This yielded 1.857 visible intervals per round against 4.191 fixed. In the folded starts average review verification took 20.496 s and drafting 2.706 s. The [1,833 width-one and width-two target ranges](../benchmarks/v114-targets.csv) occupied 13.079 s of GPU time in the separate profile. The review streaming change was only +0.164 tok/s, and the two fixed streaming deltas differed in sign. There is no established decode improvement.

**Decision.** Retain v114 as an opt-in prefill improvement. Keep v105 as the comparison configuration that cleared both fixed speed gates. The first folded start missed 300 tok/s on fixed seed 17 by 1.848 ms of streaming time, leaving 11 of 12 passing. The 317.199 pooled result cannot compensate for that miss. Keep v57 qualified and v4-slim available. No independent transfer or unseen evaluation tasks have been used to tune this candidate.

## v163 packing the last four output columns

[Standalone test](../tests/placed_mixer.cu) · [Per-pass events](../benchmarks/v163-mixer.csv) · [Paired medians](../benchmarks/v163-summary.csv) · [Compute counters](../benchmarks/v163-compute.csv) · [Reproduction](../benchmarks/README.md#v163-residual-mixer-placement)

The [v162 review](../benchmarks/v162-products.csv) used 8.849 summed seconds over 60,080 down projections from 8,192 to 260 features. At 256 positions the current grid launches 544 blocks of four warps. Only one warp does useful work in each of the last 32 blocks. The first 256 columns feed the activation and the last four bypass it. Test whether packing those last blocks or sharing weight reads across position tiles saves elapsed time for the complete mixer. The idle warps return early, so their fraction of launched warps overstates the amount of arithmetic that could disappear.

1. Keep the first 512 blocks in their original order. Pack the 32 injection tiles into eight blocks.
2. Assign each block one quartet of weights and four sets of eight positions. Visit adjacent positions in neighboring blocks.
3. Keep that assignment and visit adjacent output quartets in neighboring blocks.

All three launch 520 blocks for 256 positions. At 240 positions the first candidate launches 488 and the others 520 against 510 for the control. Check this tail separately. Every live warp retains its original 8 × 4 output tile, FP32 products and lane reduction tree. The [ownership check](../tools/placement163.py) enumerates all tiles and rejects a missing or duplicate writer.

Use four fresh processes, each with a separate input seed and four real mixer weight sets. Each event averages eight complete normalization, down, activation, up and combination operations. Alternate forward and reverse arm order for 20 passes after two warm-ups. Compare the medians of ten passes per order and seed. Use the 256-position results for the bulk prefill decision and report any 240-position regression separately. Require consistent savings in both orders before integration.

The three control kernel instruction hashes matched v161. All alternatives reproduced the packed normalization, folded panel, all 260 low outputs and combined result bitwise. Each comparison covered 2,753,536 FP32 values at 256 positions or 2,581,440 at 240. All fences and the unused gate buffer stayed intact. Compute Sanitizer memcheck reported zero errors for the 256-position probe.

| Placement | 256 median change | Forward / reverse | 240 median change | L2 read sectors | Long scoreboard | Issue active |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current mixer | reference | — | reference | 6,433,239 | 21.90% | 70.41% |
| Pack only the last four columns | +0.221% | +0.203 / +0.238% | +0.375% | 6,417,912 | 22.23% | 70.68% |
| Same weights, positions first | +68.386% | +68.475 / +68.386% | +66.771% | 16,004,838 | 81.67% | 35.73% |
| Same weights, outputs first | +36.996% | +36.900 / +37.036% | +39.175% | 11,735,125 | 73.13% | 48.01% |

Positive changes mean slower complete mixers. The counters cover only the 256-position down kernel in a separate Nsight Compute pass. All four used 96 registers per thread with no local loads. Reading the same weights across four warps cut DRAM reads from 23.84 MB to 20.25 or 13.50 MB, while the larger activation footprint increased L2 traffic and dependency stalls. Packing only the tail saved blocks but increased executed warp instructions by 9,472. Each alternative lost all eight comparisons at each size. Reject all three before integration.

## v164 ordering blocks by activation tile

[Standalone test](../tests/stripe_mixer.cu) · [All events](../benchmarks/v164-mixer.csv) · [Paired medians](../benchmarks/v164-summary.csv) · [Compute counters](../benchmarks/v164-compute.csv)

The two v163 weight-sharing variants raised L2 traffic substantially. Keep the original four warps on the same eight activation positions and test whether reusing those inputs in adjacent blocks helps. Each block owns 16 output columns. Group 17, four or eight blocks before advancing to the next tile. For four and eight leave the injection quartet at the end. The grid still launches 544 blocks at 256 positions. Use the same four-process, two-order protocol with fresh seeds 164–167. The three control fingerprints matched v161, all checked FP32 words and fences passed and the 256-position memcheck reported zero errors.

| Adjacent blocks per tile | 256 median change | Forward / reverse | 240 median change | Down DRAM read MB | Down time in Compute, µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | reference | — | reference | 24.00 | 119.872 |
| 17 | +0.471% | +0.471 / +0.452% | +0.962% | 11.60 | 118.592 |
| 4 | +2.149% | +2.218 / +2.099% | +2.595% | 24.39 | 124.608 |
| 8 | +3.152% | +3.390 / +3.097% | +3.790% | 22.26 | 127.232 |

Grouping 17 blocks more than halved DRAM reads and the sampled kernel was 1.280 µs faster. Yet all eight unprofiled comparisons of the complete mixer were slower at each size. The other two placements also lost all comparisons. Keep the current production grid. Neither placement study changed the engine or established an end-to-end improvement.

## v175 doubling the mixer tile

[Standalone test](../tests/wide_mixer.cu) · [Control kernels](../benchmarks/v175-instructions.csv) · [All timings](../benchmarks/v175-mixer.csv) · [Paired medians](../benchmarks/v175-summary.csv) · [Nsight Compute](../benchmarks/v175-compute.csv) · [Reproduction](../benchmarks/README.md#v175-mixer-tile-size)

The [v162 review](../benchmarks/v162-products.csv) spent 8.849 summed seconds on 60,080 projections from 8,192 to 260 features. Earlier block placements kept the same work per warp. Here each active warp has 64 FP32 accumulators instead of 32, except for the final four injection outputs when using eight rows. Four rows across 16 positions reuse the decoded weights twice as often. Eight rows across eight positions reuse each activation twice as often. The launch bounds request three or four resident blocks per SM. The grid still has to provide enough work for the SMs.

Keep the packed normalization, four branch combination, 260-column output, folded panel and XOR reduction order. Include all three kernels in timing. Each of four processes uses ten observations per order and arm at each size. Each observation covers eight mixer operations rotating through four sets of real weights. Inputs come from seeded synthetic residuals, including zero and small branches.

| Rows × positions | Requested blocks per SM | 256 positions, median (range) | 240 positions, median (range) | Registers per thread | DRAM read, MB | Down time, µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 × 8 control | — | reference | reference | 96 | 23.97 | 118.37 |
| 4 × 16 | 3 | +16.26% (+15.92 to +16.89%) | +10.19% (+9.82 to +10.79%) | 168 | 19.51 | 163.14 |
| 4 × 16 | 4 | +5.67% (+5.08 to +6.05%) | +6.72% (+6.47 to +7.14%) | 128 | 12.05 | 133.28 |
| 8 × 8 | 3 | +9.14% (+8.74 to +9.59%) | +3.20% (+2.79 to +3.45%) | 168 | 19.32 | 140.80 |

The percentages compare unprofiled whole mixers. The final three columns describe the down projection alone in a separate 256-position Compute capture. The four-block variant roughly halved DRAM reads and executed 40.18 million warp instructions against 43.93 million. It still took 14.91 µs longer in the capture. Its long scoreboard stalls rose from 21.67% to 31.29%. No arm showed local loads.

All 48 paired comparisons lost. All arms matched the control bit for bit across the normalized values, activated panel, full low record and final output. All buffer guards passed. Compute Sanitizer reported zero memory errors in the profiled shape. Retain the current down tile. The [up projection](../src/folded_mixer.cuh) remains a separate opportunity at 8.210 summed seconds in the review. Test when the four residual values are loaded relative to the block barrier, preserving the branch accumulation order.

## v176 loading residuals before the barrier

[Kernel](../tests/early_mixer.cu) · [SASS positions](../benchmarks/v176-schedule.csv) · [Timings](../benchmarks/v176-mixer.csv) · [Comparisons](../benchmarks/v176-summary.csv) · [Systems](../benchmarks/v176-systems.csv) · [Compute](../benchmarks/v176-compute.csv)

Can we hide the four normalized branch reads behind the final reduction of the up projection? The [review trace](../benchmarks/v162-products.csv) had 60,080 such calls taking 8.210 summed seconds. Use the same complete mixer test as v175, with seeds 176–179 and the original down tile. Verify all three control kernels against v161. The two consumer warps read the same values once each. Retain the barrier before consuming the four gates from shared memory. Preserve the FP32 branch accumulation order.

| Read schedule | Last read relative to barrier, instruction slots | Long scoreboard | Up projection, µs | Mixer at 256 | Mixer at 240 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | +29 | 9.04% | 111.584 | Reference | Reference |
| After gate calculation | −3 | 6.23% | 112.192 | +0.341% | +0.451% |
| Before gate reduction | −327 | 6.42% | 111.680 | +0.267% | +0.379% |
| Before product loop in source | −1,344 | 4.34% | 111.872 | +0.306% | +0.385% |

The schedule reports instruction slots by dividing byte offsets by 16. Cycle counts may differ. The stall fraction and up projection time come from one Nsight Compute capture at 256 positions per arm. Registers stayed at 128 per thread. The earliest version issued 46,137,344 warp instructions versus 45,940,736 in the original. Its long scoreboard stalls fell by more than half. The separate Systems sample showed 111.36 versus 112.00 µs in the up projection but a slower down projection, even though the latter was identical.

The last two columns are median changes in unprofiled whole mixer times. Every one of the 48 paired comparisons lost, ranging from +0.046% to +0.609%. All normalized values, folded panels, low records, outputs and guards matched. Memcheck reported zero errors. Keep the original load schedule.

## v187 signed conversion in both projections

[Probe](../tests/byte_mixer.cu) · [Kernels](../tests/signed_mixer.cuh) · [Machine code](../benchmarks/v187-instructions.csv) · [Timing samples](../benchmarks/v187-mixer.csv) · [Paired medians](../benchmarks/v187-summary.csv) · [Compute](../benchmarks/v187-compute.csv) · [Systems](../benchmarks/v187-systems.csv) · [Review traces](../benchmarks/v187-review.csv)

The [second-byte method](SIGNED_PROMPT.md) removes a signed shift between byte permutation and integer conversion. Both mixer projections showed eight instances of this sequence in their compiled code. The test uses the existing `byte_q8::signExtend<1>` to change the selector from `0x9910` to `0x9991` and convert the result with `I2FP.F32.S32`. The other bytes still use `I2F.S8`. Each modified kernel eliminated all eight shifts. FP32 activation scaling, accumulation and the XOR reduction tree stayed in the original order.

In the [v147 and v179 review captures](../benchmarks/v187-review.csv) both projections ran 60,080 times each. The following durations cover the three grouped prefill sweeps. “Alone” counts intervals with one kernel, no copy and no memory clear. These durations describe the original projections.

| Capture | Down summed / alone | Up summed / alone | Overlap with copies or clears, both products as sole kernel |
| --- | ---: | ---: | ---: |
| v147 | 8.709 / 8.545 s | 8.097 / 7.945 s | 0.306 s |
| v179 | 8.841 / 8.675 s | 8.230 / 8.076 s | 0.309 s |

Run the complete three-kernel mixer with seeds 187–190 in separate processes on the RTX 3090. Each event averages eight calls rotating through real weights from blocks 0, 13, 26 and 39. The residual input is synthetic and includes zero and small values. At both sizes each process contributes ten observations per arm in forward order and ten in reverse. Each comparison uses medians for one size, process and order. Each test checks the normalized tensor, folded activation, 260-column record including the injection suffix, final output and unused memory before timing. The unchanged control kernels matched the v161 instruction fingerprints.

| Signed conversion | 256 positions, median and range | 240 positions, median and range | Faster comparisons |
| --- | ---: | ---: | ---: |
| Down only | −1.043% (−1.317 to −0.900%) | −1.445% (−1.569 to −1.002%) | 16/16 |
| Up only | −0.145% (−0.492 to +0.216%) | −0.318% (−0.603 to +0.298%) | 14/16 |
| Both | −1.282% (−1.452 to −0.828%) | −1.361% (−1.826 to −1.127%) | 16/16 |

At 256 positions, changing both projections cut the median by 1.362% with the control first and 1.197% with the control last. Compute recorded 43.925 to 43.390 million warp instructions for down and 45.941 to 45.482 million for up. Register counts stayed at 96 and 128 respectively. All local load and store sector counts were zero. In the single Systems sample, the interval from normalization start to final write completion including gaps fell from 251.457 to 249.889 µs. Neither profiler supplied the unprofiled timings above.

The median absolute reduction at 256 positions was 3.371 µs per mixer. Multiplying by 60,080 yields about **0.203 s per review** if the same change carries over to graph replay and to mixers starting with `injectPacked`. The probe uses `normalize` throughout. The estimate ignores concurrent work, sustained clocks and different cache state. In the last two independent [v179 review starts](../benchmarks/v179-trials.csv), prefill differed by 4.74 s. Keep both conversions as a candidate for a combined test. This evidence cannot establish a full-request improvement.

## v188 four-stage folding in the up projection

[Probe](../tests/parity_mixer.cu) · [Machine code](../benchmarks/v188-instructions.csv) · [Timing samples](../benchmarks/v188-mixer.csv) · [Matched comparisons](../benchmarks/v188-summary.csv) · [Compute](../benchmarks/v188-compute.csv)

The down projection already writes the private activation panel in a permuted order. Change that write to flip four position bits instead of three, using `(column & 30) >> 1`. This permits four folded steps in the up reduction. Each lane now owns two adjacent outputs. One variant stores a pair directly into shared memory. The other puts even and odd outputs into separate planes. Both preserve the original FP32 product order, branch accumulation and the XOR reduction order 16, 8, 4, 2, 1. Neither needs an extra launch or allocation.

Use the v187 protocol with seeds 188–191. Arm zero is the original mixer. Arm one repeats v187 with both conversions. All five corresponding instruction fingerprints matched v187, including a clean rebuild after moving common kernels into a test header. The two new arms use the same signed conversion and four-stage permutation. The [host check](../tests/mixer_probe.cuh) maps every private panel element to the reference layout before byte comparison. The [offline audit](../tools/byte187.py) verifies that each mapping is a bijection within a 16-position group for all 256 columns at both batch sizes.

| Arm | Change vs original at 256 | Change vs original at 240 | Change vs signed only at 256 / 240 | Faster than signed only |
| --- | ---: | ---: | ---: | ---: |
| 1. Signed only | −1.202% | −1.634% | Reference | — |
| 2. Adjacent pairs | **−1.779%** | **−2.183%** | −0.580% / −0.609% | 16/16 |
| 3. Separate planes | −1.542% | −1.790% | −0.360% / −0.156% | 11/16 |

At 256 positions the adjacent-pair changes ranged from −2.301% to −1.542% against the original, with medians of −1.689% and −1.931% by order. At 240 positions the range was −2.934% to −1.795%, with medians of −2.137% and −2.239%. The median absolute savings were 4.688 and 5.465 µs respectively. In Compute the up projection went from 45.482 million warp instructions with signed conversion to 45.089 million with adjacent pairs. The planar design had 131,299 shared load wavefronts and 65,645 bank conflicts against 65,790 and 235 for adjacent pairs. All variants retained 96 registers for down and 128 for up with zero local load and store sectors.

Both studies passed exact checks and Compute Sanitizer at both sizes. All 1,280 unprofiled observations are retained. **Advance arm two to the next combined prefill experiment.** Reject the split planes. At 60,080 calls the estimated saving is 0.282 s including conversion. Do not add the v187 estimate. This is too small to distinguish reliably in two full review runs by itself. Test both normalization and injected residual inputs under graph replay before considering a dispatch change. No new request, agent or held-out results. No stable release or prerelease.

## v189 residual mixer graph replay

[Probe](../tests/graph_mixer.cu) · [Samples](../benchmarks/v189-mixer.csv) · [Paired medians](../benchmarks/v189-summary.csv) · [Systems](../benchmarks/v189-systems.csv) · [Code fingerprints](../benchmarks/v189-instructions.csv) · [Audit](../tools/graph189.py)

The previous test measured the normalization path with individual launches. The [review traces](../benchmarks/v187-review.csv) also include 30,040 FFN mixers where `injectPacked<1>` updates the residual in place and reads four gains from the low record before down overwrites it. Does the improvement survive both graph replay and that dependency?

For each path use the corresponding attention or FFN weights from blocks 0, 13, 26 and 39 and seeded FP32 residuals, deltas and low records. Each graph has four independent buffer sets and 12 ordered nodes. Arm zero captures the original production calls. Arm one changes signed conversion. Arm two adds the adjacent-pair layout from v188. All eight kernel fingerprints match the archived controls and candidates. Rebuilding the earlier probes after extracting the test headers reproduced all five v187 and eight v188 fingerprints.

For each seed, size and path compare all three graphs byte for byte against uncaptured production calls on two distinct input snapshots. Check the entire residual, delta, normalized buffer, 260-column record, logical activation panel and final mixed result. Verify six buffer fences per set. Every replay restores the residual, and the injected path also restores the low record. This harness leaves the delta unchanged and compares its contents. The two snapshots prevent a graph from passing by retaining the previous answer.

### Measurement

Use four independent processes, seeds 189–192. Reverse the order of the four size and path combinations on alternate seeds. After correctness checks and three warm-ups, run all six permutations of the arms five times each. Each CUDA event interval measures one graph execution, divided by four for time per mixer. Each comparison below uses all 30 observations per arm from one process. The order columns restrict each process to 15 observations per arm in the indicated relative order. Negative changes mean faster execution.

| Positions | First operation | Signed only vs control | Adjacent pairs vs control, median (range) | Control first / candidate first | Adjacent pairs vs signed |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | Normalize | −1.018% | −1.581% (−1.684 to −1.180%) | −1.556 / −1.396% | −0.579% |
| 256 | Inject | −0.991% | −1.562% (−1.692 to −1.468%) | −1.609 / −1.556% | −0.620% |
| 240 | Normalize | −1.512% | −2.076% (−2.210 to −2.047%) | −2.000 / −2.348% | −0.574% |
| 240 | Inject | −0.964% | −1.655% (−2.029 to −1.433%) | −1.924 / −1.532% | −0.698% |

The adjacent-pair design beat both references in all 16 process comparisons and all 32 comparisons split by order. All 1,440 observations are in the samples. Capture and instantiation took a median 50.15 µs per normalization graph and 53.30 µs per injection graph. Those setup figures are repeated on each sample for the same graph. Device input restoration took 91.14 and 106.50 µs per four-mixer graph respectively. The restore is a test fixture operation and runs before the replay timer. The test retained at least 23,074 MiB free at recorded checkpoints. Compute Sanitizer reported zero errors across the four profiled cases.

Nsight Systems tracked 432 graph nodes across the two correctness replays and one profile replay per graph. The node gaps are signed start times relative to the preceding end, with zero for the first node. Systems reported small overlaps down to −192 ns. Summing durations and signed gaps gives elapsed time from the first start to the last end. For the last 256-position replay, the original and adjacent-pair graphs took 247.585 and 244.401 µs per normalization mixer, and 261.849 and 256.465 µs per injected mixer. Keep these observations separate from the unprofiled sample distribution.

### Decision

Apply each process's difference in 256-position medians to 30,040 calls of each path. The resulting estimates for adjacent pairs are **0.242, 0.258, 0.258 and 0.219 s saved per review**, median 0.250 s. Signed conversion alone projects to 0.156 s. Both historical traces have the same call counts. The estimated 0.250 s supersedes the v188 estimate and includes conversion. Retain adjacent pairs as a candidate to combine with a larger gain. A 12-node graph using seeded inputs does not establish full graph latency, live state correctness, sustained clocks, VRAM margin with all weights resident, or a speedup on independent requests. Keep v147 dispatch and v57 qualification. No release.
