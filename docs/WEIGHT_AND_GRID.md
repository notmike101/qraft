# Weight conversion and routed grid sizes

[Paired request evidence](INDEX_REUSE.md#v99-paired-requests) · [v99 timeline](../benchmarks/v99-timeline.csv) · [Reproduction](../benchmarks/README.md#v100-and-v101-projection-and-grid-tests)

The v99 review trace attributed 72.17 seconds of exclusive GPU kernel time to grouped Q8 and 43.17 seconds to routed products and list construction. These two probes test different ways to reduce repeated work. Neither changes the default model path.

## v100 moving weight conversions out of the product

Each layer reuses a projection across 312, 288 or 151 complete chunks per sweep. A [prior instruction census](../benchmarks/v87-mix.csv) found 256 scale conversions and 256 code conversions among 9,760 instructions per warp in the largest projection. Moving those out of the inner loop avoids conversions on each visit at the expense of a wider representation.

[Implementation](../tests/expand_q8.cu) · [Raw events](../benchmarks/v100-expand.csv) · [Order comparisons](../benchmarks/v100-summary.csv) · [Compute profiles](../benchmarks/v100-compute.csv) · [Cost estimates](../benchmarks/v100-estimate.csv)

The [v90 replay inputs](PROJECTION_ISSUE.md) cover three shapes at three real review positions. The control preserves the original packed codes and scales. The alternatives keep the original weights and convert one matrix at a time to scratch. Signed byte values are exactly representable in FP16 and FP32. The product still evaluates FP32 activation times scale, then multiplies by the code with the original accumulation and reduction order. All arms matched 17,301,504 output words and output fences. Compute Sanitizer memcheck reported no errors.

Two processes used opposite sample orders and balanced the four arms over 24 passes. Each observation times conversion separately and averages 12 products on the same activation panel. For each variant we add the conversion time divided by the corresponding v89 sweep chunk count. This models reuse across a layer. Actual graph scheduling, changing activation addresses, scratch allocation and interference are outside the measurement. The published event rows include the setup observation even for the control, where it measures empty event overhead and is excluded.

| Layout | Extra scratch for 2,048 × 12,288 | Median setup on that shape | Faster cells / 18 | Median time change | Control first / test first |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 scales | 3 MiB | 13.31 μs | 2 | +0.52% | +0.41% / +0.73% |
| FP16 codes | 48 MiB | 95.23 μs | 0 | +1.12% | +1.02% / +1.44% |
| FP32 scales and codes | 99 MiB | 161.71 μs | 0 | +27.07% | +27.32% / +26.96% |

For the largest projection, median warp instruction count dropped from 479.72 million to 440.60 million in the widest version. DRAM reads rose from 28.91 MB to 106.04 MB. Long scoreboard stalls rose from 4.71% to 50.72% of active warps and issue activity fell from 81.65% to 57.14%. The narrowest expansion cut instructions by 2.69%, with issue activity falling to 79.07%. **Reject all three.** Keep the compact representation. Reducing the number of conversions alone did not pay for the additional reads.

## v101 grid sizes for crowded and sparse expert lists

[Counts from the review](../benchmarks/v101-grid-counts.csv) · [Schedule check](../tools/padding101.py) · [CUDA variants](../tests/stride_grid.cuh)

The 4,750 full six-chunk windows across layers 2–39 dispatch fixed grids sized to hold the worst permitted assignment distribution. When a block index exceeds the live list it returns before any projection. We reconstructed those list lengths from the candidate's routing file, checked the tensor types against the GGUF header, matched the original [v82 tile totals](../benchmarks/v82-reuse.csv) and reconciled the launches with [v99 Systems grids](../benchmarks/v99-shapes.csv). The table counts CUDA blocks across all X and Y coordinates. It excludes partial windows and other grids.

| Grid | Original Y → test Y | Original blocks | Empty at entry | Work requiring a second visit |
| --- | ---: | ---: | ---: | ---: |
| Gate, 32 routes | 408 → 320 | 124,032,000 | 25.17% | 65,856 |
| Gate, 16 routes | 256 → 144 | 77,824,000 | 63.65% | 0 |
| Down, 16 routes | 816 → 720 | 496,128,000 | 13.76% | 7,552 |
| Down, 8 routes | 256 → 144 | 126,976,000 | 56.48% | 0 |

The original grids launched 824,960,000 blocks, including 220,748,608 without a live tile. The test launches 650,240,000 blocks and retains the full schedule. Each block advances by the grid height until all its original indices are processed. The 73,408 extra visits in the trace are mandatory. The offline check proves coverage for every valid list length, including distributions outside this sample. The number of empty blocks cannot be interpreted as a fraction of kernel time.

The matched probe keeps all selected experts, paired indices, short tails and scatter addresses unchanged. It compares gate only, down only and both against the v89 control. Each timing covers three full 3,072-position strips including schedule construction and scatter. Five real route windows and eight actual layer weight sets are combined with synthetic FP32 activations. Six constructed distributions are correctness-only cases. Each strip compares 50,331,648 output words per variant and checks the buffer guards. The memory checks separately cover two representative layers at position 130,816.


[All trials](../benchmarks/v101-strip.csv) · [Balanced comparisons](../benchmarks/v101-balanced.csv) · [By relative order](../benchmarks/v101-summary.csv) · [Compute counters](../benchmarks/v101-compute.csv) · [Compiled instructions](../benchmarks/v101-instructions.csv)

Each process used 12 timed passes per real case with three observations of each arm in each slot. Each cell compares medians within one seed, layer and route window. Positive changes mean slower execution. Compute Sanitizer reported zero errors. The control matched all 25 prior instruction fingerprints.

| Change | Faster cells / 80 | Median time change | Seed 101 / 102 | Q4_K gate / Q5_K gate |
| --- | ---: | ---: | ---: | ---: |
| Gate only | 3 | +2.47% | +2.47% / +2.83% | +1.31% / +5.36% |
| Down only | 7 | +1.35% | +1.09% / +1.46% | +1.20% / +1.55% |
| Both | 0 | +4.43% | +4.43% / +4.27% | +2.34% / +6.15% |

Across the two profiled layers and both windows per layer, the four changed grids took a summed 21.721 ms on the control and 22.636 ms with both changes. Warp instructions rose from 8.746 to 8.785 billion. The two 16-route gate specializations together went from zero local traffic to 7,483,392 local load sectors and 3,232,768 local store sectors. The largest individual increase came from the 32-route Q5_K gate, from 5.058 to 5.580 ms with zero local sectors in both. Local traffic alone cannot explain the regression. These are diagnostic kernel sums. The complete unprofiled strips determine the decision.

**Reject all three grid changes.** The combined change lost every comparison, ranging from +0.54% to +9.29%. The cheap early exits cost less than the grid-stride implementation on this workload. Keep the original early exits and full list capacity. Neither probe merits a full-request rerun or a change to the [qualification status](PERFORMANCE_GOAL.md#resume-here).

## v172 temporary Q6_K products

[Current-window counts](../benchmarks/v172-ranks.csv) · [Audit](../tools/six172.py) · [Measured stages](../benchmarks/v147-stages.csv) · [Scratch layout](EIGHT_CHUNKS.md#proposed-scratch-layout)

In the 2,232 full eight-chunk Q6_K layer windows of the v147 review, the 16-route down grid took 9.867 summed seconds. Each down weight uses a signed six-bit code multiplied by a signed byte. That integer product fits in 16 bits, including (−32) × (−128) = 4,096. It can be expanded exactly to FP32 before the existing half block scale and accumulation. Storing that integer once might save unpacking work on frequently used experts.

A full 2,048 × 512 plane costs 2 MiB per expert. Preparing all 256 costs 512 MiB per layer. After the [eight-chunk allocations](../src/engine.cuh), the estimated unused part of the attention loan is 33,147,392 bytes at fixed capacity and 46,062,080 at review capacity. That fits 15 and 21 planes respectively before metadata. These are size estimates. The engine has no new allocation. Keep the original compact planes, including for cold experts, short tiles and generation. Do not use the 640 MiB reserve.

For each current layer window, rank experts by the number of 16-route down tiles produced by the actual router. No future routes are needed. Count complete weight plane visits, including the last padded pair when applicable. All 2,137,465 visits reconcile with the published [v145 grouped counts](../benchmarks/v145-groups.csv). The table uses review routes throughout. The 15-plane row applies the smaller capacity limit to the same review.

| Planes | Paired tiles covered | Share | If covered work fell 10%, ms | Preparation, GB | Extra logical reads, GB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 110,186 | 5.15% | 50.87 | 6.60 | 137.20 |
| 4 | 320,948 | 15.02% | 148.16 | 26.40 | 399.64 |
| 8 | 515,604 | 24.12% | 238.02 | 52.81 | 642.02 |
| 15 | 762,980 | 35.70% | 352.22 | 99.01 | 950.05 |
| 21 | 926,618 | 43.35% | 427.76 | 138.62 | 1,153.81 |

The sensitivity assumes equal time per tile and free selection and conversion. Per 256 weights, preparation reads a 210-byte compact block and writes 512 bytes. Each reuse then needs 512 bytes plus the original two-byte scale in place of 210 bytes. Logical bytes exclude transaction granularity and cache reuse. They cannot establish DRAM or PCIe traffic. The estimate excludes the six-chunk remainder and all singleton, short and unpaired work.

**Screen the product before adding a cache.** Compare the existing Q6_K 16-route kernel with an already expanded panel on identical inputs. This gives the expanded layout every advantage by excluding selection and conversion. Require exact results, control instruction parity, opposite orders and measured memory counters. If it wins, include ranking, conversion and all other grids in a full strip test before a request trial. Avoid any future-route oracle or reduced expert set.

## v173 prepared Q6_K products

[Benchmark commands](../benchmarks/README.md#v173-and-v174-q6_k-products) · [Preparation and projection](../tests/prepared_six.cuh) · [GPU code](../benchmarks/v173-instructions.csv) · [Raw timings](../benchmarks/v173-strip.csv) · [Paired results](../benchmarks/v173-summary.csv) · [Compute](../benchmarks/v173-compute.csv)

Can repeating experts amortize the cost of decoding six-bit codes and signed byte scales? Start with an optimistic screen. Expand all 256 down planes once per layer outside the timer. Only the main 16-route grid uses them. The eight- and four-route grids and all gates use the original weights. The test holds two extra 512 MiB buffers. Neither buffer fits the intended engine scratch space. This step tests the arithmetic and memory tradeoff.

For each group of 256 weights, form the exact integer product using the production signed code and scale. The range is −4,064 through 4,096. Arm 2 reads signed shorts. Arm 4 flips the sign bit in storage to encode product + 32,768. Putting the resulting 16 bits into an FP32 mantissa at exponent 23 and subtracting 8,421,376 recovers the exact integer. The activation is still multiplied by the original FP16 block scale in FP32 before accumulation with this integer. Retain the original feature order, XOR reduction and rank scatter.

v173 and v174 use the [v151 harness](../tests/group_span.cu) and match all 16 control kernels used in v147. Test real model weights at layers 16, 23, 24, 25, 32 and 39, the frozen review router choices at five offsets and six constructed boundary distributions. Activations are generated from the seed. Each arm checks all 100,663,296 FP32 output words of each 6,144-position strip and the scratch guards. Two processes use independent seeds 173 and 174, with all six permutations of the three arms twice per timed case. Each event averages three strips. Compare within-case medians across the 12 passes and separately on both sides of the control. Each strip includes list construction, staging, both gate products, activation and all down grids.

| Representation | Faster cases | Median change | Range | Seed 173 / 174 | Control first / candidate first |
| --- | ---: | ---: | ---: | ---: | ---: |
| Signed | 59/60 | −1.14% | −2.28% to +0.04% | −1.20% / −0.97% | −1.24% / −1.05% |
| Offset | 58/60 | −1.43% | −3.20% to +0.57% | −1.51% / −1.31% | −1.27% / −1.56% |

Nsight Compute replayed the six main grids of layers 16 and 25 at offset 130,816. Summed executed warp instructions fell from 8.842 billion to 8.121 billion for signed and 8.309 billion for offset. DRAM reads rose from 1.509 GB to 3.337 and 3.351 GB. Median issue activity fell from 75.28% to 67.15% and 71.03%. No local load or store sectors appeared in these grids. Across those launches, Compute measured 20.331, 20.929 and 20.343 ms respectively. These are profiler samples. The balanced unprofiled strip comparison selected the offset format for a test with preparation inside the timer.

## v174 bounded Q6_K cache

[Selection and conversion](../tests/hot_six.cuh) · [Timing samples](../benchmarks/v174-strip.csv) · [Comparisons](../benchmarks/v174-summary.csv) · [Coverage](../benchmarks/v174-coverage.csv) · [Cost sensitivity](../benchmarks/v174-cost.csv) · [Compute](../benchmarks/v174-compute.csv)

In every eight-chunk window, rank experts by the number of 16-route tiles in the current list, breaking ties by lower expert ID. A warp partitions the original list in order, encoding the plane in the high half of each selected tile index. Prepare up to four or 15 offset planes. Compute selected pairs on those planes and call the unmodified compact kernel on all remaining pairs. Shorter grids keep their original list. No routing decision depends on a future window. The temporary planes expire after the layer window. The comparison keeps all weights on device and does not measure a PCIe saving.

Both schedules and the expert map occupy 10,752 bytes after alignment. The larger layout takes another 30 MiB and leaves 1,679,360 bytes in the fixed-capacity loan, including the 256-byte test guard. This measures scratch fit only. An actual engine build would still have to demonstrate full VRAM headroom. The correctness pass recomputes the ranking and both partitions on the CPU and checks each tile, the scatter results and the guards. The production control is the same as v173. Selection, partition, conversion and all grid launches now enter the strip timer.

Over the 90 distinct timed layer windows, four planes cover 12,616 of 86,141 paired tiles (14.65%) and 15 cover 29,767 (34.56%). The separate [v172 whole-review count](#v172-temporary-q6_k-products) gave 15.02% and 35.70%.

| Planes | Faster cases | Median change | Range | Seed 173 / 174 | Control first / candidate first |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 2/60 | +0.75% | −1.32% to +2.56% | +0.77% / +0.73% | +0.78% / +0.76% |
| 15 | 1/60 | +1.29% | −0.10% to +2.98% | +1.37% / +1.12% | +1.33% / +1.31% |

The all-prepared offset representation saved a median 497.48 µs per strip. Multiply the observed saving in each case by the fraction of 16-route tiles selected there. At equal cost per tile and zero setup cost the medians would be 70.56 and 166.41 µs saved. Including the actual setup and split launches **added** 257.17 and 440.59 µs per strip. Tile locality and grid occupancy may also change. The difference between these figures cannot be charged entirely to ranking or conversion.

### Separating profiler order from cache cost

[Nsight Compute](../benchmarks/v174-compute.csv) · [v173 short trace](../benchmarks/v173-windows.csv) · [v174 short trace](../benchmarks/v174-windows.csv) · [v173 steady trace](../benchmarks/v173-steady.csv) · [v174 steady trace](../benchmarks/v174-steady.csv)

The short Systems profiles always ran the compact control first. On v173 even the unchanged kernels took 33.28 ms in the control and 37.67 ms in the offset arm across six windows. This makes the short captures unsuitable for attributing the small differences in the unprofiled timings. Repeat with the first five timed strips in layer 16 and the same balanced order as the standalone test. Check every launch against the Compute kernel, grid and block. Exclude correctness and warm-up from medians. Each arm gets 60 observations, equally distributed across first, middle and last. Each observation includes three strips.

| Change per strip in µs | Selection and conversion | Main projection grids | Other kernels | Gaps | Whole strip |
| --- | ---: | ---: | ---: | ---: | ---: |
| v173 signed | excluded | −447.44 | +2.18 | −0.33 | −439.52 |
| v173 offset | excluded | −665.54 | +33.32 | +0.29 | −598.71 |
| v174 four planes | +128.46 | +178.21 | −3.00 | +15.72 | +320.42 |
| v174 fifteen planes | +243.80 | +299.95 | −3.21 | +17.30 | +566.18 |

Each column gives the median paired change relative to that executable’s compact control. Medians need not add. Both split projections together cost more than the original grid even when selection and conversion are excluded. Hiding preparation alone would leave a regression on this sample. Keep the single compact grid. Neither screen warrants allocating scratch in the engine or running full requests. Compute Sanitizer reported zero memory errors for both versions on the two sampled layer formats.
