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
