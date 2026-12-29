# Sharing a gate projection across three regular tiles

[Earlier route counts](OPTIMIZATION_ROADMAP.md#v118-three-tile-gate-screen) · [Probe](../src/triple_gate.cuh) · [Strip harness](../tests/group_span.cu) · [Offline checks](../tools/triple119.py)

## Question and controls

A routed expert may have three regular tiles left after processing all full groups of four. On the frozen review this happened 196,623 times. Processing 24 assignments together could decode the same gate and up weights once instead of twice. Pricing by live group counts in the v117 Systems trace suggested 0.495 s of savings before overhead. The price assumes proportional cost per live tile. Test that assumption on complete expert strips.

The existing schedule groups 29–32 assignments, then handles the remainder using width 16, eight and four. The probe changes the case with 21–28 left. It runs the first 21–24 as a single padded width-24 group. Any remaining short tile of one to four still runs separately. All eight routed experts execute. The final pair and single indices for each triple remain adjacent in the original tile list. The new scheduler appends their indices to the corresponding two down lists in matching order. Down still consumes a 16-route panel and an eight-route panel and writes each contribution to its original token and rank. The extra count fits within the original rounded allocation.

Each warp handles two gate and two up rows. [The product](../src/routed_tiles.cuh) keeps the original FP32 accumulator order and XOR reduction. Two 32-lane reductions cover the first 16 assignments. A third reduces the last eight, using upper lanes for up values. The regular width-32 product, short tails and all down kernels stay unchanged.

Each build contains its own v117 control. [v119 instructions](../benchmarks/v119-instructions.csv) and [v120 instructions](../benchmarks/v120-instructions.csv) match v117 on all 30 shared six-chunk kernels. Only the two new width-24 kernels differ between builds. The second build also avoids constructing an error string on every successful CPU finiteness check outside the timed region.

## Measurements

Both binaries use eight layers (2, 7, 16, 23, 24, 25, 32, 39), real packed weights, synthetic FP32 inputs and frozen review expert IDs at five starting positions. A sample averages three executions, each covering two six-chunk windows or 3,072 positions. CUDA events include list construction, staging, gate and up, activation, down and ranked scatter. Ten passes alternate order. Compare the medians of five passes for each order within a process, layer and starting position. The two orders share a process. These are paired strip comparisons, not independent requests.

Each seed also runs seven constructed boundary distributions per layer. The new maximal case gives 192 experts 56 assignments and 64 experts 24 each. All 256 need a triple, and 192 also need a quad. The audit checks list capacities, paired index alignment and all assignment counts from zero to 1,536. Each strip compares 50,331,648 FP32 rank outputs bitwise to its finite control and checks fences. The captured cases run separately under Compute Sanitizer and Nsight Compute on layers 2 and 25 at offset 130,816.

## The register limit changed the result

[First build samples](../benchmarks/v119-strip.csv) · [Paired medians](../benchmarks/v119-summary.csv) · [Compute counters](../benchmarks/v119-compute.csv) · [Revised samples](../benchmarks/v120-strip.csv) · [Revised medians](../benchmarks/v120-summary.csv) · [Revised counters](../benchmarks/v120-compute.csv)

All 384 comparisons of full ranked outputs passed across the four processes. Compute Sanitizer memcheck reported zero errors for all four captured cases. Negative changes below mean less time for the complete strip.

| Build | Gate / down | Faster comparisons | Median | Range | Control first / candidate first |
| --- | --- | ---: | ---: | ---: | ---: |
| v119 | Q4_K / Q5_K | 0/40 | +0.641% | +0.418 to +1.140% | +0.681 / +0.620% |
| v119 | Q4_K / Q6_K | 0/40 | +0.563% | +0.418 to +0.692% | +0.566 / +0.558% |
| v119 | Q5_K / Q6_K | 0/80 | +0.971% | +0.615 to +1.973% | +1.000 / +0.953% |
| v120 | Q4_K / Q5_K | 26/40 | −0.147% | −4.027 to +3.648% | −0.034 / −0.228% |
| v120 | Q4_K / Q6_K | 37/40 | −0.394% | −3.685 to +5.193% | −0.372 / −0.479% |
| v120 | Q5_K / Q6_K | 63/80 | −0.444% | −6.918 to +6.339% | −0.263 / −0.986% |

The initial launch bound requested three blocks of 128 threads per SM. Nsight Compute reported 168 registers/thread. Over the two captured windows, Q4_K residual gate DRAM reads fell from 540.66 to 447.87 MB. Local load/store sectors rose from zero to 5.18 / 5.50 million. Q5_K went from zero to 5.28 / 5.94 million. Residual grid time increased for both formats. Reject this version.

The second build requested two blocks, allowing 255 and 254 registers/thread for the Q4_K and Q5_K triples. Occupancy dropped to 16.4% and 16.5%. Local load and store sectors returned to zero. The residual grids took 1.731 versus 1.724 ms on Q4_K and 1.914 versus 1.876 ms on Q5_K. In the profiler, summed kernel time across the whole strip increased on Q4_K and decreased on Q5_K. The separate event medians favored v120 in both orders on both seeds. Advance v120 to a full-request test. The gains are small relative to earlier request variation. No change to defaults.

## v121 integration

The [engine](../src/engine.cuh) uses the two-block variant only when `--triple-gate` is set. This requires `--quad-gate` and is incompatible with folded Q6_K stores. Only the complete six-chunk prefill windows use the new list. The 640 MiB guard, memory loans, partial windows, generation and rollback settings remain intact. [Code identity](../tools/isa121.py) matched all 508 v117 kernels and all seven additions against the probe. The rebuilt probe matched all 37 recorded fingerprints and passed both memcheck cases.

[Nsight Systems control](../benchmarks/v121-control.csv) · [Trial](../benchmarks/v121-windows.csv) · [Exclusive timeline](../benchmarks/v121-timeline.csv) · [Draw audit](../benchmarks/v121-audit.csv)

The trace checks all 4,750 complete windows in the 192,574-token review. One extra grid per window replaced the two residual grids with three. Copy counts and payloads stayed unchanged, as did the routing and draw records. The 16- and eight-route grids took 59.13 ms more together in v117 than all three residual grids took in v121. However, list construction added 13.94 ms, the unchanged quad grid added 42.12 ms and the down grids added 50.80 ms. The interval from distribution through down grew by 53.36 ms. Exclusive gate time across the sweeps was 23.106 versus 23.108 s. Other projections moved too. The full sweep spans grew from 152.697 to 153.139 s across independent captures. There is little evidence of a large benefit.

## v121 paired requests

[Replies](../benchmarks/v121-trials.csv) · [Attempts](../benchmarks/v121-attempts.csv) · [Settings](../benchmarks/v121-settings.csv) · [Waits](../benchmarks/v121-waits.csv) · [Rounds](../benchmarks/v121-rounds.csv) · [Chunk times](../benchmarks/v121-chunks.csv)

Eight independent starts used one binary with v117 settings, toggling only the new gate. Each fixed start evaluated 150,000 tokens from empty state and used five checkpoint hits. The four-turn review began with all 192,574 tokens and finished at 199,194 occupied tokens. All 40 replies matched the IDs, bytes, stops and task checks. Time columns are means. Model setup is part of load. Cold TTFT begins after setup. Warm TTFT covers the other replies. Wall time includes process startup and exit. Streaming rates pool first-to-last intervals. Follow-up rates include first-token waits.

| Workload and setting | Model s | Load s | Tokenize ms | Prefill s | Cold TTFT s | Warm TTFT ms | Wall s | Pooled tok/s | Minimum tok/s | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed control | 6.063 | 9.130 | 30.87 | 119.227 | 120.535 | 10.52 | 140.481 | 316.684 | 301.362 | |
| Fixed triple | 6.142 | 9.103 | 25.79 | 119.033 | 120.344 | 10.53 | 140.220 | 317.646 | 301.837 | |
| Review control | 6.015 | 7.543 | 110.36 | 157.229 | 158.648 | 1,671.80 | 199.243 | 193.268 | 182.221 | 149.427 |
| Review triple | 6.009 | 7.451 | 96.74 | 156.321 | 157.738 | 1,665.39 | 198.291 | 193.476 | 182.597 | 149.612 |

| Order | Control / triple prefill s | Saved prefill s | Saved TTFT s | Saved process s | Triple minus control SM clock |
| --- | ---: | ---: | ---: | ---: | ---: |
| Review, triple first | 156.909 / 155.056 | +1.853 | +1.855 | +2.101 | +17.40 MHz |
| Fixed, control first | 119.172 / 119.254 | −0.083 | −0.089 | +0.095 | +0.54 MHz |
| Fixed, triple first | 119.283 / 118.812 | +0.470 | +0.471 | +0.427 | +4.87 MHz |
| Review, control first | 157.549 / 157.585 | −0.036 | −0.036 | −0.198 | −2.35 MHz |

The mean prefill differences favored the candidate by 0.194 and 0.908 s. The first process won on prefill in every pair. The largest review change coincided with a 17.4 MHz clock advantage. The reversed review lost time on two of three sweeps. Both arms cleared the fixed throughput gates this time, though the earlier [v117 comparison](INJECTED_MIXER.md#v117-paired-requests) had one miss on each arm. The slowest candidate 64-interval windows reached 223.52 tok/s fixed and 121.71 on review. The worst review follow-up TTFT was 1,764.53 ms control and 1,748.30 ms candidate.

Review counts stayed at 2,085 accepted of 3,012 proposed, 615 rollbacks and 2,429 rounds. There were 1.857 visible intervals per round on review and 4.191 fixed. The candidate averaged 20.483 s verifying and 2.702 s drafting on review. Requested expert and KV bytes remained 18.774 and 3.649 GB respectively. The [1,833 narrow rounds](../benchmarks/v121-targets.csv) used 13.070 s of profiled GPU time.

[Hardware](../benchmarks/v121-hardware.csv) peaked at 23,475 MiB device usage with at least 66.68 GiB available host memory. Both arms kept at least 753.33 MiB free at fixed reply boundaries and 877.33 MiB on review. PCIe ran at Gen3 ×8 with peak sampled RX/TX of 11,118,359 / 1,359,082 KiB/s. [Power samples](../benchmarks/v121-power.csv) averaged 298.96–303.29 W and 99.72–99.80% GPU activity during prefill. [Software thermal slowdown](../benchmarks/v121-clock-summary.csv) was present in 2,121 of 2,137 prefill samples. No power or clock controls changed.

**Decision.** Leave `--triple-gate` off. The small strip gains did not repeat in both orders on either opening. Keep v117 settings for new prefill experiments, v105 as a development comparison and v57 qualified. No held-out workload was used to choose these settings.
