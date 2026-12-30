# Gate input layout and expert retention

The subsequent [v201 live reviews](LIVE_PHASE.md) use the same eviction scores in the actual engine.

[Reproduction](../benchmarks/README.md#v197-gate-input-replay-and-v198-expert-retention) · [Route addressing](DOWN_ADDRESS.md) · [Previous eviction tests](EXPERT_INTERSECTIONS.md)

## v197 moving work into the input stage

The 32- and 16-route gate grids accounted for 18.21 summed seconds in the [v147 review](../benchmarks/v147-stages.csv), including six-chunk remainders. Can one store permutation simplify the lane exchanges in both grids enough to pay for itself on the complete routed operation?

In the [eight-chunk replay](../tests/folded_gate.cuh), each 16-route pair occupies four groups of four values at each feature. The producer exchanges groups within each pair according to feature lane bit 4 or bits 4 and 3. An expert may start at an odd tile, so the producer computes a relative group from the expert offset. An unmatched final tile retains its original layout. The gate and up consumers can then use a fixed register from their partner at the first one or two XOR stages. Down projections see the same activation layout as before. No extra kernel, buffer, reduced precision or uncomputed route is involved.

The [ordered-tree test](../tools/fold_gate197.py) covers both starting parities and paired widths. The CUDA test uses original GGUF weights, the frozen 74-file review's expert IDs and synthetic FP32 inputs. Because atomic insertion can change tile order, each candidate first compares **all gate activations** with a control using its own list. For the final comparison each arm builds its own list and checks all 100,663,296 FP32 words by original token and rank. Only the untimed validation computes reference activations. The measured path builds the lists, stages each input once, runs all gate, up and down grids, and scatters the results.

The ordinary Release build of `spec150.exe` (SHA-256 `3325d09bcab6e64f5aa74731a5aece140f9acb0fe555d5c117efcd8ad43338b8`) matched all 577 v192 SM86 instruction fingerprints in [the dispatch check](../tools/base197.py). Five native model-free tests and 15 Python tests passed.

### Nsight Compute

The [instruction fingerprints](../benchmarks/v197-instructions.csv) retain the 19 original SM86 kernels. The two [Compute profiles](../benchmarks/v197-compute.csv) cover layers 2 and 25 at position 130,816. Each includes three complete 2,048-position windows per arm. The table sums the input stage and the two affected gates. It excludes the unchanged smaller grids and down projection. Zero local load and store sectors were recorded for all three affected grids in every arm. Both Compute Sanitizer runs reported zero errors.

| Gate | Folded stages | Input µs | 32 routes µs | 16 routes µs | Total µs | Warp instructions, millions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 0 | 883.97 | 10377.44 | 1646.27 | 12907.68 | 4686.88 |
| Q4_K | 1 | 896.90 | 10388.32 | 1644.51 | 12929.73 | 4674.24 |
| Q4_K | 2 | 888.64 | 10357.66 | 1642.21 | 12888.51 | 4650.42 |
| Q5_K | 0 | 961.22 | 10813.28 | 1604.45 | 13378.94 | 4845.89 |
| Q5_K | 1 | 892.51 | 10865.02 | 1597.70 | 13355.23 | 4812.31 |
| Q5_K | 2 | 895.81 | 10861.28 | 1597.50 | 13354.59 | 4788.48 |

The two-stage change removed 0.78% of instructions on Q4_K and 1.18% on Q5_K. Issue activity on the dominant 32-route grid fell from 66.44% to 65.94% and from 66.69% to 65.27% respectively. Register count stayed at 255 for that grid, 168 for the 16-route grid and rose from 18 to 22 in staging. On Q5_K the main grid got slower even as the three-grid sum improved. Use unprofiled times for the decision.

### Matched strips

Each process tests eight layers at five real route positions and six additional boundary distributions per layer. [Raw observations](../benchmarks/v197-strip.csv) retain each process, seed, position and order. An event times three complete 6,144-position strips after warm-up. Twelve passes per real case put each arm in each slot four times and in front of each other arm six times. [Comparisons](../benchmarks/v197-summary.csv) use the ratio of medians for the same process, layer and position. Negative percentages favor the candidate. The two seeds use the same routes with different synthetic inputs and starting orders.

| Gate | Folded stages | Faster | Median change | Control first | Candidate first | Seed 197 | Seed 198 | Wins on both seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 1 | 23/40 | −0.181% | +0.014% | −0.148% | −0.249% | +0.058% | 5/20 |
| Q4_K | 2 | 23/40 | −0.269% | −0.031% | −0.199% | −0.341% | +0.026% | 6/20 |
| Q5_K | 1 | 24/40 | −0.113% | +0.080% | −0.384% | +0.087% | −0.201% | 8/20 |
| Q5_K | 2 | 28/40 | −0.424% | −0.164% | −0.454% | −0.132% | −0.517% | 10/20 |

The [review estimate](../benchmarks/v197-price.csv) scales the measured span of all 3,534 v147 eight-chunk windows by the median change for each gate/down format pair. The format pairs cover 14, 8 and 16 layers. The calculation assigns no change to singles, six-chunk windows or other work. The medians for each relative order are calculated independently.

| Folded stages | Seed | Estimated saving ms | Control first ms | Candidate first ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 197 | 37.96 | 2.28 | 71.81 |
| 1 | 198 | 13.75 | −69.17 | 50.37 |
| 2 | 197 | 91.49 | 42.05 | 71.50 |
| 2 | 198 | 95.05 | 44.65 | 100.42 |

**Decision.** Reject one stage. Keep two stages available for a future combined experiment, especially on Q5_K. Its estimated saving is under 0.1 s on each seed, compared with a [1.115 s historical sample deviation](PREFILL_REUSE.md#matched-requests) for v147 review prefill. Q4_K reversed between seeds. A separate full-request series would have little power to resolve this change alone. No inferred saving counts toward the goal. The standard benchmark retains its original dispatch.

## v198 independent heat for tool inputs and verification

The [v196 traces](DOWN_ADDRESS.md#v196-expert-transfer-overlap) showed a larger fraction of delays from missing experts while consuming tool results than while verifying proposals. Does a tool turn temporarily displace experts that a reply will need? The [replay](../tools/phase198.py) keeps the original residency state shared across all phases and changes only the ranking of eviction candidates.

* **Control** decays once per batch and credits every assignment.
* **Row aging** decays by 0.999 per position and credits each active expert once per batch, matching v127.
* **Blend** ranks by the sum of the row-aging score and an additional score updated only in the current phase. Each phase keeps its own history while inactive.
* **Split** uses only the current phase's score. Physical slots remain shared. No expert is evicted just for crossing a phase boundary.

All policies start with the original calibration and opening frequencies, the same per-layer capacities and the same expert sizes. A lookup accesses only the current and preceding demands. Stable expert ID order breaks ties. Every selected expert remains resident for the entire batch, including positions that will later be rejected. The original control and row-aging counts must agree with [v127](../benchmarks/v127-retention.csv) for every layer, turn and phase. The first reply has no tool input, so both new policies must match row aging there.

### Cross-check against the observed branches

Use the [v126 route audit](EXPERT_INTERSECTIONS.md#v126-measured-intersections) for each replay and the independent v147 and v192 traces for the delay check. In [the comparison](../benchmarks/v198-branches.csv), a cold layer call needs at least one expert fill. Restrict the input sample to the 75, 93 and 93 batches covered by the known-input ranges. Exclude scalar verification. For the control, **all 920 counts in each trace** matched the number of cold branches that finished more than 50 µs after the resident branch in the corresponding phase, turn, width and layer. This compares counts, without proving a one-to-one match of events or an invariant delay per miss.

| Policy | Cold input calls / fills | Cold verification calls / fills |
| --- | ---: | ---: |
| Control | 2980 / 4020 | 3724 / 4260 |
| Row aging | 2686 / 3559 | 3625 / 4141 |
| Blend | 2655 / 3511 | 3572 / 4072 |
| Split | 2799 / 3713 | 3830 / 4368 |

### Entire review replay

The following [phase totals](../benchmarks/v198-phase.csv) include all short remainders and scalar rounds. GB and MB use decimal units. Positive per-turn differences represent fewer requested bytes than control.

| Policy | Fills | Tool input GB | Verification GB | Total GB | Savings by turn, MB |
| --- | ---: | ---: | ---: | ---: | --- |
| Control | 8972 | 8.612 | 10.162 | 18.774 | 0 / 0 / 0 / 0 |
| Row aging | 8391 | 7.642 | 9.910 | 17.552 | −27.66 / +274.69 / +655.32 / +319.32 |
| Blend | 8256 | 7.532 | 9.742 | 17.274 | −27.66 / +333.54 / +728.20 / +465.63 |
| Split | 8817 | 7.946 | 10.505 | 18.451 | −27.66 / −135.43 / +314.68 / +170.78 |

The blend saved 1,499,709,440 requested bytes (7.99%) versus control and 278,044,672 versus row aging. Its first reply added 27.66 MB. Across the three follow-ups the first eight batches of each input and verification phase together needed 720 fills versus 688 for control and 683 for row aging. This suggests a risk of slower first tokens despite lower total traffic. No hardware counters or latency claims apply to the simulated policies.

**Decision.** Reject split because it increases verification traffic and loses on two turns. Advance blend to an isolated GPU lookup test with row aging and the original control. Pass the phase explicitly, since the last input batch can be a full eight rows and verification can also use width eight. Preserve one physical slot map and independent phase histories across turns. Include phase transitions, scalar lookups, short input remainders, discarded proposals and reset behavior. Compare every per-layer miss count and measure the cost of both score updates before live integration. Keep this separate from the gate experiment.

## v199 and v200 GPU lookup replay

[Reproduction](../benchmarks/README.md#v199-and-v200-gpu-lookup-replay) · [Harness](../tests/lookup_phase.cu) · [Checker](../tools/lookup199.py)

Can the second heat update fit under existing work? Test the ranking separately from any expert payload. The [lookup kernel](../src/residency.cuh) accepts a phase pointer only in these two test builds. Both histories begin with the same prior as global heat. The two extra arrays cost 2 × 40 × 256 FP32 values, **80 KiB**. The physical directory, capacities and active protection are unchanged.

* v199 reads the active phase score after building the demand list.
* v200 issues that read before router selection and the block barriers. The global update, phase update and ranking arithmetic stay the same.

### What the replay covers

Use all 2,696 batches from the v126 audit in order, including rejected drafts. Each batch runs 40 serial, single-block lookups in a CUDA graph selected by width, mode and phase. For the 946 scalar batches, pass the recorded IDs directly. For the rest, assign synthetic logits of 8 through 1 at the eight original expert IDs, with zeros elsewhere. This exercises selection, remapping, partition descriptors and eviction in the same kernel. It does not validate real router logits, expert outputs or sampling.

Before timing, copy the directory and remapped slots back after **every batch**. For each of the 107,840 layer calls per arm, compare the miss count to the independent replay. Verify the full missing list against the pre-lookup slots, every active ID against its remapped slot, unchanged active hits, unique and in-range assignments, capacity, accumulated positions and faults, and frozen inactive histories. All four independent starts passed. Every reset restored the expected per-layer totals. All arms retained the 640 MiB guard. Compute Sanitizer memcheck reported zero errors on the v200 profile pass over all three modes.

| Mode | Control | Row aging | Blend |
| --- | ---: | ---: | ---: |
| Fills every pass | 8,972 | 8,391 | 8,256 |
| Requested payload GB from replay | 18.774 | 17.552 | 17.274 |

The rebuilt ordinary `spec150.exe` (SHA-256 `4c0022e46016c77ffba0a104d67b605a353c763af0158ba010acfae7bbdb7efa`) retained all 577 reference SM86 instruction fingerprints. All five native model-free tests and 15 Python tests passed. The replay targets are excluded from normal builds.

### Lookup cost

Two independent starts per build reverse the order within every round. Each start validates all three policies, warms them once and then covers all six permutations. The [v199](../benchmarks/v199-lookup.csv) and [v200](../benchmarks/v200-lookup.csv) records include validation (−2) and warmup (−1), excluded below. CUDA event intervals span input preparation, graph submission gaps and the lookup kernels. No expert weights move, and no other inference work runs in parallel.

| Build and start | Control median ms | Row aging median ms | Blend median ms |
| --- | ---: | ---: | ---: |
| v199 forward | 344.388 | 343.982 | 358.190 |
| v199 reverse | 344.319 | 343.912 | 358.222 |
| v200 reverse | 346.994 | 346.733 | 346.911 |
| v200 forward | 346.944 | 346.646 | 346.871 |

Across 12 paired rounds per build, the median extra time for blend versus row aging fell from **14.295 ms** (14.132–14.862) to **0.169 ms** (0.095–0.341). Against the control in v200, blend was 0.093 ms faster at the median, ranging from 0.240 ms faster to 0.065 ms slower. The control itself slowed from 344.358 to 346.969 ms between builds. Both control modes pass a null phase pointer, so these tests include the conditional path. A live candidate needs a separate specialization to preserve the existing control.

Independent Nsight Systems captures recorded 323,520 lookup nodes per build. The [v199 trace](../benchmarks/v199-kernels.csv) summed to 342.776 ms for row aging and 357.365 ms for blend. The [v200 trace](../benchmarks/v200-kernels.csv) summed to 346.490 and 346.958 ms. Each capture ran the control first without warmup. Its totals of 371.825 and 346.740 ms illustrate why those traces do not replace the unprofiled comparisons. The sums exclude preparation and gaps. Adjacent serial node timestamps overlapped by at most 160 ns, totaling 960 ns in v199 and 480 ns in v200. These are summed durations, not exclusive request time.

**Decision.** Reject the late read. Retain the early read as the candidate for a separate live comparison. It preserved all 716 avoided fills relative to control and all 135 relative to row aging. It still increases misses near phase changes. Require matched cold and warm TTFT, streaming, tool waits, transfer counters and full sessions before any promotion. No release or claimed end-to-end gain.
