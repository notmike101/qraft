# Performance on the RTX 3090

[Recorded rates](../README.md#benchmarks) · [Protocol and raw data](../benchmarks/README.md) · [Architecture](ARCHITECTURE.md) · [Paired warp test](PAIRED_WARPS.md)

[v223 long-context preview](JOINED_DRAFT.md) passed the six overnight thresholds. Fresh prefill averaged 116.728 and 154.445 seconds, fixed pooled 317.766 tok/s with a 301.403 minimum, and review reached 194.003 tok/s with 149.777 on follow-ups. The complete configuration improved process time against v147 in both orders. The draft change alone did not.

[v222](TAIL_SWEEP.md) removed 12.65 GB of exposed review tail transfers. Mean prefill fell to 116.978 and 154.853 s. One fixed reply at 299.265291 tok/s prevents release.

[v221 independent qualification](QUALIFICATION.md) matched outputs on 156 turns across seven workloads. All 12 fixed replies cleared 300 tok/s. Mean review prefill missed the 155 s gate by 0.592 s. Keep v220 experimental.

[v220](STAGED_DRAFT.md#matched-requests) passed the six Dec 30 timing thresholds in development. Its mean fresh times were 116.778 and 153.772 s. All 12 fixed replies exceeded 300 tok/s and pooled 318.416. The review reached 194.109 tok/s and follow-ups 149.879. Freeze for independent validation.

[v219](COMBINED_RECURRENT.md#eight-independent-starts) cut mean fresh prefill to 117.796 and 154.463 s. All four pairings improved through exit. Review and follow-up rates were 192.655 and 148.949 tok/s. Fixed throughput reached 315.595 tok/s with 10/12 replies above 300. Retain v57 as qualified.

[v218](COMBINED_RECURRENT.md#matched-requests) saved 0.877 s on mean 150K prefill against matched v147, with 316.161 tok/s fixed and 192.753 tok/s review. One fixed reply reached only 299.134 tok/s and the second review lost time. Keep it experimental.

[v216 and v217](LANE_DELTA.md#v216-recurrent-block-sizes) saved a median 7.05% on complete recurrent replay steps using a packed 64-thread reader. Only about 0.51 s is projected across the full review. [v214 and v215](NARROW_DECISIONS.md) measured long projection reuse distances and rejected four draft skip policies. No new full-request result or change to v57.

[v210 through v213](PREFILL_HEAT.md) tested four empty-state v147 reviews and replayed nine Q8 panels per experiment. An extra 90 s idle saved only 0.575 s of prefill on average. Sharing conversions across disjoint input groups doubled projection latency. The layout alone reproduced the loss. Keep the original four-warp input sharing. A two-dimensional layout projected at most 1.22 s at equal issue rates, below the 1.72 s control sample standard deviation. No qualification or hardware changes.

[v208 and v209 paired experts](PAIRED_STAGE.md#independent-requests) cut fixed prefill from 120.124 to 119.668 s across two pairs. Review prefill moved from 158.585 to 157.288 s on average but regressed 0.996 s in reverse order. Review streaming reached 192.482 tok/s, follow-ups 148.891 and fixed generation 314.910 with two replies below 300. All 40 replies matched the frozen outputs. Leave the experiment off by default.

[v206 and v207 paired Q6_K scales](Q6_PAIRS.md) reduced median time across complete routed strips by 1.545%. The unrolled kernel won all 60 pooled cases and 117 of 120 relative-order comparisons. The projected 0.373–0.406 s saving needs validation in real requests. No production change.

[v202 through v205](Q8_LOOP.md) localized Q8 loop stalls and tested six ways to change the schedule. None earned a production change. A separate four-process replay of the strongest eight-group variant projected 0.232–0.279 s more summed kernel time across the v147 and v192 traces. These tests provide no new request measurements.

[v201 live phase aging](LIVE_PHASE.md) reduced requested expert payload by 7.99% and improved follow-ups from 148.651 to 150.009 tok/s against v147. Both orders passed exact checks on the four-turn review. Two fixed starts on the ordinary path pooled 315.241 tok/s with a minimum of 300.331474. Keep the 80 KiB policy opt-in and hold release.

[v199 and v200](GATE_INPUTS.md#v199-and-v200-gpu-lookup-replay) reproduced the exact expert miss counts on the GPU. Reading the phase score early reduced the median extra lookup cost versus row aging from 14.295 ms to 0.169 ms across the entire replay. The control also slowed by 2.61 ms across builds. Actual PCIe traffic and end-to-end latency remain unmeasured for the blend.

[v197 gate inputs and v198 expert retention](GATE_INPUTS.md) produced two separate leads. Two-stage input folding projects a 91–95 ms review saving on the eight-chunk grids. The blended retention replay requested 1.50 GB less expert data but increased fills early in follow-ups. Neither has measured end-to-end gains. Keep the last matched results and qualified configurations.

[v194–197 expert work](DOWN_ADDRESS.md) isolated about 10 s of Q6_K down products in each review. Two prepared addressing formats failed to improve full routed strips consistently. Missing-expert work finished more than 50 µs after resident work in 28.54% of multi-position tool-input layer calls and 6.27% of multi-position verification layer calls. These findings leave the matched request results unchanged.

[v192 combined prefill](PREFILL_REUSE.md#matched-requests) saved 0.587 s on average at 150K and 0.421 s on the 192,574-token review against matched v147. The reverse review lost 1.025 s. Fixed generation reached 317.031 tok/s with all 12 above 300, review 193.057 and follow-ups 149.371. Keep the flag opt-in. The [compiler audit](PREFILL_REUSE.md#v193-compiler-exposure) narrowed the prefill impact of the rejected build to one active index kernel.

The [v191 layer-zero projection](FIRST_ROWS.md) saved 0.495–0.515 s across the 751 grouped review chunks in isolation. All-unique inputs were slower. [v189 graph replay](FOLDED_MIXER.md#v189-residual-mixer-graph-replay) projects 0.250 s per review across both mixer paths, superseding v188. [v190 shared experts](SHARED_STRIP.md) project another 0.101–0.125 s. The combined request test above supersedes these isolated estimates.

[v187–188](FOLDED_MIXER.md#v188-four-stage-folding-in-the-up-projection) reduced complete mixer time by 1.78% at 256 positions and 2.18% at 240. The projected 0.282 s per review includes signed conversion. Retain the adjacent-pair test for combination with a larger gain. No end-to-end change measured.

[v183–186](GATE_REUSE.md) found 618,396 pairs of 32-route panels within the eight-chunk windows. Six ways to reuse decoded gate weights missed the full-strip performance threshold. Preserve v147 dispatch. The v179 measurements below remain the latest matched requests.

[v180–181](VERIFICATION_TRACES.md) measured every target verification round in both fixed traces and the review. Reordering expert gate blocks helped wider batches but the estimated recovery on the second fixed reply was under 2 ms. [v182](PROJECTION_ISSUE.md#v182-sharing-scales-across-exponents) priced sharing Q8 products across exponents. The modeled 64-row schedule lost after communication and decisions. These studies leave the last matched comparison unchanged.

[v179](SIGNED_PROMPT.md#v179-paired-requests) combined signed byte conversion and four folded reduction stages. Fresh prefill at 150K fell from 118.418 to 117.776 s against matched v147 settings. The review fell from 156.060 to 153.919 s with one reverse-order loss. Fixed throughput fell from 316.739 to 313.359 tok/s with three replies below 300. Review streaming reached 192.982 tok/s and follow-ups 149.308. Keep the option experimental. The [reply audit](SIGNED_PROMPT.md#why-the-fixed-floor-failed) identifies the narrow margin on the second fixed reply. The [mixer read schedules](FOLDED_MIXER.md#v176-loading-residuals-before-the-barrier) also failed the standalone tests.

[v173 and v174](WEIGHT_AND_GRID.md#v173-prepared-q6_k-products) tested precomputed Q6_K products. With all planes ready, offset products cut median strip time by 1.43%. Selecting and preparing four or fifteen planes per window increased time by 0.75% and 1.29%. [v175](FOLDED_MIXER.md#v175-doubling-the-mixer-tile) reduced DRAM reads with wider mixer tiles and lost all 48 comparisons. These standalone tests leave v147 as the development control and v57 qualified.

[v170](NARROW_INPUTS.md#v170-expert-gate-and-up-projections) replayed 320 expert inputs from the four-turn review. All three cache policies lost at both narrow widths. [v171](PROJECTION_ISSUE.md#v171-packing-four-output-rows-together) packed Q8 weights across output rows. Even the cheapest layout added 0.90% median product time. [v172](WEIGHT_AND_GRID.md#v172-temporary-q6_k-products) measured how often selected Q6_K experts could reuse temporary products. These are offline results. The last paired requests remain v169.

[v169](SIGNED_PROMPT.md#v169-matched-requests) tested signed prefill with streaming verification. The instrumented review saved 0.934 s of exclusive Q8 time. Both reverse-order comparisons lost wall time. Fixed generation averaged 314.590 tok/s pooled, and review streaming reached 193.419. Keep the existing development and release choices. The [GitHub releases](https://github.com/notmike101/qraft/releases) identify the qualified build and four opt-in prefill milestones.

[v165–166](PROJECTION_ISSUE.md#v165-and-v166-packed-code-loads) rejected cache hints for wide Q8 code loads. All alternatives ran slower than the production control. [v167](SIGNED_PROMPT.md#v167-loop-unrolling) found that requesting eight iterations produced the same machine instructions as four. Smaller unrolls regressed. [v168](PREFILL_GRAPHS.md#v168-graph-setup-for-remainder-windows) measured only 21 ms without GPU activity during roughly 13 s of six-chunk graph setup in two review traces. No default changed.

[v163 and v164](FOLDED_MIXER.md#v163-packing-the-last-four-output-columns) screened six block placements for a projection with 8.849 summed seconds in v162. Packing the last four outputs, sharing weight rows and grouping blocks by activation tile all lost on complete mixer timings. Keep the original grid. No engine flags changed.

[v162](TEN_CHUNKS.md#v162-matched-requests) paired ten versus eight chunks while holding streaming verification on. The fixed mean fell from 117.308 to 116.622 s and the review from 153.896 to 153.099 s. The reverse review lost 0.850 s through exit. Fixed streamed at 316.355 tok/s with one of twelve replies below 300. Review streaming reached 193.832 tok/s and follow-ups reached 149.938. Keep ten chunks experimental. [Transfer timing](../benchmarks/v162-overlap.csv) located most of the change in exposed H2D in the first sweep. The number of bytes stayed constant.

[v158–161](NARROW_INPUTS.md) captured real target inputs, replayed 776,448 exact FP32 outputs and measured streaming code loads in complete requests. Width-two verification improved in all four comparisons. Review streaming reached 193.941 tok/s and follow-ups 150.068. Fixed generation cleared both timing thresholds. Overall process duration improved in three pairs and regressed in the reverse review. Keep the switch opt-in. [v159](PROJECTION_ISSUE.md#v159-accounting-for-64-row-reuse) charged movement and barriers against sharing Q8 products across 64 rows. Its projected saving fell from 3.12 s to 0.405 s before selection costs.

[v154](TEN_CHUNKS.md#v154-matched-requests) integrated ten chunks and reduced prefill, TTFT and process time in each of the four unprofiled pairs. Mean prefill reached 117.402 s and 153.385 s. Review streaming reached 193.435 tok/s, with 149.660 on follow-ups including waits. Fixed pooled 316.980 but seed 17 missed 300 twice. Preserve v147 for development. [v155](EXPERT_INTERSECTIONS.md#v155-redistributing-expert-slots) found more requested bytes after all three changes to layer allocation. [v156 and v157](PROJECTION_ISSUE.md#v156-exact-scale-reuse) found little modeled benefit from four-row scale reuse after accounting for selection.

[v151](EIGHT_CHUNKS.md#v151-testing-a-wider-q6_k-down-projection) increased median routed-strip time by 2.988% and 0.975% when widening Q6_K down to 32 routes with two or four output rows. [v152–153](TEN_CHUNKS.md) retained the original arithmetic and increased the window to 2,560 positions. Ten chunks won all 80 strip comparisons, saving 1.677% on median. See the full-request measurements above.

[v149](SIGNED_PROMPT.md#v149-matched-requests) saved 0.313 s fixed and 2.070 s review prefill on average versus the same binary running v147 settings. Review process savings ranged from 0.171 to 3.580 s. Both arms missed the individual fixed threshold on seed 17. Review streaming was 193.408 tok/s and follow-ups 149.592 for signed conversion. [v150](AGENT_ROUNDS.md#v150-what-can-width-selection-save) estimates 16.867–16.901 s of review verification with hindsight against a 15.037 s streaming budget. Keep the existing scheduler and v147 comparison path.

[v148](COMPACT_ATTENTION.md#v148-matched-requests) measured the compact attention pair on v147. The changed intervals saved 1.392 s but full profiled sweeps grew 1.994 s. The independent review pairs saved 4.183 s then lost 0.227 s through process exit. Keep the v147 control. All 12 fixed v148 replies cleared 300 tok/s, with 316.937 pooled and 301.763 minimum.

[v143](COMBINED_PREFILL.md) combined compact selection, bounded attention values and signed Q8 projections. Against v131 settings, unprofiled prefill improved by 1.223 s fixed and 2.140 s review on average. The profiled sweep difference was only 0.039 s. Keep the order split and temperature evidence. Seed 17 fell below 300 tok/s once per arm. [v144](DRAFT_ALTERNATES.md) found no estimated net gain from exchanging the last proposal for an alternate earlier in the draft. [v145–146](EIGHT_CHUNKS.md) moved from a 1.001 s modeled routed opportunity to 80/80 faster full-strip comparisons across two seeds. [v147](EIGHT_CHUNKS.md#v147-integration) reduced exclusive routed time from 43.072 to 41.741 s across two separate Systems traces with identical input, route and draw records. Unaffected Q8 time also fell 0.506 s. The [four unprofiled pairs](EIGHT_CHUNKS.md#matched-requests) saved 1.062 s fixed and 1.449 s review prefill on average. Both orders improved TTFT and process duration. All 12 fixed replies cleared 300 tok/s. Use eight chunks for development. Preserve the smaller v131 comparison.

[v139](LIVE_GATE.md#v139-shorter-k-loops) lost all shorter-loop comparisons. [v140–142](SIGNED_PROMPT.md) changed how the large Q8 projections convert the second signed byte. Across 60,080 calls the three products saved 0.678 summed seconds. Exclusive Q8 saved 0.702 s, with 0.741 s less across the three sweeps. Eight unprofiled starts saved an average 0.533 s fixed and 1.718 s review prefill. Both orders improved TTFT and process time, but the larger review gain coincided with 30.51 MHz higher mean SM clock. The candidate scored 316.737 tok/s pooled with only 11 of 12 fixed replies at 300 or higher. Keep `--signed-prompt` opt-in and v131 as the development control.

[v132–133](VALUE_QUADS.md) regressed after the integrated dense branch raised register use to 181 per thread. [v134–137](COMPACT_ATTENTION.md) brought it back to 128 and added exact shared-memory selection with a full-row fallback. The split and selector saved 1.486 exclusive seconds together. Three profiled sweeps saved 0.952 s. Eight fresh unprofiled starts showed 0.630 s less fixed prefill and 1.843 s less review prefill on average. The second review process lost 0.100 s despite improved TTFT. Keep v131 for development comparisons. No change to v57.

[v130 and v131](VALUE_PAIRS.md) paired adjacent values in sparse attention while retaining FP32 accumulation order. Time in attention splits fell by 3.264 exclusive GPU seconds in the review traces. Cold requests saved 1.47–1.77 s fixed and 2.14–5.54 s on review. The candidate averaged 117.544 and 154.249 s of prefill and passed the fixed throughput gates. Generation remained essentially unchanged. [All eight independent starts](../benchmarks/v131-trials.csv) used the same executable with row aging disabled.

[v124 and v125](LIVE_GATE.md) lost on the main 32-route gate. The [v126 review audit](EXPERT_INTERSECTIONS.md) identified 8.612 GB of expert fills in the tool inputs and 10.162 GB in generation. [v128](EXPERT_INTERSECTIONS.md#matched-reviews) combined row aging with separate cold gates, reproduced every layer's predicted fill count and saved 115–193 ms across follow-ups in each independent pair. Keep the combination opt-in. The [resident-round study](EXPERT_INTERSECTIONS.md#v129-verification-with-resident-experts) shows that greater route sharing still matters after excluding all rounds with expert fills.

The [three-tile gate](TRIPLE_GATE.md) eliminated spills in v120 and won 126 of 160 strip comparisons. In v121, residual grids saved 59 ms but the complete routed interval grew by 53 ms across the profiled review. In clean requests the first process won all four prefill pairs. Both settings cleared the fixed gates and all 40 replies matched. Leave the option disabled. [Moving 192 shared projections to the CPU](SHARED_CPU.md) won 137 of 160 direct comparisons and only 13 of 160 with graph replay. The traces show a late return despite early CPU completion. Neither experiment changed the qualified configuration.

The [v116 probe and v117 integration](INJECTED_MIXER.md) combined attention updates with FFN normalization, eliminating 30,040 launches. The complete affected sequence saved 0.396 exclusive GPU seconds. Paired unprofiled prefill saved 0.368 s fixed and 1.473 s on review. The reverse review saved only 0.054 s of process time. One fixed reply fell below 300 tok/s. Keep v117 experimental. The [narrow verification audit](AGENT_ROUNDS.md#v117-narrow-verification-costs) corrects the earlier expert-down grouping. The [v118 route study](OPTIMIZATION_ROADMAP.md#v118-three-tile-gate-screen) prices a possible 24-route gate before implementation.

The [v114 folded mixer](FOLDED_MIXER.md#v114-paired-requests) removed 120,160 launches across the profiled sweeps. The isolated mixer improved by 11.81% at 256 positions. Exclusive mixer time in the engine fell by 1.913 s. Matched unprofiled prefill improved by 1.527 s at 150K and 2.245 s on review. The v114 means were 119.387 s and 157.244 s. Keep v105 as the comparison control because one fixed reply missed 300 tok/s. [v115 draft reuse](AGENT_ROUNDS.md#v115-reusing-unused-draft-positions) added 39–47 target rounds on review and remains offline.

[v112 integrated Q6_K gate stores](ROUTE_FOLD.md#v112-paired-requests) saved 0.298 s inside the eligible profiled windows. The whole-request changes reversed with order on both workloads. Pooled fixed throughput was 316.948 tok/s with a 299.663 minimum. Review throughput reached 193.691 tok/s and follow-ups 149.861. [Narrow verification](AGENT_ROUNDS.md#rechecking-narrow-targets-after-v112) still consumed 13.073 s of GPU time. Keep this switch experimental.

The [v109–111 expert down experiments](ROUTE_FOLD.md) preserved all ranked outputs in 3,072-position strips. v111 saved a median 0.794% on Q6_K across 120 comparisons, with no wins large enough to support a Q5_K change. Two v110 control hashes differed, so those timings were excluded and the corrected screen was repeated. Pricing v111 against the v105 Systems trace gives 0.205–0.215 s of possible review savings. This estimate does not change the measured request rates.

[Packing recurrent query and key components](LANE_DELTA.md) reduced the profiled 22,530-step interval by 1.044 s. The v108 trial averaged 119.939 s at 150K and 157.501 s on the 192,574-token review. Both fixed prefill pairs improved. The review saved 2.498 s in one order and lost 0.235 s in the other. All four pairs reduced process time, with as little as 0.066 s saved in the reverse review. All 40 replies matched. Fixed generation cleared 316 tok/s pooled and 300 on all 12 candidate replies. The review reached 193.553 tok/s and follow-ups 149.828. Keep v105 as the development control.

[Parallel recurrent preparation](PARALLEL_TAPS.md) reused Qraft’s verifier kernel for complete prefill chunks. Across eight fresh starts, the candidate reduced both cold prefill and wall time in every pair. Mean prefill fell to 120.501 s fixed and 158.465 s on review. This is 22.7% and 24.4% below v57, respectively. The isolated v105 change saved 0.90% and 1.09% against matched controls. Fixed generation passed both speed gates. Review and follow-up generation still missed their targets. Keep v105 experimental.

[v99 paired tests](INDEX_REUSE.md#v99-paired-requests) averaged 120.304 s for 150K and 159.330 s on the review. The same executable with the flag off averaged 120.900 s and 161.181 s. The fixed result improved in both orders. One review pair lost and the other included CPU file hashing. Keep the four-key scorer opt-in. All 40 replies matched. v57 remains qualified. [Expanding Q8 weights and shrinking routed grids](WEIGHT_AND_GRID.md) both regressed.

The [v103 selector](QUERY_JOIN.md#paired-requests) cut 0.353 s from the profiled score-to-attention path. In eight independent unprofiled starts, it saved 0.227 s at 150K and averaged 159.361 s on the review. One review order regressed by 0.476 s. All 40 replies matched. The candidate passed fixed generation gates and missed both agent gates. Keep the selector opt-in.

[v93 through v96](QUERY_LOCALITY.md) measured real sparse selection overlap and tested six group sizes. At 16 queries the median time changed by −0.007% and the sign reversed by run order. Larger groups regressed despite lower DRAM reads. No new executable advanced to request qualification.

[v92](BALANCED_GATE.md) separated gate block size, shared inputs and L1 prefetch with balanced timing order. All three variants lost on median strip time for both formats. The [new view of v89](../benchmarks/v92-exposure.csv) separates individual Q8 shapes and routed grid costs from overlapping kernels and copies. Use the [restart objective](PERFORMANCE_GOAL.md#restart-objective) to continue.

[v90](PROJECTION_ISSUE.md) measured the three largest projections on real inputs. [v91](SHARED_GATE.md) tested four shared-memory gate variants. The strongest candidate's timing reversed with run order. Neither study supplies a replacement for v89. The [verification and tool-input study](AGENT_ROUNDS.md) separates differences in selected width from acceptance within each width and measures follow-up costs using the same session.

The [v89 packed mixer](PACKED_NORM.md) reduced mean cold prefill from 122.820 to 121.734 s at 150K and from 161.553 to 160.163 s on the 74-file review. Full process times fell from 144.219 to 143.005 s and 203.818 to 202.403 s respectively. All four pairs saved prefill time. Review savings ranged from 0.243 to 2.536 s. The new mixer remains experimental because pooled and minimum fixed generation missed their targets and coding throughput remains short of 300 tok/s. See the [paired reproduction](../benchmarks/README.md#v86-through-v89-down-projections-and-residual-mixing). The separate [v87 Q6 test](FORMAT_DOWN.md) showed inconsistent results and stays disabled.

The [v85 study](QUAD_ROUTES.md) compares the wider expert gate against the [v82 paired schedule](COMPACT_DOWN.md) inside one executable. It includes all eight fresh starts, failed memory checks from the investigation, checkpoint transfer costs and profiler evidence. The experimental gate shortened both prompt and full-session time. Streaming changed little and two fixed replies missed the minimum. Keep v57 as the qualification reference.

The [v78 comparison](FOLDED_Q8.md) reports all eight independent starts and separates the two folded products from the complete request. See the [current goal](PERFORMANCE_GOAL.md) for remaining gaps and the frozen qualification procedure.

## Where the streaming time went

All stages below used the same 150,000-token coding fixture. A row represents a whole build and may combine several changes. Small differences can reflect ordinary clock and timing variation. The [full history](../benchmarks/history.csv) includes regressions and side experiments.

| Build | Pooled visible tok/s | Mean prefill | Main experimental change |
|---|---:|---:|---|
| v4-slim | 152.68 | 198.96 s | Scalar generation with resident expert caching and a paged prefix |
| v6 | 174.59 | 202.33 s | BF16 proposal model, target feature taps, grouped verification and graph replay |
| v8 | 199.51 | 200.23 s | Fused residual work, draft vocabulary informed by the prompt, grouped expert products |
| v10 | 214.74 | 185.65 s | Fused routing, grouped sparse attention, wider prefill sweeps |
| v14 | 218.72 | 169.49 s | Batched dense prefill, CPU weight packing, protected experts, joint gate and up projections |
| v18 | 230.31 | 169.23 s | Grouped draft queries, overlapping expert transfers, confidence and cost based verification widths |
| v23 | 241.14 | 162.84 s | Shared projection launches, page filtering and interleaved expert work |
| v25 | 247.60 | 163.13 s | Reuse activations across four output rows per warp |
| v29 | 255.09 | 163.62 s | BF16 draft Tensor Core kernels and packed arithmetic improvements |
| v30 | 259.92 | 162.83 s | Signed six-bit layouts for expert and vocabulary projections |
| v32 | 265.57 | 162.38 s | Distributed warp sums and TF32 draft attention |
| v33 | 270.11 | 158.51 s | [Q4 gate and Q8 panel reductions](REDUCTIONS.md) |
| v37 | 271.91 | 157.79 s | [Tiled residual normalization](TILED_NORM.md) |
| v38 | 273.07 | 157.33 s | [Group three positions per expert](THREE_POSITIONS.md) |
| v39 | 273.69 | 157.24 s | [Use fewer shifts for wide expert gates](SHIFT_GATE.md) |
| v40 | 277.87 | 157.62 s | [Share activations across vocabulary rows](TILED_HEAD.md) |
| v41 | 278.40 | 157.57 s | [Q8 projection kernels for selected batch widths](Q8_ROWS.md) |
| v42 | 281.88 | 156.87 s | [Shared keys in sparse index scoring](INDEX_PANEL.md) |
| v43 | 286.07 | 156.41 s | [Batched FP32 router and shared down projection](EXPERT_PANELS.md) |
| v44 | 286.53 | 157.78 s | [Concurrent resident and missing gates](COLD_GATES.md) |
| v45 | 293.12 | 156.67 s | [Select draft vocabulary rows by source frequency](SOURCE_RANKS.md) |
| v46 | 296.26 | 155.13 s | [Rotate DeltaNet state and borrow future KV rows](STATE_BANKS.md) |
| v47 | 298.23 | 156.17 s | [Reuse BF16 embedding weights across positions](PLE_ROWS.md) |
| v48 | 299.05 | 155.44 s | [Use smaller warp tiles for four residual gates](MIX_ROWS.md) |
| v49 | 301.28 | 156.13 s | [Adjust the price of verifying additional positions](VERIFY_COSTS.md) |
| v50 | 304.46 | 155.69 s | [Queue rollback and score four draft candidates per vector](QUEUED_REPLAY.md) |
| v51 | 307.97 | 155.44 s | [Write DeltaNet projections directly to the journal](DIRECT_JOURNAL.md) |
| v52 | 309.47 | 156.39 s | [Prepare CUDA graphs during expert placement](GRAPH_SETUP.md) |
| v53 | 312.59 | 155.36 s | [Specialize short gates and vectorize wide gate inputs](SHORT_GATES.md) |
| v54 | 314.40 | 155.75 s | [Redistribute the prompt KV pages across attention layers](PAGE_BUDGET.md) |
| v55 | **315.50** | 155.43 s | [Expand the source-ranked draft table to 26,624 rows](DRAFT_COVERAGE.md) |
| v56 | 312.55 | 156.64 s | [Reprice draft verification for the slowest replies](BATCH_COSTS.md) |
| v57 | 316.32 | 155.85 s | [Pack matrix inputs at their producers and reduce attention peaks in parallel](PACKED_ACTIVATIONS.md) |

The twelve replies took 27.84 seconds of streaming on v4-slim, 24.34 on v6, 16.35 on v30, 16.00 on v32, 15.73 on v33, 15.63 on v37, 15.56 on v38, 15.53 on v39, 15.30 on v40, 15.27 on v41, 15.08 on v42, 14.86 on v43, 14.83 on v44, 14.50 on v45, 14.35 on v46, 14.25 on v47, 14.21 on v48, 14.11 on v49, 13.96 on v50, 13.80 on v51, 13.73 on v52, 13.60 on v53, 13.52 on v54, 13.47 on v55, 13.60 on v56 and 13.44 on v57. Faster verification accounts for much of the improvement after v6. The number of target rounds actually grew from 1,064 in v6 to 1,090 in v32. Time per verification fell from 19.55 ms to 12.78 ms.

The step from v30 to v32 saved about 0.35 seconds across those twelve replies. Most of that change came from drafting, which fell from 1.894 to 1.638 ms per round. The prefill difference of 0.45 seconds falls within the 1.44-second spread of the two v32 trials.

A single restart of the v32 control reached 270.19 tok/s with a 157.50 s prefill. The two v33 starts bracketed that rate at 270.81 and 269.42 tok/s. Both changes apply during verification, so the faster prefill compared with historical v32 cannot be attributed to the reductions. [Paired saved-prefix tests and Nsight results](REDUCTIONS.md) give a closer comparison.

The [v38 comparison](THREE_POSITIONS.md) saved 20.52 ms in width-three verification across both fresh starts and their ten prefix hits. The total streaming time fell by 66.71 ms. The unchanged widths also ran faster, so the full 0.43% increase cannot be assigned to the new kernel. The [breakdown by width](../benchmarks/v38-widths.csv) shows that width eight consumed 5.44 seconds of target verification across twelve replies.

The [v39 wide gate](SHIFT_GATE.md) reduced the measured streaming time by 35.25 ms over all twelve replies. The isolated gate was faster at every tested width and offset. Fresh process A improved by 1.57 tok/s over the corresponding v38 run, while process B lost 0.32 tok/s. The kernel remains optional.

## What the profilers measured

NVIDIA Nsight Systems captured four verification rounds for each configuration using 32,768 draft rows to leave tracing headroom. Regular throughput measurements use 65,536. Kernel durations can overlap. The sums below describe the captured work and cannot be added directly to predict request latency.

| Summed kernel time | Control flags | Both v32 changes |
|---|---:|---:|
| Draft attention including normalization | 1.490 ms | 0.556 ms |
| Expert down projections, 160 calls | 5.612 ms | 5.411 ms |
| Target output projection, four calls | 3.069 ms | 3.470 ms |
| Expert bank and KV cache | 4.061 ms | 4.072 ms |
| Entire capture span | 63.718 ms | 62.932 ms |

[Systems trace summary](../benchmarks/v32-traces.txt) includes explicit CUDA copies. Mapped host-memory accesses can occur outside those copy calls.

Nsight Compute replayed two Q6 down projections. Each thread still used 96 registers. Theoretical occupancy was 41.67% and achieved occupancy was 37.19–37.94%. The draft score and value kernels reached 52.04% and 55.19%. The [warp reduction](../src/warp_finish.cuh) sped up these expert products without reducing the measured register count.

### Sharing scale conversion within a warp

[Broadcasting expert coefficients](LANE_SCALES.md) matched all gate outputs. All 13 variants were slower at widths four, six and eight. Nsight Compute measured much more time waiting for the memory input/output instruction queue.

## How much of a graph launch is tracing overhead?

The v33 Systems capture showed long gaps around CUDA Graph launches. The [host timer](../src/launch_clock.h) measures the wall time inside each launch call. It buffers one record per round until the reply ends. These calls may overlap GPU work, so the durations cannot all be recovered by optimizing submission.

A saved 150K prefix with the regular 65,536 draft rows produced six replies with the same 2,131 visible IDs, rendered bytes, 545 rounds, width counts, acceptance and expert and KV requests as the v33 saved-prefix control. Without Nsight, launch calls totaled **0.116 ms per round** on average. The remaining budget gap in fresh qualification was 1.67 ms per round.

For the [tracing comparison](../benchmarks/v36-launches.txt), both processes used 32,768 proposal rows and the same binary. Rounds 12 through 15 verified widths 4, 6, 3 and 4. The 14 launch calls totaled 0.632 ms using the host timer with tracing off and 10.069 ms in the runtime events with per-node tracing enabled. The separate whole-graph capture stalled during report import. Its raw trace was preserved locally and contributed no numbers. Per-node tracing substantially increased the observed submission cost. It would be misleading to treat all of the [gaps in that trace](REDUCTIONS.md#scheduling-and-gaps-between-kernels) as recoverable latency.

For a new diagnostic, append `--launch-clock` to the [v33 arguments](../benchmarks/v33-args.json) when running `spec150`. Each `launch_us` line contains the zero-based run, round, width and four pairs of call count and elapsed microseconds in target, draft, publication and rollback order. Keep the switch off for timing qualification. [The profiler launcher](../tools/profile36.ps1) and [comparison script](../tools/launch36.py) require the original local snapshot and process records.

The [tiled normalization experiment](TILED_NORM.md) targets the residual mixer. Two sweeps measured 5.48% to 8.10% less time for normalization, packing and the following projection. The [fresh-start comparison](TILED_NORM.md#two-fresh-starts-at-150k) improved pooled throughput by 0.66% over v33. The two first replies were nearly unchanged. The gains came from prefix hits.

The [tiled vocabulary projection](TILED_HEAD.md) cut width-eight kernel time by 34% to 36% on the isolated test. Across twelve real replies, target verification fell by 239.57 ms and generation by 233.32 ms. Both fresh starts and all ten prefix hits matched the reference outputs.

## Hardware use and expert traffic

[The v40 measurements](../benchmarks/v40-host.txt) include per-process WDDM memory peaks and device-wide link readings. The two runs had identical [scheduled prefill uploads](../benchmarks/v40-prefill.csv) and identical expert and KV requests during generation. Mean prefill was 0.38 seconds longer than v39. The new kernel affects generation only.

[Unprofiled hardware samples](../benchmarks/v32-host.txt) showed median GPU utilization of 100% during prefill and 98% during generation. Host activity peaked around eight logical cores during loading and averaged roughly one core during generation. The link operated at PCIe Gen3 ×8. Sampled median GPU receive rates during generation were 389 and 290 MiB/s for the two runs.

Each v32 start requested 934 expert fills and 94,321 KV pages across six replies. The engine counted 1.284 MB of expert and KV requests per visible interval, compared with 1.285 MB in v30. These are requested payload sizes, not physical bus counters. The fixed session stopped each reply with at least 748 MiB free. WDDM reported peak dedicated and shared allocations of about 22,852 and 23,626 MiB. Pinned host buffers contribute to shared allocations. Sampling cannot exclude transient paging.

[v33 hardware samples](../benchmarks/v33-host.txt) showed the same median GPU utilization and stream-end headroom. GPU receive rates during generation had medians of 344 and 450 MiB/s over 15 and 16 samples. The largest sampled receive burst reached 10,618 MiB/s during prefill. Peak sampled temperature was 78.09 degrees Celsius.

A separate experiment protected 16 experts per layer instead of 96 on a discussion that grew beyond 256K. It reduced requested expert data by 7.17 GB and saved 0.84 seconds over three follow-ups. Total process time rose from 327.53 to 328.13 seconds. One pair does not support changing the default. Sharing the target vocabulary matrix with the draft in v26 also freed cache slots, but speed fell from 247.60 to 246.82 tok/s. The dedicated draft matrix remained in use.

The [v34 expert retention study](EXPERT_AGING.md) kept the protected count and memory budget fixed. Aging by processed positions saved 0.94 GB of expert requests over four turns. The first turn needed more fills. The three follow-ups each needed fewer.

The [Q8 launch comparison](Q8_ROWS.md) reduced target verification by 48.54 ms across all twelve replies. The gain in overall streaming was smaller at 29.22 ms and sat within the spread across starts. In a separate [capacity replay](Q8_ROWS.md#could-different-expert-capacities-save-pcie-traffic), none of the other 20 ways of allocating expert slots reduced generation traffic on both workloads.

The [v42 index kernel](INDEX_PANEL.md) saved 192.24 ms of target verification across twelve replies. Width eight accounted for nearly half the saving. The measured 0.70-second reduction in mean prefill is smaller than the 2.47-second spread between starts. Expert and KV requests stayed unchanged.

The [v43 router and down projection](EXPERT_PANELS.md) saved 207.43 ms in verification and 221.02 ms in streaming across twelve fixed replies. Width eight contributed 113.91 ms of the verification saving. Both switches also improved both orders of the [restored-prefix comparison](EXPERT_PANELS.md#separating-the-two-switches). The two new kernels run only during generation.

The [v43 trace](EXPERT_PANELS.md#nsight-systems-and-pcie-overlap) showed 71% of down-weight fill time overlapped other kernels. Gate and up weights and KV fills ran alone. An [offline 16-batch grace period](EXPERT_PANELS.md#keeping-recently-used-experts-resident) saved one of 934 fixed expert loads. In the agent replay it lowered expert requests by 7.42% overall and 3.77% during verification. There is no measured throughput gain from that policy.

A [replay of recent expert use](INDEX_PANEL.md#which-expert-transfers-can-eviction-avoid) reduced requested expert bytes by 7.43% on the four-turn history. The same setting did not reduce the fixed workload. The first fixed answer has 706.76 MB of unavoidable fills with the current opening placement.

The [v57 comparison](PACKED_ACTIVATIONS.md#nsight-systems) used the same 127 rounds of seed 17 in all four traces. Direct writes left one conversion per multi-position round. Packing time fell by 14.68 ms on average and the attention combine saved 4.21 ms. GPU busy time in the full graphs fell by 8.40 ms after including slower gates and other kernels.

The [v56 comparison](BATCH_COSTS.md#nsight-systems-comparison) cut the number of target rounds for seed 17 from 133 to 127. Across two orders Nsight recorded 31–32 ms less GPU time within target graphs. The gain came with slower generation on the other warm replies.

The [full seed 17 trace](WARM_REPLY.md) records all 133 verification rounds twice. Late width-eight rounds selected more distinct experts and moved more pages. The [v55 residual projection replay](BRANCH_PAIRS.md) reduced instructions but lost speed at every width. The [DFlash2 table comparison](DRAFT_COVERAGE.md) changed only proposal row selection.

The [v54 cache layout](PAGE_BUDGET.md#two-fresh-150k-starts) cut requested KV bytes by 35.02% and combined expert and KV bytes by 10.94%. Pooled generation rose 0.58% over v53. Nine streams reached 300 tok/s, up from seven. The slowest reply fell from 292.50 to 291.47 tok/s. The equal-size allocation remains available by omitting `--split-pages`.

The [v54 down projection experiments](DOWN_INPUTS.md) left the v53 configuration unchanged. Both replays passed byte comparisons, but neither change lowered the weighted time with input preparation included.

The [v53 gates](SHORT_GATES.md#integrated-cuda-graphs) saved time at width eight in both Nsight comparisons. A 282 µs delay at width four affected one capture. The unprofiled fresh trials averaged 312.59 tok/s, a 1.01% increase over v52. Both configurations made the same expert and KV requests.

The [v52 setup](GRAPH_SETUP.md) saves 94.92 ms of streaming across two first replies. The ten warm replies took 27.98 ms longer. Once prefill completed, the first answer finished 40.42 ms sooner on average. The mean time including prefill increased by 0.91 s.

The [v51 journal](DIRECT_JOURNAL.md) eliminated 60 device copies and 30 preparation launches per multi-token round. This saved 159.25 ms of streaming across the two processes and brought pooled generation to 2.017 times v4-slim. Target sampling, expert and KV requests and all 4,262 visible token IDs matched v50. The implementation leaves fresh prefill unchanged.

The [v50 schedule](QUEUED_REPLAY.md) saved 147.01 ms of visible streaming time across the two processes. The ten prefix hits pooled at 309.46 tok/s, while the two initial replies reached 283.37 tok/s. The restored-prefix comparison improved 0.44%. The new CPU work and stream scheduling leave the prompt and requested transfer volumes unchanged.

The [v49 price table](VERIFY_COSTS.md) changes two runtime settings on the v48 binary. Fewer verification rounds cut 105.47 ms across the twelve replies. Generation on the ten prefix hits reached 306.70 tok/s, while the two initial streams pooled at 278.64 tok/s.

The [v48 residual gate](MIX_ROWS.md) reduced time for the isolated width-two up projection by 15%. The complete twelve streams reached 299.05 tok/s, a change of +0.27% from v47. The minimum stream reached 279.47 tok/s. Six of 160 layers in an adaptive v47 trace accounted for most of the time spent filling experts outside the resident gate kernel.

The [v47 PLE projection](PLE_ROWS.md) reads the two BF16 weight matrices once per batch. The two projections took 73.72% less time in a forced width-eight trace. With the normal width policy, v47 saved 95.19 ms of streaming across the twelve responses while the unused KV storage, prefill schedule and cache requests stayed the same.

The [v46 state changes](STATE_BANKS.md) avoided 60 MiB of copying on each verifier snapshot and restore. Generation used the same expert and KV requests as v45. Prefill took three layer sweeps instead of six. The scheduled weight payload halved, saving 1.54 seconds per 150K prompt on average across the two starts.

The [v45 source ranking](SOURCE_RANKS.md) saved about 238 ms of drafting across the twelve replies. The smaller table changed expert placement, proposal widths and prompt sweep lengths. Generation requested 514 MB fewer expert bytes across both starts. Each fresh prefill scheduled 9.73 GB more weight copies. The [Nsight Compute warp comparison](PAIRED_WARPS.md) explains why splitting the gate and up projections was slower.

The [v44 expert schedules](COLD_GATES.md) separated resident and missing gate products. At 150K, 95.5% of batched layer calls had no miss. The separate-copy version gained 0.39% in paired saved runs. Its 0.16% advantage in fresh-start qualification was smaller than the difference between starts. The fused version overlapped more work and ran slower in both saved comparisons.

## Correctness checks

- All fifteen [fixed builds](../benchmarks/coding150k.csv) matched the prompt fingerprint, per-seed output fingerprints and complete rendered stdout across two starts. The [recordings](../benchmarks/recordings.json) identify the historical binaries.
- The v32, v33, v37, v38, v39, v40, v41, v42, v43 and v44 target tests each matched 5,959,680 logits at each width of 1, 2, 3, 4, 6 and 8. Rollback passed 29 cases, including checks across 7,201,280 divergent logits. Forced loads triggered 89,898 plane comparisons.
- With v46 through v48, both starting buffers passed all 58 rollback cases. The [state tests](STATE_BANKS.md#correctness-checks) also compared the full vocabulary at each verifier width and on divergent continuations.
- The [draft probe](../benchmarks/v32-probe.txt) measured 0.00349 relative L2 error across 11,010,048 proposal logits, with exact repeatability. The change is confined to the proposal path.
- Preserving target output also preserves existing mistakes. Seed 17 failed an included assertion. Seeds 17, 19 and 20 failed fractional-input probes. Independent integer probes passed.

## Generation in a growing session

The [v57 investigation](PACKED_ACTIVATIONS.md#four-turn-agent-session) streamed at 186.73 tok/s. Its three follow-up requests averaged 143.76 tok/s including the wait for the first token. Loading and prefill reduced the overall session rate to 17.88 tok/s. The four replies reproduced v56 exactly.

The [v56 investigation](BATCH_COSTS.md#four-turn-agent-session) streamed at 185.17 tok/s. The target needed 12 fewer rounds but spent 46.90 ms more time verifying proposals. With loading and prefill included, the session delivered 17.88 tok/s.

The [v55 investigation](DRAFT_COVERAGE.md#four-turn-agent-session) took four fewer rounds and saved 76 ms of streaming time over v54. The same 4,515 tokens streamed at 185.42 tok/s. Including prefill and loading, the full process delivered 17.80 tok/s. The speed-bound answer needed two more rounds even as the other three replies needed fewer.

The [v54 investigation](PAGE_BUDGET.md#four-turn-agent-session) requested 176 MB more KV data across its four turns. It streamed the same 4,515 tokens at 184.84 tok/s, 0.29% slower than v53. All four replies requested more pages with the split. The [Nsight Systems comparison](PAGE_BUDGET.md#gpu-timeline) shows where that same layout saved time on the fixed prompt.

The [v53 investigation](SHORT_GATES.md#four-turn-agent-session) generated 4,515 tokens at 185.38 tok/s. Its six verification widths used the same number of rounds as v52. Visible streaming took 109 ms less in one comparison. The initial answer hit the same cap and contained the same arithmetic mistake.

The [v52 investigation](GRAPH_SETUP.md#four-turn-agent-session) generated the same 4,515 tokens at 184.56 tok/s. The process took 252.84 s including 209.69 s of prefill. Generation rose 0.25% in one comparison with v51. The first turn still reached its output limit and made an arithmetic error.

The [v51 investigation](DIRECT_JOURNAL.md#four-turn-coding-investigation) generated 4,515 tokens at 184.10 tok/s, up 0.72% from v50. The full process took 253.09 s, 0.62 s longer than v50. The single comparison establishes no end-to-end improvement.

The [v50 investigation](QUEUED_REPLAY.md#four-turn-coding-investigation) averaged 182.77 tok/s for generation, 141.13 tok/s for follow-ups including first-token waits and 17.88 tok/s over the full process.

The [v49 investigation](VERIFY_COSTS.md#four-turn-coding-investigation) streamed at 181.63 tok/s. The three follow-ups delivered 140.41 tok/s including first-token waits. The entire process delivered 17.74 tok/s including load and prefill.

The [v48 investigation](MIX_ROWS.md#four-turn-coding-investigation) streamed at 179.87 tok/s. Including the follow-up waits reduced those requests to 139.45 tok/s. Across the whole process including load and prefill, the rate was 17.85 tok/s.

The [v47 four-turn investigation](PLE_ROWS.md#four-turn-coding-investigation) reached 179.46 tok/s. Follow-ups including first-token waits reached 138.80 tok/s. A [rolling comparison](PLE_ROWS.md#delivery-within-each-reply) shows how bursts and pauses affect shorter stretches of output.

The [v46 four-turn investigation](STATE_BANKS.md#four-turn-coding-investigation) pooled at 178.67 tok/s. All 4,515 visible tokens and cache requests matched v45. Prefill took 209.48 seconds and the median follow-up wait was 1.84 seconds.

The [v45 four-turn investigation](SOURCE_RANKS.md#four-turn-coding-investigation) reached 177.18 tok/s. The new draft table needed 28 more rounds but saved 496 ms of proposal time and 2.68 GB of requested expert weights. All four replies matched v44.

The [four-turn v44 investigation](COLD_GATES.md#four-turn-coding-investigation) reached 174.37 tok/s over 4,515 visible tokens and 134.90 tok/s on follow-ups including response waits. All four replies matched v43. Widths one and two handled 1,886 of 2,497 rounds. The same widths handled just 175 of 545 rounds in each fixed session. [Per-width measurements](../benchmarks/v44-session-widths.csv) show why faster wide batches alone are unlikely to close the gap.

## Streaming target and remaining costs

At 4.167 visible intervals per verification round, reaching 305.351 tok/s requires 13.645 ms per round. The [v56 total](../benchmarks/v56-cost.txt) was 13.331 ms, including 11.755 ms of verification. Only the [seed 17 replies](BATCH_COSTS.md#two-fresh-starts) missed 300 tok/s. The total deficit fell from 72.77 ms to 10.57 ms. The slower start needed 6.14 ms less streaming time over 127 rounds.

[v57](PACKED_ACTIVATIONS.md#two-fresh-starts) delivered 316.32 tok/s overall and at least 300.95 on every reply. The two seed 17 streams saved 24.15 and 9.52 ms at identical widths. The narrowest margin over 300 was 5.09 ms. Fresh prefill still dominates an uncached request. All twelve replies emitted 4,262 visible tokens in 13.44 seconds of streaming, while two prefills alone took 311.71 seconds.
