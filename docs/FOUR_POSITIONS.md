# Four-position Q8 prompt projections

[Performance goal](PERFORMANCE_GOAL.md) · [Full v59 profile](DRAW_AWARE.md#opening-the-repository) · [Replay instructions](../benchmarks/README.md#v60-four-position-q8-projections)

## Fresh comparisons

The [unprofiled projection comparisons](../benchmarks/v60-trials.csv) use one binary with the same v59 settings throughout. A [separate retention run](#testing-the-retention-policy-in-the-engine) changes one more option. Enable `--shape-q8 --wide-q4 --draw-weight 0.5` on both sides and add `--zip-q8` only for the candidate. Every process starts with empty model state. The candidate ran first on the 74-file agent case. The fixed test used two pairs in opposite orders. A separate profiler run followed the first fixed pair. Each fixed process evaluates its own full prefix and reuses it for five more replies.

| Workload | Mode | Prefill s | Request TTFT s | Process s | Pooled tok/s | Lowest tok/s | Follow-ups with waits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Agent | Four positions | 194.034 | 195.463 | 236.460 | 188.568 | 178.945 | 145.136 |
| Agent | Control | 205.383 | 206.811 | 248.173 | 188.505 | 178.607 | 145.089 |
| 150K A | Control | 154.152 | 155.471 | 175.167 | 315.885 | 300.104 | — |
| 150K A | Four positions | 148.924 | 150.242 | 169.751 | 316.066 | 300.474 | — |
| 150K B | Four positions | 147.284 | 148.598 | 168.315 | 316.154 | 299.949 | — |
| 150K B | Control | 154.242 | 155.558 | 175.167 | 316.146 | 300.612 | — |

### Fixed 150K test

The matched controls averaged 154.197 s of fresh prefill, 155.514 s to first token and 175.167 s in the complete process. The four-position path averaged 148.104 s, 149.420 s and 169.033 s respectively. That saves **6.093 s (3.95%)** on prefill. The two individual savings were 5.228 s and 6.958 s. The candidate logged 8.925 and 9.267 s of startup, 201.93 and 189.41 ms for mapping and tokenizer initialization, and 25.16 and 25.57 ms for preparing the prompt. The [trial data](../benchmarks/v60-trials.csv) give these components separately for every process.

Both candidates together streamed 4,250 visible intervals at **316.110 tok/s**. The slowest response in the second run took 0.274 ms more than the 300 tok/s budget on seed 17. At 299.9488 tok/s it missed the threshold, so the fixed streaming test **failed with 11 of 12 replies passing**. The controls pooled 316.016 tok/s and passed all twelve, with a minimum margin of 0.557 ms. The slowest 64-interval window across both candidates was 222.45 tok/s. All 4,262 visible token IDs, rendered bytes and twelve EOS stops matched the v57 reference. Each process had the same 507 rounds, 1,624 accepted of 1,944 proposals and 160 rollbacks.

The median prefill clock was 1,380 MHz at 100% GPU use for all four fixed runs. Mean CPU use during prefill was about 0.07 logical cores. Minimum free memory at reply boundaries was 690 MiB. WDDM reported 22.37 GiB peak dedicated for fixed and 22.25 GiB for the agent pair, and 23.04 GiB shared in both cases. The model, draft, ranking, options, v57 executable and five observed CUDA libraries matched the earlier [hashes](../benchmarks/v58-artifacts.csv). The driver was 621.47. V57 remains the qualified fallback.

### Four-turn agent session

Opening 192,574 tokens from scratch took 11.35 s less (5.53%), reaching 992.48 input tok/s. The first, second, third and fourth [sweeps](../benchmarks/v60-chunks.csv) saved 4.62, 3.67, 2.27 and 0.78 seconds respectively. The complete session saved 11.71 s, reaching 19.09 tok/s including setup and waits. The native startup timer logged 7.388 s on the candidate against 7.740 s on the control. This includes 191.54 versus 189.34 ms for model mapping and tokenizer initialization, plus 104.76 versus 95.03 ms for prompt preparation and tokenization. Request TTFT starts after startup.

The [monitor](../benchmarks/v60-hardware.csv) sampled 100% median GPU utilization during both prefills. The candidate's median SM clock was 1,395 versus 1,380 MHz. Mean host use during prefill was about 0.08 logical cores. The link negotiated PCIe Gen 3 ×8. The agent runs used the same 8,243 expert slots and requested 29.19 GB across 60 explicit sweep transfers. Both had at least 812 MiB of free device memory at reply boundaries. These clock differences and a single pair limit how precisely the gain can be attributed to the code change.

| Task | Visible | Control tok/s | Four positions tok/s | Candidate TTFT s |
| --- | ---: | ---: | ---: | ---: |
| Cache trace | 1,536 | 178.61 | 178.94 | 195.463 |
| Traffic analysis | 612 | 189.14 | 188.88 | 1.571 |
| Speed bound | 1,185 | 202.62 | 202.51 | 1.794 |
| Handoff | 1,182 | 188.59 | 188.57 | 1.816 |

The first reply reached its cap. The others ended on EOS. Both settings finished at 199,194 positions with all four task cues, 4,515 IDs and the same rendered bytes and tool responses as v57. Matching the reference preserves its [known quality limitations](PACKED_ACTIVATIONS.md#correctness-and-scope). The [width logs](../benchmarks/v60-rounds.csv) show identical schedules, 2,156 accepted of 3,173 proposals, 672 rollbacks and the same 22.34 GB of expert requests and 3.68 GB of KV requests. The slowest 64-interval window reached 117.53 tok/s on the candidate versus 117.84 on the control. Three of four turns streamed marginally slower with the switch on. Neither pooled generation nor the three [follow-ups including waits](../benchmarks/v60-waits.csv) show a material improvement.

## What changed

On the RTX 3090, the [v59 trace](../benchmarks/v59-shapes.csv) recorded 33.70 s on the DeltaNet input projection, 7.78 s on the sparse attention query and 15.12 s on 4,096 → 2,048 output projections over four sweeps. Together these three shapes account for 56.6 s of the 84.0 s spent in dense Q8 projections.

The [new kernels](../src/zipped_prompt.cuh) place the same feature from four adjacent token positions into a single FP32 vector. A warp computes four rows at sixteen positions. Each thread loads four vectors per feature instead of sixteen scalars. Grouping across positions lets the compiler schedule more independent multiplies with fewer load instructions. The target still multiplies each activation by the original half-precision scale in FP32 before applying its signed integer code. Every lane accumulates the same subsequence of products and combines partial sums in the original XOR order.

In the [engine](../src/engine.cuh), `--zip-q8` affects only full 256- or 240-position prefill projections of the three shapes. The staging pass writes into the existing routed expert output buffer on the compute stream after its previous result has been consumed and before the next FFN needs it. The largest staging area is 4 MiB of the 16 MiB already available for 256 positions. No target model, cache, expert, context or precision settings change. The existing kernels handle shorter batches, all verification widths, the separate 64-row DeltaNet projection and the residual projections with a 260-value stride or tail.

The measured verifier in [commit 24135aa](https://github.com/notmike101/qraft/commit/24135aa) has SHA-256 `613839c19329d57b4beafdd880eceb9c6843d815cbddd5bdcacbeaaf60506af3`. The standalone projection test was built before integration with the verifier. It has SHA-256 `d38dbc63c75dd80e79d160dca00845f264d6bd7c55d6e7786662c97c1328bcbf`.

## Isolated projection measurements

The [CUDA test](../tests/prompt_zip.cu) runs the same dispatch as the control and 13 alternatives on real weights from blocks 0 and 3. Each fresh process uses its own deterministic inputs. All variants reproduced every reference output bit and left the guard regions intact for each tested shape. The [2,688 event samples](../benchmarks/v60-zip.csv) include the staging launch whenever required. A sample spans four projections rotating the weight address. Eight passes alternate forward and reverse order in each of four processes.

| Product | Positions | Control µs | Arm 6 µs | Median time saved | Worst time saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeltaNet input | 256 | 1,327.23 | 1,166.12 | 12.25% | 11.30% |
| Attention query | 256 | 912.83 | 781.87 | 14.34% | 12.28% |
| Output | 256 | 444.41 | 398.57 | 9.91% | 8.58% |
| DeltaNet input | 240 | 1,268.99 | 1,105.52 | 13.46% | 10.39% |
| Attention query | 240 | 865.22 | 742.59 | 14.66% | 13.86% |
| Output | 240 | 440.51 | 393.01 | 10.96% | 10.05% |

Each comparison uses the median within a process and order, then reports the median and minimum of the eight paired percentage reductions. Absolute times use the median of the eight medians separately for each arm. Some 240-position DeltaNet control samples exceeded 2,400 µs in the first two processes. All samples remain in the calculation. Two more processes brought the estimated median reduction on that shape from 31.34% to 13.46%.

Arm 6 uses four positions per vector, a four-iteration unroll, three minimum thread blocks per SM and a four-block stripe. It led the median savings for all six cases. Arm 1 changes indexing while keeping scalar inputs. It slowed two 256-position shapes by about 2%. Arm 12 gives a warp twice as many rows and slowed the 256-position output product by 5.63%.

## Nsight Compute

The [counters](../benchmarks/v60-compute.csv) cover the original product, staging and replacement product separately at 256 positions. Each capture starts after output checks. Counts of instructions include staging on the candidate. FMA pipeline activity and occupancy describe the product kernels only.

| Product | Warp instructions, millions | FMA activity | Achieved occupancy | Staging µs |
| --- | ---: | ---: | ---: | ---: |
| DeltaNet input | 522.93 → 479.75 | 61.63 → 70.47% | 32.74 → 24.56% | 5.02 |
| Attention query | 366.61 → 319.86 | 61.50 → 70.33% | 32.68 → 24.52% | 5.15 |
| Output | 171.24 → 157.30 | 60.82 → 70.29% | 31.78 → 24.26% | 8.80 |

The replacement uses 168 registers per thread versus 128. None of the measured kernels issued local load sectors. The large DeltaNet projection still fetched 217.06 million global load sectors. The query product increased from 88.08 to 144.70 million sectors. The gain comes with a higher instruction issue rate on the FMA pipeline and fewer instructions overall. A smaller instruction count alone does not imply lower DRAM traffic. Timings from counter replay are diagnostic.

## Nsight Systems and expert traffic

A separate full-session replay on the same binary enabled `--audit-experts` and recorded 3,914,365 CUDA kernel events along with NVTX ranges. The native verifier consumed the measured tool transcript and a Python parent supplied the three stdin handshakes. The extractor checks the binary hash, arguments, output, every generated ID, stop, expert request count, KV counter and verification width against the timed run. Only the standalone runs above contribute to throughput.

The [sweeps](../benchmarks/v60-sweeps.csv) cover 192,256 positions in 751 chunks. There are 80 calls each to the staging and product kernels per chunk, or 60,080 pairs. The [new products](../benchmarks/v60-shapes.csv) took 49.31 s plus 0.33 s of staging. The same shapes accounted for 56.60 s in the previous trace. Different clocks and profiling overhead affect the comparison. The timed opening also includes the final 318 positions and prefill transition.

Kernels ran during 194.53 s of the 196.65 s sweep span. Explicit host-to-device copies took 4.60 s for 29.64 GB, of which 3.90 s overlapped kernels and 0.70 s fell outside. Those totals omit mapped reads issued within kernels. The grouped expert products took 53.42 s in `matrixExpert` and 17.86 s in `routedTile`. Together those expert products account for 71.29 s, close to the 77.16 s in the three dense Q8 kernels including staging.

### How often weights return after eviction

The [expert audit](../tools/session60.py) records only the initial prefix frequencies and actual logical expert IDs before physical remapping, including later rejected proposals. The replay starts from the independent prior blended with the observed prefix, keeps the same byte budget and reproduces the layer capacities. The measured policy updates demand by multiplying its previous score by 0.999 and adding the current batch count. Active experts always stay resident through their batch. The initial top 96 entries per layer occupy protected slots even if later usage falls.

The reference simulation reproduced all 160 layer-by-turn miss counts. The [miss breakdown](../benchmarks/v60-misses.csv) separates 1,689 first uses of initially absent experts, 1,519 first uses after a previously resident expert was evicted, and 7,486 requests for experts already used earlier in this session. The last category represents 70.0% of 10,694 misses. The tool input steps requested 10.22 GB and generation requested 12.12 GB. During generation, [copy kernels](../benchmarks/v60-costs.csv) took 1.362 s, of which 0.294 s overlapped the resident gate kernels. Other work may also overlap copies. Attention page fills took 0.412 s. These sums cannot be subtracted directly from unprofiled generation time.

At width two, the trace recorded 281 rounds with no expert misses and 96 rounds with at least five. Mean target time rose from 8.64 to 11.43 ms between those groups. Copy kernels accounted for 0.053 and 1.765 ms respectively. These are observations on different route and attention demands, so they do not directly measure the effect of changing one cache decision.

The [16 offline comparisons](../benchmarks/v60-policies.csv) use the same route stream without feeding observed future routes to the policies. They estimate requests to immutable host weights. The number of active experts and the physical bank capacity constraints stay unchanged. A different prefix blend can redistribute slots among layers.

| Policy | Misses | Input GB | Generation GB | Total GB |
| --- | ---: | ---: | ---: | ---: |
| Existing 96 protected | 10,694 | 10.22 | 12.12 | 22.34 |
| 64 protected | 9,766 | 9.34 | 11.08 | 20.42 |
| 32 protected | 9,425 | 9.02 | 10.69 | 19.71 |
| Rank all inactive experts by demand | 8,997 | 8.63 | 10.20 | 18.83 |
| 96 protected, decay 0.995 | 10,280 | 9.48 | 12.01 | 21.49 |
| 96 protected, least recently used | 11,268 | 10.25 | 13.32 | 23.57 |
| 96 protected, short history weighted 4× | 10,103 | 9.28 | 11.83 | 21.11 |

### Testing the retention policy in the engine

After both fixed pairs, we ran the complete agent transcript again with `-ZipQ8 -ProtectedExperts 0`. This uses Qraft's existing `--expert-keep 0` setting. Each layer starts with the same slots and independently calibrated scores. When space is needed, the GPU evicts the lowest-scoring expert outside the active set, including previously protected ranks. Frequently used experts gain score every time they are selected. Every token still executes eight routed experts and the shared expert. The full backing weights stay accessible in host RAM. The test changes no model, KV, sampler or draft settings.

| Turn | Misses with 96 protected | Misses with demand ranking | Protected tok/s | Demand tok/s | Demand TTFT s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cache trace | 2,289 | 2,211 | 178.94 | 179.28 | 199.889 |
| Traffic analysis | 2,543 | 2,236 | 188.88 | 191.29 | 1.540 |
| Speed bound | 2,897 | 2,320 | 202.51 | 205.43 | 1.744 |
| Handoff | 2,965 | 2,230 | 188.57 | 190.34 | 1.718 |

The engine reproduced the offline miss count and requested bytes on each turn. Total expert requests fell from 22.341 to 18.827 GB (15.73%). Pooled generation rose from 188.568 to **190.143 tok/s** (0.84%). The three follow-ups including first-token waits rose from 145.136 to **147.730 tok/s** (1.79%). Streaming saved 198 ms across four replies. The follow-ups waited 5.003 s in total until the first tokens, down from 5.181 s. The two settings produced identical IDs, bytes, EOS, task checks, rollbacks, verification widths and KV requests.

The complete run took **240.929 s** versus 236.460 s with 96 protected slots. Fresh prefill took 198.460 s versus 194.034 s. The median prefill clock fell from 1,395 to 1,365 MHz. The retention rule starts at the transition into decoding, so the prefill difference preceded the changed behavior. This run averaged 18.74 visible tok/s including all setup and waits. The retention test has one run per setting, and the policies were screened on this workload. The 150K figures above use 96 protected slots. Neither setting meets the combined goal. Further qualification requires repeated comparisons, separate 150K checks for any new policy and held-out agent tasks.

### Larger tool input batches

The [known-input model](../benchmarks/v60-known-work.csv) groups only the 2,088 positions already known before the next answer. It excludes the final blocks that produce logits. For each layer, count the byte size of an expert once per group of up to four uses, as in the current verification layout. Grouping across neighboring eight-position launches could bring that logical total from 815 GB at width eight to 681 GB at sixteen or 572 GB at 32. Under ideal reuse within each 32-position window, the distinct matrices alone total 418 GB. These are weight-set counts, separate from measured DRAM traffic, PCIe request bytes and elapsed time. The engine has yet to test wider execution with its recurrent state, route tables and attention buffers.

## How much can verification width alone buy?

The [retrospective calculation](../tools/bounds60.py) uses the completed [v59 draft audit](DRAW_AWARE.md#verifying-generated-tokens) and that run's unprofiled mean costs for each width in each turn. At a given position a width of four can commit at most four positions, or one plus the number of consecutive draft matches, whichever is smaller. Work backward from the end of each reply, taking the cheapest round plus the remaining cost after its committed prefix. Use the verifier's actual cap rule, including the scalar tail and final EOS decision. First, following the recorded widths must reproduce every observed width count and accepted prefix.

| Cost assigned to each round | Observed v59 cost | Best modeled cost | Modeled rounds | Modeled visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| All round work | 23.924 s | 19.914 s | 1,987 | 226.52 |
| Only target verification | 20.457 s | 17.000 s | 1,987 | 265.35 |

These [per-turn estimates](../benchmarks/v60-bounds.csv) give the offline calculation access to perfect match lengths. The live engine never receives that information. The second row also removes drafting, sampling, rollback and other overhead from the prices. Both estimates still exceed the 15.037 s budget for 300 tok/s. This is a bound within a specific cost model. A different schedule can change the proposal trace, cache misses, rejected work and actual round costs. The results point toward reducing the cost of the target and improving the proposals themselves alongside scheduling.
