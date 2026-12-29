# Qraft

**A standalone C++17 and CUDA inference engine for Qwen4-35B-A3B on a single 24 GiB RTX 3090.**

Qraft (pronounced “craft”) runs the two-shard Unsloth `UD-Q4_K_XL` checkpoint on Windows. It implements the GGUF loader, tokenizer, model graph, expert cache, CUDA kernels, sampling and speculative decoding. The main program is a local text CLI. A separate experimental executable runs the DFlash2 verifier and multi-turn coding benchmarks.

[Build and run](#build-and-run) · [Benchmarks](#benchmarks) · [Architecture](docs/ARCHITECTURE.md) · [Reproduce the measurements](benchmarks/README.md) · [Optimization history](docs/PERFORMANCE.md)

## What fits on one GPU?

The two model files total about **33.75 GiB**. Qraft maps the large n-gram embedding table from host memory and retrieves the rows needed for each token. It keeps frequently used experts on the GPU and fetches missing weights from pinned system RAM. The router still chooses eight of 256 experts per layer, plus a shared expert. A rare route never loses its place because its weights are cold.

On the measured system, v57 streamed **316.32 visible tokens/s** on a fixed 150,000-token coding prompt, up **107.19%** from v4-slim. All twelve replies exceeded 300 tok/s across two independent starts. The slowest reached **300.95 tok/s**. An empty cache still took about 157 seconds to reach the first token. A separate 74-file investigation grew to 199,194 occupied tokens and streamed at **186.73 tok/s**.

### Next performance goal

[Streaming Q8 loads during verification](docs/NARROW_INPUTS.md#v161-matched-requests) raised the coding review from **193.22 to 193.94 tok/s** and tool follow-ups from **149.46 to 150.07 tok/s** in matched runs. Fixed generation reached **317.14 tok/s**, with all 12 replies above 300. The reverse review still took 1.38 s longer through exit because of prefill variability. This is an opt-in experiment. The two prefill means were 117.63 s and 154.10 s.

[Ten-chunk expert windows](docs/TEN_CHUNKS.md#v154-matched-requests) averaged **117.40 s at 150K** and **153.39 s at 192,574 tokens**. Compared with eight chunks in the same build, prefill fell by 0.51 s and 1.91 s. The reverse review saved 0.60 s at similar clocks. Fixed generation pooled 316.98 tok/s but two of twelve replies missed 300. The coding review reached 193.44 tok/s and follow-ups reached 149.66 including waits. Keep v147 for development and v57 qualified. The [latest research](docs/PROJECTION_ISSUE.md#v156-exact-scale-reuse) also tested whether grouping similar weight rows could reduce exact Q8 arithmetic.

[V149 signed Q8 on eight chunks](docs/SIGNED_PROMPT.md#v149-matched-requests) averaged **116.92 s at 150K** and **152.87 s at 192,574**. Both launch orders improved prefill, TTFT and process time. Fixed generation reached **317.01 tok/s** pooled, but the slowest reply measured **299.994**. Review reached **193.41** and follow-ups **149.59**. Keep v147 for development and v57 qualified. [V150](docs/AGENT_ROUNDS.md#v150-what-can-width-selection-save) found that better width decisions alone appear insufficient at current verification costs. Run `python tools/goal_budget.py --restart` for the next test and the latest matched results.

[V148 compact attention with eight chunks](docs/COMPACT_ATTENTION.md#v148-matched-requests) averaged **116.30 s at 150K** and **152.62 s at 192,574**. It improved fixed prefill in both orders. Review prefill improved by 4.26 s in one order and regressed by 0.41 s in the other. Keep v147 as the experimental control. Generation reached **316.94 tok/s** fixed, **193.53** on review and **149.82** on follow-ups.

The [eight-chunk expert test](docs/EIGHT_CHUNKS.md) reduced median routed strip time by 2.82%. The [integrated v147 trace](docs/EIGHT_CHUNKS.md#v147-integration) matched the review’s routes and target draws. The [v147 paired runs](docs/EIGHT_CHUNKS.md#matched-requests) reduced prefill from 117.93 to **116.87 s** at 150K and from 155.21 to **153.76 s** on review. Mean whole-process savings were 1.07 and 1.29 s. All 12 fixed replies cleared 300 tok/s with **317.33 tok/s** pooled. Review and follow-ups reached **193.66 and 149.74 tok/s**. This is the new experimental prefill control. The qualified reference remains v57. See the [current objective and restart step](docs/PERFORMANCE_GOAL.md#resume-here) or print the objective with `python tools/goal_budget.py --restart`.

[v143 combined prefill](docs/COMBINED_PREFILL.md#matched-requests) averaged **115.93 s at 150K** and **152.67 s at 192,574 tokens**, down from 117.16 and 154.81 s with the v131 settings in the same binary. All four pairs improved TTFT and whole-process time. Fixed pooled speed reached **317.44 tok/s**, but one reply missed 300. The review reached **193.49 tok/s** and follow-ups **149.60 tok/s**. Keep this experimental.

[v142 signed Q8 projections](docs/SIGNED_PROMPT.md#matched-requests) reduced mean fresh prefill from **117.70 to 117.16 s at 150K** and **155.05 to 153.34 s at 192,574 tokens** against v131 settings in the same executable. Review savings varied from 0.17 to 3.27 s with GPU clocks. Fixed generation pooled at **316.74 tok/s**, but one reply missed the required 300 at 299.33. Review generation reached **193.52 tok/s** and follow-ups **149.59 tok/s**. This option remains experimental.

[v137 compact attention](docs/COMPACT_ATTENTION.md#matched-requests) reduced mean empty-state prefill from **117.30 to 116.67 s at 150K** and **155.13 to 153.29 s at 192,574 tokens** against v131 settings in the same build. All four pairs improved time to first token. One full review process took 0.10 s longer. Fixed generation pooled at **316.82 tok/s** with all 12 replies above 300. The coding review reached **193.61 tok/s** and follow-ups including waits reached **149.71 tok/s**. Both changes remain opt-in.

[v131 paired attention values](docs/VALUE_PAIRS.md#matched-requests) cut fresh prefill from **119.17 to 117.54 s at 150K** and **158.09 to 154.25 s on the 192,574-token review** in the same binary. Both run orders improved time to first token and whole-process time on each workload. Fixed generation reached **317.37 tok/s** with all 12 replies above 300. Review streaming reached **193.37 tok/s**, with **149.65 tok/s** on follow-ups including waits. Generation changed by less than 0.1 tok/s on each workload. Keep v131 as the six-chunk comparison. v57 remains qualified.

[v128 expert retention](docs/EXPERT_INTERSECTIONS.md#v128-row-aging-with-separate-cold-gates) reduced requested expert transfers **6.51%** in the four-turn review, from 18.77 to 17.55 GB. Follow-ups including first-token waits rose from **149.36 to 150.52 tok/s** in pooled measurements. Review streaming moved from 193.08 to 193.30 tok/s. Total session time changed sign with run order. The policy remains opt-in and affects only work after the opening. [Two 32-route gate tests](docs/LIVE_GATE.md) regressed in both orders.

The [v121 three-tile expert gate](docs/TRIPLE_GATE.md#v121-paired-requests) averaged **119.03 s at 150K** and **156.32 s at 192,574 tokens**. Fixed generation reached **317.65 tok/s** with all 12 replies above 300. The coding review reached **193.48 tok/s** and follow-ups including first-token waits reached **149.61 tok/s**. All 40 replies across both settings matched. The first process won prefill in every pair, whichever setting ran first. Keep the option off. The [CPU split](docs/SHARED_CPU.md) also stays out of the engine because return copies delayed graph replay.

The earlier [v117 prefill experiment](docs/INJECTED_MIXER.md#v117-paired-requests) averaged **119.48 s at 150K** and **156.38 s at 192,574 tokens**. Combining the attention update with normalization saved 0.37 s and 1.47 s respectively against matched controls. Both orders improved cold TTFT and full time. Review prefill gains ranged from 0.19 to 2.75 s. All 40 replies matched. Fixed generation pooled **316.47 tok/s**, with one of 12 replies at **299.45**. Review generation reached **193.65 tok/s** and follow-ups including waits **149.84 tok/s**. The new path remains opt-in and v57 remains qualified.

The [v114 folded residual mixer](docs/FOLDED_MIXER.md#v114-paired-requests) averaged **119.39 s at 150K** and **157.24 s at 192,574 tokens**. All four matched pairs improved prefill, cold TTFT and full process time. All 40 replies matched. Fixed generation pooled **317.20 tok/s**, with 11 of 12 replies above 300 and one at 299.66. The review streamed at **193.33 tok/s** and follow-ups including waits reached **149.45 tok/s**. Keep `--fold-mixer` experimental. [Draft reuse](docs/AGENT_ROUNDS.md#v115-reusing-unused-draft-positions) raised the projected cost of the review.

The [v112 expert experiment](docs/ROUTE_FOLD.md#v112-paired-requests) averaged **120.28 s at 150K** and **158.53 s on review**. The Q6_K windows ran 0.30 s faster under Nsight Systems. In eight unprofiled starts the first process of each pair always won, including when the feature was off. All 40 replies matched, but one fixed reply missed 300 tok/s. Keep `--fold-q6` off by default.

The [v108 packed recurrent reader](docs/LANE_DELTA.md#paired-requests) averaged **119.94 s at 150K** and **157.50 s at 192,574 tokens** in eight matched process starts across both settings. Both 150K pairs improved. Review prefill was 2.50 s faster in one order and 0.23 s slower in the other. All 40 replies matched. The candidate pooled **317.63 tok/s** fixed, **193.55 tok/s** on the review and **149.83 tok/s** on follow-ups including waits. Keep `--lane-delta` experimental.

The [v105 parallel convolution experiment](docs/PARALLEL_TAPS.md#paired-requests) averaged **120.50 s at 150K** and **158.46 s at 192,574 tokens**. It saved 1.09 and 1.75 seconds against the same build with the switch off. Prefill, first-token time and full process time improved in both launch orders on both workloads. Fixed generation was **317.25 tok/s**, with all 12 replies above 300. The review streamed at **193.48 tok/s** and follow-ups including waits reached **149.67 tok/s**. Use v105 as the comparison control. The qualified configuration remains v57.

The [v103 parallel selector](docs/QUERY_JOIN.md#paired-requests) cut 150K prefill by 0.23 s on average, to **121.12 s**. The 192,574-token review averaged **159.36 s** and lost time in one order. Fixed generation reached **317.59 tok/s** pooled with all 12 replies above 300. The review streamed at **193.58 tok/s**, or **149.83 tok/s** on follow-ups including waits. The switch remains experimental.

The [v99 paired tests](docs/INDEX_REUSE.md#v99-paired-requests) used two full starts per setting and workload. With four-key scoring, fresh prefill averaged **120.30 s at 150K** and **159.33 s at 192,574 tokens**. Fixed generation reached **318.72 tok/s** with all twelve replies over 300. The review streamed at **193.28 tok/s** and follow-ups including waits reached **149.60 tok/s**. The fixed timing improvement repeated. The review result changed sign across run orders, so `--quad-index` stays opt-in and v57 remains qualified.

The [restart objective](docs/PERFORMANCE_GOAL.md#restart-objective) tracks the remaining gaps. Run `python tools/goal_budget.py --latest` to compare the latest eight starts and check each timing target. See the [attention timeline](docs/VALUE_PAIRS.md#full-review-under-nsight-systems) and [agent breakdown](docs/EXPERT_INTERSECTIONS.md).

[Keeping normalized residuals packed](docs/PACKED_NORM.md) brought experimental v89 fresh prefill to **121.73 s at 150K** and **160.16 s on the 192,574-token review**. That is 21.9% and 23.6% less time than v57. Against the same executable with packing disabled, mean prefill fell by 1.09 and 1.39 seconds. Both orders improved first-token and total process time. The review streamed at **193.03 tok/s**, with **149.27 tok/s** on follow-ups including waits. Fixed generation missed both requirements at **315.46 tok/s pooled** and **296.90 tok/s minimum**. All 40 replies matched. Keep v57 qualified. See the [current goal](docs/PERFORMANCE_GOAL.md) and [raw results](benchmarks/v89-trials.csv).

[Processing up to 32 routes per expert warp](docs/QUAD_ROUTES.md) brought experimental v85 fresh prefill to **122.72 s at 150K** and **161.40 s on the 192,574-token review**. These times are 21.3% and 23.0% below v57. Against the same binary with the wider gate disabled, prefill saved 2.26 and 3.31 seconds. Full review time fell from 206.87 to 203.74 seconds. Streaming remained near **192.55 tok/s** on the review and **148.99 tok/s** on follow-ups including waits. Fixed generation pooled **316.50 tok/s**, with two of 12 replies below 300. v57 remains qualified. See the [open targets](docs/PERFORMANCE_GOAL.md).

[Two folded Q8 projections](docs/FOLDED_Q8.md) brought experimental fresh prefill to **125.96 seconds at 150K** and **165.24 seconds at 192,574 tokens**. With the same executable and folding disabled the means were 126.65 and 166.39 seconds. Both fixed comparisons improved, but the review gain reversed in the second pair. Fixed generation pooled **316.33 tok/s** and the slowest reply reached 300.49. The coding review streamed at **193.33 tok/s** with **149.58 tok/s** on follow-ups including waits. All 40 replies matched their references. Folding remains opt-in.

[Shorter residual lifetimes in prefill](docs/SWEEP_LIFETIMES.md) reduced the review from four weight sweeps to three and saved **7.30 GB** of host-to-device traffic. The experimental v76 schedule averaged **127.30 seconds at 150K** and **166.18 seconds on the 192,574-token review**, 18.3% and 20.7% below the historical v57 times. Against the same build with the new planner disabled, it saved **0.46 and 1.68 seconds** respectively. GPU clocks also rose in both review pairs. The review streamed at **192.86 tok/s** with **149.19 tok/s** including follow-up waits. All 12 fixed replies cleared 300 tok/s but pooled speed fell from 316.49 to **315.18 tok/s**. The [measured gates](docs/PERFORMANCE_GOAL.md) remain open. Keep v57 as the qualified configuration.

[Fusing routed gate and up with activation](docs/FUSED_PANEL.md) averaged **169.26 seconds** for the 192,574-token review. Two matched pairs saved 3.46 seconds of prefill and 3.38 seconds of total wall time on average, aided by higher clocks. At 150K the same change added 0.54 seconds, averaging **130.74 seconds**. The review streamed at **192.20 tok/s** with **148.78 tok/s** on follow-ups including waits. Fixed replies pooled **314.21 tok/s** with two below 300. This path remains opt-in. One fixed control stopped at the 640 MiB guard and was rerun from scratch.

[Releasing 23 prefill graphs](docs/PREFILL_GRAPHS.md) raised the minimum free VRAM observed at 150K reply boundaries from **652 to 696 MiB** in both orders. The fixed-only trial pooled **315.895 tok/s** and one reply measured **299.933 tok/s**. Both missed the speed requirements. The 640 MiB guard is unchanged.

[Six-chunk expert dispatch](docs/SIX_CHUNKS.md) averaged **128.86 seconds at 150K** and **167.54 seconds on the 192,574-token review**. In two opposite-order comparisons with the same fused four-chunk build, prefill improved by 0.70 and 2.66 seconds on average, respectively. The review also had about 1% higher GPU clocks. It streamed at **192.84 tok/s** with **149.05 tok/s** on follow-ups including waits. Fixed generation pooled **313.63 tok/s** with one reply below 300. This experiment preserves the output checks and stays opt-in. [The Q8 grid study](docs/SIX_CHUNKS.md#v75-q8-launch-geometry) found little improvement from changing launch order.

[Stock RTX 3090 profiling](docs/TENSOR_RATE.md) found no BF16 or TF32 launches from the measured families in the four prefill sweeps. BF16 kernels in live draft ranges took 1.54 seconds per review. The largest draft weight matrix used 94.93% of sustained peak DRAM throughput in an isolated Nsight Compute test.

[Grouping four prompt chunks for expert dispatch](docs/FOUR_CHUNKS.md) averaged **131.77 seconds at 150K** and **172.80 seconds on the 74-file review**, 15.5% and 17.5% below the original v57 times. Against matched two-chunk controls, the four-chunk review saved 6.41 seconds of prefill and 6.44 seconds of full wall time. The review streamed at **191.78 tok/s**, with **148.25 tok/s** on follow-ups including waits. Fixed generation reached **313.02 tok/s**, with three replies below 300. The switch remains [experimental](benchmarks/README.md#v69-four-chunk-expert-dispatch).

[Tests inspired by Basalt and Basalt-Ampere](docs/PAIRED_LOADS.md) used [a separate 195,806-token coding incident](benchmarks/README.md#wheel-mirror-incident). Issuing two groups of Q8 loads together saved 1.75% on the largest isolated projection but added **0.66 seconds** to mean prefill in the application. Sharing an expert warp also slowed both tested formats. The six timed replays produced identical answers, including the same task failures. The model passed two of six automatic checks, and its handoff hit the length cap. The read-order switch stays off.

[Overlapping CPU preparation with GPU transfers](docs/HOST_OVERLAP.md) averaged **132.80 seconds at 150K** and **177.82 seconds on the 74-file review**. The two review sessions finished 1.53 and 1.90 seconds sooner than matched four-head controls. The fixed result varied by order. The review streamed at **191.98 tok/s**, with **148.57 tok/s** on follow-ups including waits. Fixed replies pooled 313.51 tok/s with two below 300. These remain experiments. Use [the resource settings](benchmarks/README.md#v68-host-packing-and-transfer-overlap) to choose a worker count or raise minimum free RAM and VRAM.

[Clock measurements on this 3090](docs/DEVICE_CLOCKS.md) found P2 in every sampled prefill window. Only six of 2,420 samples reported idle, while 2,403 reported software thermal slowdown. After [six tool pauses](docs/DEVICE_CLOCKS.md#returning-from-tool-waits) of 2–30 seconds, follow-up TTFT averaged 1.629 s against 1.672 s on the ordinary runs. The driver profile, power and thermal controls were unchanged.

[Sharing sparse attention reads across eight heads](docs/EIGHT_HEADS.md) saved 0.51 seconds of 150K prefill. The review got slower in one order and faster in the other, with a mean difference of only **0.02 seconds over the whole session**. One fixed control stopped at the 640 MiB headroom check. The [trial record](benchmarks/README.md#v67-eight-head-sparse-attention) includes the failure and the complete repeat. Keep the four-head implementation for the next comparison.

[Grouping two recurrent state rows](docs/RECURRENT_PREFILL.md) cut mean prefill from **135.58 to 133.14 seconds** at 150K and from **182.48 to 178.10 seconds** on the 74-file review. The review finished 4.62 seconds sooner on average. Agent streaming reached **191.92 tok/s** and follow-ups including waits reached **148.29 tok/s**. Fixed generation slipped to 313.39 tok/s. Two replies missed the 300 tok/s floor, so `--group-delta` stays experimental. All [eight independent starts](benchmarks/README.md#v66-recurrent-prefill) matched the reference output.

[Grouping two chunks of prompt experts](docs/EXPERT_WINDOWS.md) reduced mean fresh prefill from **140.94 to 135.01 seconds** at 150K and **189.30 to 182.36 seconds** on the 74-file review. The review finished **7.14 seconds sooner**. The comparison uses one control and one candidate per order at each length with the same executable and exact output checks. Agent streaming slipped from 191.97 to **191.39 tok/s**. Fixed generation pooled **314.79 tok/s** and three of twelve replies fell below 300. Minimum free VRAM was **664 MiB**. The `--route-window` switch remains experimental. See the [measurements](benchmarks/README.md#v65-two-chunk-expert-groups) and [why fixed and coding workloads differ](docs/EXPERT_WINDOWS.md#why-coding-agent-generation-is-slower).

The [v64 paired expert projections](docs/PAIRED_ROUTES.md) cut fresh prefill in both orders. At 150K the same executable went from **145.23 to 141.90 seconds**. The 74-file review went from **194.46 to 189.16 seconds**, with the whole session falling from 236.43 to 231.19 seconds. Agent streaming stayed near **192 tok/s**. Fixed replies pooled 312.67 tok/s, with three below 300. The new path stays opt-in. v57 remains qualified. The [optimization roadmap](docs/OPTIMIZATION_ROADMAP.md) tracks the remaining work on larger batches, verification, residency and independent evaluations.

On a [new debugging case](docs/PAIRED_ROUTES.md#independent-pytest-incident), Qraft read 28 pytest and pluggy files at 194,313 tokens. Pairing shortened the full session from 214.46 to 210.70 seconds, with the same edits and the same error in the explanation. [Compiler experiments](docs/PAIRED_ROUTES.md#would-c20-or-llvm-ir-help) found identical device code under C++17 and C++20 for five large kernels.

The [v63 Q8 projection tests](docs/Q8_TILES.md) shortened fresh prefill in both run orders. Against the same executable with the switches off, the 150K prompt went from **146.29 to 145.34 seconds** and the 74-file review from **195.67 to 192.23 seconds**. The review streamed at 192.18 tok/s versus 192.31 in the control. Fixed replies pooled 313.65 tok/s and two of twelve fell below 300. One control stopped on the 640 MiB memory guard and was repeated in full. Both switches remain off by default. [v57](docs/PACKED_ACTIVATIONS.md) remains the qualified reference.

The [v62 draft experiments](docs/DRAFT_SKIPS.md) improved visible generation on the 74-file review from **189.48 to 192.25 tok/s** in two matched pairs. Follow-ups including first-token waits rose from 147.20 to 148.49 tok/s. The experimental scheduler skipped 504 draft passes per conversation while preserving every output ID. Fresh prefill averaged **147.43 s at 150K** and **195.20 s at 192,574 tokens**. The new switch acts only after prefill. Fixed replies averaged 311.54 tok/s, with two below 300. **v57 remains the qualified reference.**

The [v61 expert projection tests](docs/ROUTED_DOWN.md) cut fresh prefill from **150.26 to 147.09 seconds** at 150K across two pairs in opposite orders. The 74-file review opened in **191.66 seconds**, down from 199.26 in one matched pair. It streamed at **190.22 tok/s** with 147.48 tok/s across follow-ups including waits. The fixed test reached 313.84 tok/s pooled and missed the 300 tok/s floor twice. The new path remains opt-in. These comparisons use one executable with demand-based expert retention on both sides.

The [v60 four-position Q8 study](docs/FOUR_POSITIONS.md) brought fresh prefill down to **148.10 s** on average at 150K and **194.03 s** in one 74-file review. The fixed test streamed at 316.11 tok/s pooled. One of twelve replies reached 299.949 tok/s, just under the 300 tok/s floor. The agent streamed at 188.57 tok/s with 96 protected expert slots per layer. These projections are opt-in. The qualified reference remains v57.

A separate [expert retention test](docs/FOUR_POSITIONS.md#testing-the-retention-policy-in-the-engine) let Qraft evict any inactive expert according to its demand score. The engine requested 15.73% fewer expert bytes, streamed at **190.14 tok/s** and delivered **147.73 tok/s** across follow-ups including waits. In this single comparison, the full conversation took 4.47 seconds longer because the run spent more time in prefill. The 150K numbers above use the original reservation policy.

The [v59 scheduling experiment](docs/DRAW_AWARE.md) used 46 fewer verification rounds on the 74-file review. One matched pair improved agent generation from 186.70 to 188.56 tok/s and fresh prefill from 207.52 to 203.30 seconds. The fixed exercise reached 314.65 tok/s. The experiment remains opt-in.

The [first prefill study](docs/PREFILL_SWEEPS.md) measures the 74-file opening and the first 851 verification rounds with NVIDIA Nsight. The experimental Q8 kernels cut fresh prefill by 3.93 seconds at 150K and 2.79 seconds on the agent opening in a single [paired comparison](docs/PREFILL_SWEEPS.md#end-to-end-switch-comparison). Agent generation remained near 186 tok/s. The qualified configuration remains v57.

The [next campaign](docs/PERFORMANCE_GOAL.md) targets 100 seconds for fresh 150K prefill and 135 seconds for the 192,574-token coding session opening. The aim is to raise four-turn agent generation from 186.73 to at least 300 tok/s and push toward 316.32, while preserving the fixed-prompt result. Run `python tools/goal_budget.py` to see how much time each workload needs to save.

### Current experiments

The [v57 CUDA study](docs/PACKED_ACTIVATIONS.md) moved activation packing into the kernels that already compute the values. A warp now finds the peak across sparse attention chunks while preserving the order of the weighted sums. Nsight Systems counted **11,280 fewer packing launches** on seed 17. With the same executable and restored prompt, enabling the changes raised pooled speed from 317.96 to 321.32 tok/s.

The [v56 batch size study](docs/BATCH_COSTS.md#two-fresh-starts) raised the slowest reply from 293.27 to 298.86 tok/s. Ten of twelve replies cleared 300. The v57 comparison keeps the v56 settings for every batch decision.

The [v55 proposal table](docs/DRAFT_COVERAGE.md) gives DFlash2 26,624 candidate rows. The target still samples all 248,320. Seed 20 needed two fewer verification rounds per start, saving most of the 46.91 ms gained over v54. The [full-reply Nsight study](docs/WARM_REPLY.md) shows why a batch of eight can cost more late in the slowest reply. The router picked more distinct experts and attention requested more pages.

The [v55 residual projection experiment](docs/BRANCH_PAIRS.md) shared a Q8 row across two positions in a warp. The paired kernel executed fewer instructions but took at least 10.8% longer. Qraft keeps one position per warp.

The [v54 cache experiment](docs/PAGE_BUDGET.md) gives busier attention layers more of the existing 750 MiB of prompt page storage. This cut page requests by 35.02% on the 150K workload. Generation on the restored prefix rose from 316.68 to 319.32 tok/s across two comparisons. On the separate 74-file investigation, the split requested 5.11% more KV data. The uniform layout remains the default. On [seed 17](docs/PAGE_BUDGET.md#where-the-warm-replies-saved-time), the split saved 68.65 MB per start. The reply finished 2.97 ms sooner in one start and 5.85 ms later in the other.

The [v54 down projection tests](docs/DOWN_INPUTS.md) compared 8,960 timing samples from real expert routes. Preparing vector inputs separately took more time than it saved. Splitting repeated experts into smaller groups of output rows also slowed the weighted replay.

The [v53 expert gate experiment](docs/SHORT_GATES.md) specializes widths one to three and uses explicit vector loads at widths four, six and eight. The wide kernels saved 5.58–5.92% of gate time across two replays with packing included. The original packing attempt slowed every measured shape. Nsight Compute showed where those extra memory requests came from.

The [v52 graph setup experiment](docs/GRAPH_SETUP.md) prepares six verification widths before generation. In two restored-prefix comparisons, early draft warmup delayed the first token by 20.62 ms on average but delivered the 380-token opening reply 24.68 ms sooner. The control finished the full six-request process faster. The [slowest v53 warm reply](docs/SHORT_GATES.md#where-warm-replies-saved-time) needs 41.19 ms less streaming time to clear 300 tok/s. A timing model attributed about 22 ms to [experts evicted before their first use](docs/PAGE_BUDGET.md#expert-cache-misses).

The [v51 DeltaNet experiment](docs/DIRECT_JOURNAL.md) writes input projections directly into the rollback buffer. With the same 150K prefix restored, turning it on raised the pooled rate from 306.95 to 311.86 tok/s. Nsight Systems showed 60 fewer device copies per multi-token round.

The [v50 experiment](docs/QUEUED_REPLAY.md) allows earlier draft submission during target rollback and scores four draft candidates together on the CPU. Across eight restored-prefix runs, enabling both changes raised the pooled rate from 308.80 to 310.16 tok/s. The [separate gate test](docs/LANE_SCALES.md) found that sharing coefficient calculations across GPU lanes slowed every measured shape.

[Tracing expert demand](docs/QUEUED_REPLAY.md#how-much-delay-tracks-expert-transfers) linked long pauses to missing weights. On the first reply, 634 MB of the 796 MB requested came from experts missing at startup. In a replay, protecting fewer experts left the number of transfers unchanged.

The [v49 scheduling experiment](docs/VERIFY_COSTS.md) uses the v48 binary with updated verification cost estimates. It delivered the same answers in 518 rounds per process, down from 544. The ten prefix hits pooled at 306.70 tok/s. The slowest fresh reply fell to 276.79 tok/s.

The [v48 residual gate experiment](docs/MIX_ROWS.md) reduces the work assigned to each warp at selected widths. The width-two projection took 15% less time in isolation. In four restored-prefix runs the full engine averaged 304.00 tok/s with the change and 302.58 without it. The control runs varied more than that difference. The [per-seed measurements](docs/MIX_ROWS.md#where-verification-needs-to-get-faster) show that two seeds account for 81% of the time still needed to reach 300 tok/s on every reply.

The [batched PLE experiment](docs/PLE_ROWS.md) reuses each BF16 embedding projection weight across speculative positions. In isolation the larger projection fell from 300 to 72 µs at width eight. Width one keeps the scalar kernel.

The [v46 verifier](docs/STATE_BANKS.md) rotates between two existing DeltaNet state buffers. In opposite-order tests with the same saved 150K prefix, generation rose from 297.13 to 301.31 tok/s. The change avoided 35.99 GB of GPU-local copies across six replies. A separate prefill option temporarily stores activations in attention cache rows before they are needed. This cut scheduled weight uploads from 35.03 to 17.52 GB per fresh prompt. Mean prefill fell from 156.67 to 155.13 seconds.

The [v45 draft vocabulary](docs/SOURCE_RANKS.md) uses 24,576 rows chosen from the initial prompt and a Python standard-library frequency ranking. The smaller table made room for 115 more experts during generation. Draft time fell from 1.62 to 1.41 ms per round, and requested expert bytes fell 13.14%. The target still scores all 248,320 tokens. A [separate warp experiment](docs/PAIRED_WARPS.md) increased global load traffic and slowed the gate, so the engine kept the original kernel.

The [v44 transfer experiment](docs/COLD_GATES.md) starts work on resident experts while missing weights arrive from host memory. On a restored 150K prompt, separating copies from computation improved generation by 0.39%. Fusing them into one kernel reduced throughput by 0.32%. Both schedules preserve every route. Across two fresh starts and ten prefix hits, the 0.16% gain over v43 was smaller than the spread between starts.

The [v43 expert experiment](docs/EXPERT_PANELS.md) reuses weights across positions in the FP32 router and shared expert. With eight positions, the isolated router took 39% less time. The down projection took 11% less time in Q5_K layers and 10% less in Q6_K layers. The engine still executes all eight routed experts and the shared expert. Across all twelve fixed replies, generation improved by 1.49% over v42.

[Which experts should stay in VRAM?](docs/EXPERT_PANELS.md#keeping-recently-used-experts-resident) In an offline replay, keeping recently used experts longer saved 892 loads in the four-turn coding session and only one in the fixed benchmark. The measured builds keep the existing cache policy.

The [v42 sparse attention experiment](docs/INDEX_PANEL.md) lets neighboring queries share index keys. This reduced scoring time by 26% to 45% for batches of two to eight positions at 150K. All ten sparse layers still score every eligible block. The RTX 3090 ran the same 150K task with unchanged output.

The [v33 reduction tests](docs/REDUCTIONS.md) cover two opt-in changes to routed Q4 experts and batched Q8 projections. Both preserve the existing CUDA paths when disabled. On the same day, a fresh v32 control reached 270.19 tok/s, within the range of the two v33 starts. The measured kernel savings have yet to yield a clear end-to-end advantage over that control.

The [v34 cache experiment](docs/EXPERT_AGING.md) reduced requested expert weights by **3.82%** on the four-turn investigation while preserving every output token. The change in generation speed was too small to establish a win. The policy is opt-in.

The [graph launch measurements](docs/PERFORMANCE.md#how-much-of-a-graph-launch-is-tracing-overhead) found 0.116 ms of host launch calls per verification round with profiling off. Tracing individual graph nodes increased the apparent cost substantially.

The [v37 residual mixer](docs/TILED_NORM.md) shares a synchronization step between normalization and packing. Its opt-in kernel passed the target-logit and rollback checks across the 150K fixture.

The [v38 expert grouping experiment](docs/THREE_POSITIONS.md) reads a selected expert's weights once when all three positions in a batch need them. This reduced expert-product time by 3.3% to 8.5% in isolated width-three tests. Only 58 of 545 rounds used that width. The full 150K runs reached **273.07 tok/s** compared with **271.91** for v37. The switch remains optional.

The [v39 wide gate](docs/SHIFT_GATE.md) unpacks Q4_K and Q5_K expert weights with fewer shifts at verification widths four, six and eight. It reduced isolated gate time by 3.66% on Q4_K and 2.17% on Q5_K. The full benchmark reached 273.69 tok/s with the opt-in path. The study also measured how often a CPU search for repeated code could supply useful proposals.

The [v40 vocabulary projection](docs/TILED_HEAD.md) reuses activations across four or eight output rows. At width eight it cut the time for this kernel by 34% to 36% in two screens. The verifier still scores all 248,320 target tokens. Across two fresh starts and ten prefix hits, generation improved by 1.53% over v39. The change applies only during verification.

The [v41 Q8 experiment](docs/Q8_ROWS.md) shares activation vectors across output rows and distributes the reductions between lanes. The width-two output projection took about 16% less time on both DeltaNet and attention matrices. The scalar path stays unchanged. Across all twelve replies the measured throughput change from v40 was +0.19%, smaller than the variation between starts.

## Benchmarks

One RTX 3090, Intel Core i9-10900KF, 128 GiB DDR4, Windows 11 with WDDM, CUDA 13.3 and driver 621.47. The link ran at **PCIe Gen3 ×8** under load. Timing runs had no profiler attached. All rates below describe a single user.

### Fixed coding prompt at 150K

Each configuration started twice in separate processes. Each process evaluated all 150,000 prompt tokens, generated one answer, then restored that prefix for five further answers. Each answer had 512 positions reserved. The task retrieves a registry value from generated Python source and implements interval merging with tests.

| Build | Pooled tok/s | Fresh tok/s | Reused tok/s | Slowest tok/s | Prefill | First token | p95 gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| v4-slim baseline | 152.68 | 151.12 | 153.02 | 151.04 | 198.96 s | 200.21 s | 6.84 ms |
| v30 | 259.92 | 242.11 | 264.14 | 241.99 | 162.83 s | 164.16 s | 20.66 ms |
| v32 | 265.57 | 247.28 | 269.90 | 246.15 | 162.38 s | 163.71 s | 20.19 ms |
| v33 | 270.11 | 251.01 | 274.65 | 250.71 | 158.51 s | 159.85 s | 19.90 ms |
| v37 | 271.91 | 250.94 | 276.93 | 250.76 | 157.79 s | 159.13 s | 19.72 ms |
| v38 | 273.07 | 251.56 | 278.24 | 249.54 | 157.33 s | 158.67 s | 19.68 ms |
| v39 | 273.69 | 252.81 | 278.69 | 251.64 | 157.24 s | 158.57 s | 19.56 ms |
| v40 | 277.87 | 254.55 | 283.50 | 254.11 | 157.62 s | 158.95 s | 19.13 ms |
| v41 | 278.40 | 256.22 | 283.73 | 256.12 | 157.57 s | 158.90 s | 18.98 ms |
| v42 | 281.88 | 258.68 | 287.47 | 258.11 | 156.87 s | 158.21 s | 18.69 ms |
| v43 | 286.07 | 261.84 | 291.94 | 261.59 | 156.41 s | 157.74 s | 18.34 ms |
| v44 | 286.53 | 262.88 | 292.24 | 261.50 | 157.78 s | 159.11 s | 18.36 ms |
| v45 | 293.12 | 274.85 | 297.41 | 274.22 | 156.67 s | 157.95 s | 18.09 ms |
| v46 | 296.26 | 278.20 | 300.49 | 277.74 | 155.13 s | 156.42 s | 17.93 ms |
| v47 | 298.23 | 279.59 | 302.61 | 278.37 | 156.17 s | 157.45 s | 17.71 ms |
| v48 | 299.05 | 279.55 | 303.65 | 279.47 | 155.44 s | 156.73 s | 17.75 ms |
| v49 | 301.28 | 278.64 | 306.70 | 276.79 | 156.13 s | 157.41 s | 17.83 ms |
| v50 | 304.46 | 283.37 | 309.46 | 283.00 | 155.69 s | 156.98 s | 17.67 ms |
| v51 | 307.97 | 286.85 | 312.97 | 286.57 | 155.44 s | 156.73 s | 17.55 ms |
| v52 | 309.47 | 297.53 | 312.19 | 286.27 | 156.39 s | 157.69 s | 17.56 ms |
| v53 | 312.59 | 299.60 | 315.56 | 292.50 | 155.36 s | 156.68 s | 17.28 ms |
| v54 | 314.40 | 300.13 | 317.68 | 291.47 | 155.75 s | 157.07 s | 17.21 ms |
| v55 | 315.50 | 299.85 | 319.11 | 293.27 | 155.43 s | 156.75 s | 17.19 ms |
| v56 | 312.55 | 300.96 | 315.18 | 298.86 | 156.64 s | 157.96 s | 17.41 ms |
| v57 | **316.32** | 304.65 | 318.98 | **300.95** | 155.85 s | 157.17 s | 17.14 ms |

Fresh and reused rates cover two and ten replies respectively. Prefill and time to first token are means across fresh starts, excluding model load. The gap column gives the median of the twelve per-reply 95th percentile token gaps.

**How to read the rate.** Divide 4,250 first-to-last token intervals by the time spent streaming them. That time fell from 27.84 seconds on v4-slim to 13.44 seconds on v57. Including the wait for the first token, v57 delivered 2.399 tok/s on the two fresh requests and 13.00 tok/s across all twelve. Accepted tokens can arrive in bursts, which explains the longer pauses between some tokens.

The independent [v57 starts](docs/PACKED_ACTIVATIONS.md#two-fresh-starts) reached 317.04 and 315.61 tok/s. Individual replies ranged from 300.95 to 377.41 tok/s. Both the 305.351 pooled and 300 per-reply targets passed on this fixture. All token IDs, rendered bytes and stops matched the baseline, including its [known coding errors](docs/PACKED_ACTIVATIONS.md#correctness-and-scope). The ordinary CLI uses a different decode path.

[All 300 measured streams](benchmarks/coding150k.csv) · [Executable and output fingerprints](benchmarks/recordings.json) · [48 development stages](benchmarks/history.csv)

### Coding sessions with tool feedback

These sessions start with source files, investigation history or earlier tool output. The model generates each new reply and gets follow-up questions, test results or tool responses. The table includes short tool calls and capped answers. Each row represents one session.

| Task | Build | Occupied tokens, start → end | Fresh prefill | Median follow-up TTFT | Pooled generation |
|---|---|---:|---:|---:|---:|
| Review CUDA expert eviction | v30 | 192,574 → 199,194 | 220.85 s | 2.04 s | 162.01 tok/s |
| Same investigation | v32 | 192,574 → 199,194 | 219.12 s | 2.01 s | 166.88 tok/s |
| Same investigation | v33 | 192,574 → 199,194 | 213.12 s | 2.00 s | 168.37 tok/s |
| Same investigation | v39 | 192,574 → 199,194 | 212.19 s | 1.97 s | 170.13 tok/s |
| Same investigation | v40 | 192,574 → 199,194 | 212.09 s | 1.98 s | 170.82 tok/s |
| Same investigation | v41 | 192,574 → 199,194 | 211.93 s | 1.97 s | 171.36 tok/s |
| Same investigation | v42 | 192,574 → 199,194 | 210.26 s | 1.93 s | 172.70 tok/s |
| Same investigation | v43 | 192,574 → 199,194 | 209.96 s | 1.89 s | 173.98 tok/s |
| Same investigation | v44 | 192,574 → 199,194 | 210.20 s | 1.89 s | 174.37 tok/s |
| Same investigation | v45 | 192,574 → 199,194 | 210.29 s | 1.85 s | 177.18 tok/s |
| Same investigation | v46 | 192,574 → 199,194 | 209.48 s | 1.84 s | 178.67 tok/s |
| Same investigation | v47 | 192,574 → 199,194 | 209.77 s | 1.84 s | 179.46 tok/s |
| Same investigation | v48 | 192,574 → 199,194 | 209.71 s | 1.82 s | 179.87 tok/s |
| Same investigation | v49 | 192,574 → 199,194 | 210.29 s | 1.82 s | 181.63 tok/s |
| Same investigation | v50 | 192,574 → 199,194 | 209.37 s | 1.82 s | 182.77 tok/s |
| Same investigation | v51 | 192,574 → 199,194 | 209.76 s | 1.82 s | 184.10 tok/s |
| Same investigation | v52 | 192,574 → 199,194 | 209.69 s | 1.83 s | 184.56 tok/s |
| Same investigation | v53 | 192,574 → 199,194 | 209.52 s | 1.80 s | 185.38 tok/s |
| Same investigation | v54 | 192,574 → 199,194 | 209.78 s | 1.80 s | 184.84 tok/s |
| Same investigation | v55 | 192,574 → 199,194 | 209.74 s | 1.82 s | 185.42 tok/s |
| Same investigation | v56 | 192,574 → 199,194 | 208.99 s | 1.81 s | 185.17 tok/s |
| Same investigation | v57 | 192,574 → 199,194 | 209.55 s | 1.80 s | **186.73 tok/s** |
| Fix duplicate invoice totals | v30 | 251,669 → 253,404 | 286.30 s | 312 ms | 183.84 tok/s |
| Decide whether a release passes CI | v30 | 248,830 → 251,539 | 284.52 s | 343 ms | 182.66 tok/s |
| Trace rare experts, 96 protected per layer | v30 | 251,633 → 256,318 | 288.50 s | 2.57 s | 159.35 tok/s |
| Same discussion, 16 protected | v30 | 251,633 → 256,318 | 290.07 s | 2.36 s | 160.96 tok/s |

The [v57 workload comparison](docs/PACKED_ACTIVATIONS.md#four-turn-agent-session) shows why the fixed prompt and the agent review differ. Batches of four or more positions consumed 69.16% of verification time on the fixed prompt and 22.50% in the cache review. The investigation averaged 1.88 visible intervals per verification round, versus 4.17 on the fixed prompt. It requested 22.36 GB of expert weights. Both context and text changed, so these measurements cannot isolate a context-length penalty.

The [interactive pacing report](benchmarks/README.md#compare-delivery-within-a-reply) compares v56 and v57 within each reply. The slowest 64-interval window went from 211.95 to 211.91 tok/s on the fixed prompt and from 116.22 to 117.07 tok/s during the agent investigation. Run `python tools/pace_report.py --v57` and open `results/v57-pacing.html`.

**Task quality matters.** The invoice repair failed. The release checker passed 19 revised cases twice, but the model misstated the aggregate speed. The first cache-review answer reached its 1,536-token cap and contained a calculation error. [Per-turn data](benchmarks/sessions.csv) includes EOS, accepted proposals, traffic, latency and individual checks. A passing check can cover just one part of a task.

## How it works

- **Hybrid backbone.** Forty blocks alternate three Gated DeltaNet layers with one sparse attention layer. Four residual streams connect the blocks. The engine handles recurrent state, convolution history, sparse attention pages and n-gram boundaries during restores.
- **Batched verification.** A five-layer BF16 DFlash2 model proposes up to seven tokens. The target processes the pending token and proposals together, reusing weights across positions. The policy chooses widths of 1, 2, 3, 4, 6 or 8 using confidence and measured costs.
- **Full target sampling.** The v55 through v57 drafts use 26,624 source-ranked rows. Versions v45 through v54 use 24,576. The v44 draft uses a prompt-aware subset of 65,536 rows. The target samples over its full 248,320-token vocabulary. On a mismatch it emits the target’s correction and discards speculative state beyond the committed prefix.
- **CUDA execution.** Custom packed matrix kernels, warp reductions and CUDA Graphs reduce repeated work. The v32 proposal attention path uses TF32 inputs and FP32 accumulation. The target retains its original mixed quantization.
- **Memory placement.** Prefill and decode use different layouts. The engine moves weights into a resident expert cache after prefill, protects hot entries and overlaps demand transfers with arithmetic where possible.

See [the architecture guide](docs/ARCHITECTURE.md) for source links and [the profiling notes](docs/PERFORMANCE.md) for Nsight results, hardware limits and experiments that lost performance.

## Build and run

### Requirements

- Windows x64, Visual Studio 2022 Build Tools with MSVC and Windows SDK, CUDA Toolkit 13.3, CMake 3.24 or newer and Ninja. The build targets SM 86.
- PowerShell 7 for the examples. The benchmark tooling also uses Python. The native CLI runs independently of Python.
- The two [Unsloth Qwen4-35B-A3B GGUF shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/baa46a43ed24a6d0a8f058087cab2cae7f4e84cd/UD-Q4_K_XL). The experimental verifier additionally needs the matching [incoai DFlash2 model](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7).
- Use a free GPU for the long runs. The 150K tests used about 46 GiB of peak process working set and left as little as 748 MiB free on the GPU at stream boundaries. Other cards and smaller RAM configurations are unverified.

### Compile

Open an **x64 Developer PowerShell for VS 2022** with `nvcc`, `cmake` and `ninja` on PATH.

```powershell
git clone https://github.com/notmike101/qraft.git
Set-Location qraft
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target qwen verify host_workers selector_test
ctest --test-dir build -R '^(verify|host_workers|selector_test)$' --output-on-failure
```

These two host tests check scheduling and CPU worker behavior. Other tests exercise CUDA, load the model or expect prior campaign artifacts. The original `run.ps1 build` uses the development machine’s Visual Studio path. The commands above use the current developer shell.

### Place the weights

```text
C:\models\Qwen4-35B-A3B\
├── UD-Q4_K_XL\
│   ├── Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
│   └── Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
└── DFlash2\
    └── model.safetensors
```

The CLI accepts `--root` for another model directory. The speculative research executable expects the exact default paths. Check the [recorded SHA-256 values](benchmarks/README.md#model-files) before using the supplied tensor offsets. Model weights are separate downloads.

### Generate text

```powershell
.\build\qwen.exe --ctx 4096 --chunk 64 --graph --reuse --tokens 256 --prompt "Write a Python function to merge closed intervals."
.\build\qwen.exe --ctx 8192 --chunk 64 --sample --seed 17 --tokens 512 --file .\question.txt
```

Supply UTF-8 user text without chat control tokens. The CLI writes generated text to stdout and timing information to stderr. It defaults to greedy decoding with reasoning off. The sampled benchmark uses temperature 1, top-k 20 and top-p 0.95. A process releases its allocations when it exits. There is no HTTP listener.

For long-context experiments, follow the [benchmark instructions](benchmarks/README.md). They distinguish the baseline CLI, the speculative executable, and the Python agent harness.

## Validation and limitations

The saved v57, v56, v55, v54, v53, v52, v51, v50, v49, v48, v47, v46, v45, v44, v43, v42, v41, v40, v39, v38, v37, v33, v32, v30 and v4-slim runs used the same fixed input and seeds 16–21. They matched on all 4,262 visible token IDs, rendered output bytes and twelve EOS stops. The matched v30, v32, v33, v39, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51, v52, v53, v54, v55, v56 and v57 cache investigations produced the same 4,515 output tokens. These checks establish parity for the recorded inputs. They do not establish general model accuracy. The fixed answers still fail one included assertion and three fractional-input probes across the six seeds.

Qraft is a research snapshot for this model and hardware. The repository includes the native code, experiments, tests, selected calibration inputs and benchmark tables. Some historical analysis scripts depend on earlier binaries, local fixtures and profiler captures that are absent from the checkout. The documented reproduction paths identify those boundaries.

## Acknowledgments

[Nowayz/strix-qwen4](https://github.com/Nowayz/strix-qwen4) informed the work on feature taps, prefix restoration and grouped expert computation. Its HIP implementation targets Strix Halo. Qraft executes its own CUDA kernels on NVIDIA hardware. The [original MIT notice](refs/LICENSE) belongs to the Strix reference. The checkpoint and draft are distributed by their respective publishers.
