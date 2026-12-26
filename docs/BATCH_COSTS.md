# Batch size and the slowest reply

[Performance history](PERFORMANCE.md) · [Price replay](../benchmarks/v56-prices.csv) · [Eight restored runs](../benchmarks/v56-saved.csv)

The [26,624-row proposal table](DRAFT_COVERAGE.md) let v55 deliver 315.50 visible tok/s across two fresh starts. It still left seed 16 under 300 once and seed 17 under 300 twice. The second reply used 133 target rounds. It had 27 single-position rounds, 19 pairs and 19 triples. Could the engine save enough time by checking more pairs when draft confidence is marginal?

## Decision and calibration

Each batch includes the pending token. The engine can check zero to seven additional proposals. The [existing decision rule](VERIFY_COSTS.md#decision-rule) scores each width using the expected number of committed tokens minus a price. It uses the seven probabilities from the current draft pass and one fixed price table for every request. Only the price differences matter.

We changed the six values passed to `--width-ms`. The marginal rate remains 250 tok/s. The v54 executable, v55 DFlash2 table, full target sampler, expert layout, KV split and rollback logic are unchanged.

The local audit ran the v55 control and then repeated it with `--audit-draws results/v56-draw.csv`. The audit replays the proposal model at all 2,131 committed positions after generation. It compares the live decisions, outputs, stops, requests and accepted lengths against the original run. Timing the diagnostic would include extra work, so the timed comparison keeps it separate.

The [replay](../tools/prices56.py) varies the last five prices in quarter-millisecond increments up to ±0.75 ms around v55. It keeps successive price increases between 0.75 and 2.25 ms per additional position. That leaves 9,947 tables. For each table, it chooses a width **before** looking at how many of the proposals matched. The match count only advances the simulated position. No answer, seed, token index or audit data enters the live decision.

To estimate elapsed time, the replay charges each width its mean round cost in the two earlier fresh starts of the same reply. It adds the estimated change in work to the previously measured streaming time. This accounts for the observed difference in expert traffic between fresh and warm requests only in the average cost. A different schedule can change the routes, transfers and time per round. The independent sensitivity check uses a historical four-turn draft audit with the v55 agent cost curve. That older audit used a different proposal configuration.

| Rule | Prices for widths 1, 2, 3, 4, 6, 8 in ms | Estimated minimum tok/s | Estimated pooled tok/s | Historical agent time saved |
| --- | --- | ---: | ---: | ---: |
| Control | 8, 9.5, 11, 12.5, 15.5, 18.5 | 293.72 | 315.50 | 0 |
| Edge | 8, 9.25, 11.25, 13, 15.5, 17.75 | 300.42 | 314.24 | −0.27% |
| Bend | 8, 9.25, 11.25, 13, 16, 18.75 | 300.03 | 316.06 | −0.25% |
| Compact | 8, 9.25, 10.5, 12.25, 15.25, 18.75 | 299.84 | 313.80 | +0.02% |

The estimated minimum uses the average time for each seed across starts. The qualification test checks each reply separately. The screen used the same prompt and six seeds as the performance target, so these estimates cannot establish generalization. The four-turn conversation is the separate workload check.

## Both orders on a restored prefix

[All 48 streams](../benchmarks/v56-saved.csv) used the same executable and restored 150,000 tokens. Each process started with a new expert cache and served six replies. We ran control, edge, bend and compact, followed by compact, bend, edge and control. The diagnostic ran after the first control. Every run reproduced the fixed token IDs, output bytes and EOS stops. Each rule matched its six predicted batch histograms in both orders. Free device memory at reply boundaries was 776 MiB.

| Rule | First pooled tok/s | Reverse pooled tok/s | Paired pooled tok/s | Median | Slowest | At least 300 | Rounds per process |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 315.28 | 319.76 | 317.50 | 316.96 | 294.93 | 9/12 | 516 |
| Edge | 318.61 | 318.89 | 318.75 | 313.97 | 304.40 | 12/12 | 510 |
| Bend | 320.64 | 320.03 | 320.33 | 315.96 | 303.01 | 12/12 | 516 |
| Compact | 317.77 | 317.81 | 317.79 | 312.67 | 300.67 | 12/12 | 518 |

**Edge** had the highest minimum in each order. Its pooled rate beat the control in the first order and trailed it in the second. Bend had the best aggregate throughput. We chose edge for the fresh trial because the minimum was the outstanding constraint.

On seed 17, edge used 17 single-position rounds and 35 pairs, compared with 27 and 19 on the control. It also used 39 batches of eight, up from 33. The total fell from 133 to 127 rounds. Across all six replies, expert transfer requests increased from 1,810.74 to 1,814.63 MB and KV requests from 510.23 to 519.77 MB per process. Changing when the draft stops can change the expert and page requests even though the committed sequence stays identical.

## Reproducing the development screen

Use Python with NumPy and assertions enabled. Run `python tools/prices56.py` from the repository root to check the published histograms, generation rates, output fingerprints, memory and transfer counts. The [input table](../benchmarks/v56-prices.csv) records the predicted changes in time relative to v55 for the four selected rules. The estimated agent changes use a historical workload. No model is required to audit the published tables.

For the local experiment, start with the six-reply restored `v55-code26` arguments described in the [proposal study](DRAFT_COVERAGE.md#reproduction). Copy the same executable to a new path for each run. Change only the value of `--width-ms` using `PRICES` and the order in `ORDER` in the [replay script](../tools/prices56.py). The separate audit appends `--audit-draws results/v56-draw.csv` to the control. Run `python tools/prices56.py export` only with the original binary archives, histories and audit logs. That mode recomputes the grid and checks the source of each measurement before writing the two tables.

## Two fresh starts

The [v56 command](../benchmarks/v56-args.json) differs from the [v55 command](../benchmarks/v55-args.json) only in the six prices. The executable fingerprint also matches. Each process loaded the model, evaluated 150,000 coding tokens and generated one reply plus five prefix hits. The original 512 output positions were available to each request. Neither process ran under a profiler.

| Seed | Tokens | Rounds per reply | A tok/s | B tok/s | A time saved vs v55, ms | B time saved vs v55, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 380 | 91 | 300.16 | 301.76 | −2.12 | 11.49 |
| 17 | 483 | 127 | 298.86 | 299.17 | 25.63 | 32.45 |
| 18 | 349 | 84 | 319.24 | 317.77 | −30.97 | −31.49 |
| 19 | 284 | 70 | 304.35 | 306.72 | −44.24 | −29.69 |
| 20 | 365 | 88 | 307.81 | 306.90 | −15.74 | −9.97 |
| 21 | 270 | 50 | 372.55 | 369.97 | −17.10 | −15.37 |

The [twelve streams](../benchmarks/coding150k.csv) delivered 4,250 intervals over 13.598 seconds. Start A pooled at 312.50 tok/s and B at 312.59. Together they reached **312.55 tok/s**, up 104.71% from v4-slim and down 0.93% from v55. The median was 306.81 tok/s. Including time to first token gives 2.387 tok/s across the two fresh requests and 12.93 tok/s across all twelve.

Both fresh first replies cleared 300 tok/s. Only the two seed 17 replies missed. Together they need **10.57 ms** less streaming time to meet the individual requirement, down from 72.77 ms across three replies on v55. Start A needs 6.137 ms and B needs 4.434 ms. A uniform saving of about 48.3 microseconds per round would cover the larger deficit if it all reached the visible interval. Timing variation between processes can exceed this margin.

### What changed

The [width counts](../benchmarks/v56-seed-widths.csv) matched the offline predictions and restored runs. Seed 17 accepted six more proposals, saving six rounds despite verifying more total positions. Per start, time in the draft phase fell from 191.13 to 184.62 ms and the target verification phase fell from 1,439.03 to 1,417.07 ms for this reply. The phase totals include terminal EOS work. Streaming time ends at the last visible token.

The improvement did not carry to the other warm replies. Over the entire six-reply schedule, batches of eight rose from 158 to 186. The engine checked 1,953 proposals and accepted 1,621, compared with 1,912 and 1,615 on v55. The [average round](../benchmarks/v56-cost.txt) rose from 13.053 to 13.331 ms. Expert misses rose from 819 to 829 and KV page fills from 62,284 to 63,448. Combined requests went up 32.56 MB per process. The balance between fewer rounds and more work per round favors v55 for pooled generation and v56 for the slowest reply.

### Prefill and hardware

[Prefill](../benchmarks/v56-prefill.csv) took 155.69 and 157.60 s. First tokens arrived after 157.01 and 158.91 s, excluding 8.97 and 8.99 s of model loading. Median warm TTFT was 0.365 ms. The price change takes effect after prefill. The same 36 sweep copies transferred 17,515,413,504 bytes per start. These results show no prefill improvement.

[Hardware samples](../benchmarks/v56-host.txt) recorded PCIe 3.0 ×8, 100% median GPU utilization in prefill and 98% in generation. Generation used roughly one CPU core on average. Sampled GPU receive rates during generation had medians of 316 and 334 MiB/s. WDDM process usage peaked at 22.38 GiB dedicated and 23.04 GiB shared. Minimum sampled available system memory was 69.27 GiB. The engine reported 680 MiB free at every reply boundary. Sampling cannot rule out shorter memory spikes.

### Output checks

All 4,262 visible token IDs, rendered bytes and twelve EOS stops matched v4-slim. The [existing answer tests](../tests/quality.py) still found the failed assertion in seed 17 and the fractional-input failures in seeds 17, 19 and 20. Each function passed 100 integer cases after isolating seed 17 from its assertion. The price change preserved the recorded answers, including their mistakes.

Run `python tools/check56.py` to recalculate each rate from the [published gaps](../benchmarks/v56-pacing.csv) and compare the ID and text fingerprints with v4-slim. Run `python tools/width48.py --v56` for the verification time by width. The local archive checks additionally compare the actual IDs, rendered bytes, commands and execution schedules across starts.

## Nsight Systems comparison

The [four captures](../benchmarks/v56-reply.csv) include every verification round from the first token through EOS on seed 17. We profiled the same 26,624-row draft, in control, edge, edge, control order. The capture build had 8,891 expert slots in every run. The restored speed tests used 8,905 and the fresh starts used 8,939. Each trace contains the same two recorded replies and an identical prelude width histogram for the corresponding rule. The profile script stops collection before the closing newline.

| Metric for the second reply | Control first | Edge first | Edge second | Control second |
| --- | ---: | ---: | ---: | ---: |
| Kernel events in capture | 152,561 | 147,843 | 147,843 | 152,561 |
| Target rounds | 133 | 127 | 127 | 133 |
| Sum of target GPU spans, ms | 1,397.24 | 1,365.23 | 1,358.68 | 1,390.03 |
| Time in target graph launch API, ms | 168.19 | 156.91 | 213.63 | 190.57 |
| Resident expert gates, ms | 271.19 | 267.87 | 267.55 | 269.00 |
| Expert down projections, ms | 170.29 | 169.19 | 166.93 | 173.02 |
| Attention and DeltaNet input projections, ms | 197.54 | 190.06 | 190.32 | 195.76 |
| Expert fills, ms | 44.23 | 43.41 | 43.24 | 44.79 |
| KV fills, ms | 20.10 | 19.98 | 19.61 | 19.77 |

For each verification graph, the GPU span starts at the first kernel and ends at the final candidate selection. Summing those spans gives **32.01 ms and 31.35 ms less GPU time** with the new schedule. The input projections saved 7.48 and 5.45 ms. Expert fills changed by less than 1.6 ms. The categories can overlap. These traces support a compute saving on this reply. The sign of the launch API difference changed with run order. Node tracing adds overhead, so the speed comparison comes from the separate unprofiled starts.

The [reader](../tools/trace56.py) checks binary identity, command, checksum, captured text, widths, kernel counts and the graph boundaries. Use `python tools/trace56.py` with NumPy to check the public rows. To collect new data with the same setup, follow the [reply capture instructions](WARM_REPLY.md#reproduction) and use `-Arm v56-control` and `-Arm v56-edge` with `-Reply 1`. The local labels are `v56-full17-control`, `v56-full17-edge`, `v56-full17-edge2` and `v56-full17-control2`. Use new labels when repeating the captures. The export mode requires the original labels and local SQLite reports.

## Four-turn agent session

The [frozen cache investigation](../benchmarks/sessions.csv) used the same 74 source files, tool feedback and prompts as v55. It opened with 192,574 input tokens and reached 199,194 occupied positions. The v56 run is `agent54-cache-pricesedge`, using the same v54 executable and v55 draft table.

| Task | Tokens | v55 rounds | v56 rounds | v55 tok/s | v56 tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trace | 1,536 | 856 | 851 | 176.78 | 176.94 |
| Traffic | 612 | 331 | 328 | 188.47 | 188.13 |
| Speed bound | 1,185 | 592 | 588 | 195.18 | 196.43 |
| Handoff | 1,182 | 637 | 637 | 186.35 | 184.21 |

All four turns reproduced the recorded inputs, 4,515 output IDs, text and stops. The first answer still reached the length cap and retained its arithmetic error. Streaming took 24.362 seconds, 33 ms more than v55. The pooled result was **185.17 tok/s**, down 0.14%. One session per configuration gives little evidence of a reliable difference that small.

The new prices moved the number of two-position rounds from 773 to 1,095. This workload committed 1.88 visible intervals per round. [Widths four and above](../benchmarks/v56-session-widths.csv) used 22.49% of verification time, compared with 69.17% for the fixed prompt. Even with twelve fewer rounds, target verification used 46.90 ms more time. Drafting saved 4.02 ms. The engine requested 22.36 GB of expert weights and 3.64 GB of KV data over PCIe 3.0 ×8. Device memory free at turn boundaries stayed at or above 800 MiB.

Prefill took 208.99 s. The first token arrived after 210.41 s. The median wait on follow-ups was 1.81 s, with 142.53 tok/s including those waits. Counting loading and all input processing, the 252.47 s process delivered 17.88 tok/s.

The slowest 64-interval window improved from 114.75 to 116.22 tok/s on the investigation but fell from 222.05 to 211.95 on the fixed prompt. The fixed replies also had 15 gaps above 20 ms, up from 10. Whole-reply rates and local pauses can move in opposite directions. Run `python tools/pace_report.py --v56` to compare all sixteen replies.

## Live reproduction

The [benchmark guide](../benchmarks/README.md#fixed-150k-experiment) shows how to run the published argument files directly. To record both starts using the full Windows harness, use the commands below with local weights and a Release build. Substitute the path of your `spec150.exe` and choose fresh labels. The qualifier returns exit code 2 if either rate requirement fails.

```powershell
.\tools\qualify-spec150.ps1 -Label v56-live-edge -Exe build/split54/spec150.exe -GroupDraft -HostSix -SplitFill -DraftWorkspace -ByteGate -JointPanels -StaticQ8 -SingleGate -PageFilter -InterleaveGate -MultiRow -LaneMixer -BiasGate -DraftTiles -SignedDown -SignedHead -FinishDown -TensorWindow -FinishGate -FinishPanel -TileNorm -GroupThree -ShiftGate -TileHead -RowQ8 -ScorePanel -RoutePanel -PanelDown -ColdSeparate -PromptExperts -WidthMs '8,9.25,11.25,13,15.5,17.75' -MarginalRate 250 -DualGate -BatchQ8 -GraphList -QueueCommit -MaskRoutes -HotExperts -FloatMatrices -HcVec -HostPack -Loan -FastAttention -Panels -ScalarFast -RouteCodes -BatchedRouter -HostWorkers 8 -HostLoad -WideSweep -Quad -Calibrated -PromptVocab -SourceRanks benchmarks/python314.ids -Vocab 26624 -RotateState -FutureKV -PleRows -MixRows -QueueReplay -LaneSelector -DirectJournal -PrimeGraphs -ShortGate -VectorGate -SplitPages -FusedVerification
```

For the four-turn comparison, the local `agent15-cache-b` archive supplies the frozen opening history. The [agent guide](../benchmarks/README.md#new-multi-turn-investigation) explains how to prepare a new history from the current source tree. A new history will have a different token count.

```powershell
.\tools\bench-agent.ps1 -Case cache -Tag pricesedge -Candidate build/split54/spec150.exe -SourceRanks benchmarks/python314.ids -DraftRows 26624 -WidthMs '8,9.25,11.25,13,15.5,17.75' -MarginalRate 250 -RotateState -FutureKV -PleRows -MixRows -QueueReplay -LaneSelector -DirectJournal -PrimeGraphs -ShortGate -VectorGate -SplitPages -Frozen
```

## Sensitivity to smaller price changes

The results from the first two fresh starts left both seed 17 replies below 300 tok/s. We repeated the offline search at 0.125 ms spacing with the same range and slope limits. For each reply, we predicted the cost from both the v55 and v56 measurements and kept the slower estimate. We applied the same six prices to every reply. The recorded matches advance the simulator only after the decision.

Out of 217,503 candidate schedules, **one** had a projected minimum above 300 tok/s. The prices were `8,9.375,10.625,12.875,15.5,17.75`. The minimum of the six estimates was 300.47 tok/s and the pool was 313.65 tok/s. None reached 301 tok/s on the slowest reply. These estimates average the two starts of each version before comparing schedules. They are highly sensitive to the particular workload and cannot establish that all twelve streams will pass.

[The additional replay](../benchmarks/v56-sensitivity.csv) predicts that the smaller price difference between two and three positions will move many rounds to three. On seed 17 the prediction is 29 triples, up from 13, and 22 pairs, down from 35. The predicted round count falls from 127 to 126.

### What actually ran

We ran [four more restored processes](../benchmarks/v56-pairs.csv) with the same binary and prompt, in edge, fine, fine, edge order. Both fine runs took 507 rounds, compared with the forecast of 506. The edge schedule needed 510. All four runs produced the same 2,131 visible IDs, bytes and six EOS stops per process.

| Rule | First pooled tok/s | Reverse pooled tok/s | Combined tok/s | Minimum tok/s |
| --- | ---: | ---: | ---: | ---: |
| Edge | 317.50 | 317.64 | 317.57 | 304.30 |
| Fine | 316.55 | 317.78 | 317.16 | 299.23 |

The candidate lost 5.07 tok/s at the minimum and 0.40 tok/s pooled. It requested 860 expert loads and 63,683 KV pages per process, compared with 859 loads and 63,448 pages for edge. It did not advance to the fresh trial.

### Why the estimate missed a round

We repeated the diagnostic with fine prices. Across 2,131 positions, the recorded target feature hashes and target mass values matched those from the control. At least one of seven draft confidence values changed at 1,805 positions. The number of sequentially matching proposals changed at one position. We did not establish exactly which operation caused the confidence differences.

Applying the fine rule to both sets of confidence values at the positions actually visited by fine gave three different choices. The margin is the difference between the two highest scores in expected tokens after charging for time. Positions count from zero.

| Seed | Position | Forecast width | Observed width | Forecast margin | Observed margin |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 128 | 2 | 3 | 0.001849 | 0.000623 |
| 16 | 148 | 4 | 6 | 0.008089 | 0.003616 |
| 17 | 89 | 6 | 3 | 0.005854 | 0.002473 |

On seed 16 both changes kept the same number of positions. On seed 17 the draft matched six proposals at position 89. The live decision retained three positions including the pending token, where the forecast would have kept six. The next round therefore started at a different point. This explains the extra round and the change in width counts. The [confidence comparison](../benchmarks/v56-confidence.csv) keeps the observed differences separate from the forecast.

Run `python tools/sensitivity56.py` and `python tools/confidence56.py` to audit the published results. The former checks the measured deviations against both orders, including the extra round on seed 17. The latter checks the summary of differences at live decision points. Their `export` modes require the original local archives and both draw diagnostics. For the fine diagnostic we appended `--audit-draws results/v56-fine-draw.csv` to the same fine command used for timing.
