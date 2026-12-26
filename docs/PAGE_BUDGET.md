# How to divide GPU memory between attention pages and experts

[Cache replay](../tools/budget54.py) · [Allocation table](../benchmarks/v54-budget.csv) · [Placement tests](../benchmarks/v54-placement.csv) · [Restored requests](../benchmarks/v54-saved.csv)

At 150,000 occupied tokens, one sparse attention layer generated more than half of the prompt KV transfer requests on the fixed coding workload. The optional `--split-pages` setting moves slots from quieter layers to busier ones. It keeps the same total prompt cache space. The model can still retrieve every selected page, and all positions after 150,000 have permanent storage. The ordinary layout remains available by leaving the flag off.

## Expert cache misses

The [previous timing analysis](SHORT_GATES.md#where-warm-replies-saved-time) grouped fills by whether a policy could have avoided them with the existing startup placement. A different question is how often the model needs an expert that it already used and subsequently evicted. The [new replay](../tools/placement54.py) tracks first use across the entire six-reply process, including rejected proposals. The expert cache persists when the model restores the prompt.

| Seed | Absent at startup, first use | Resident at startup, evicted before first use | Previously used, then evicted |
| ---: | ---: | ---: | ---: |
| 16 | 302 | 77 | 0 |
| 17 | 101 | 75 | 0 |
| 18 | 37 | 32 | 0 |
| 19 | 21 | 34 | 0 |
| 20 | 42 | 64 | 2 |
| 21 | 11 | 20 | 1 |
| Total | 514 | 302 | 3 |

Only three of 819 fills restored an expert used earlier in generation. On seed 17, all 176 fills occurred on first use. The 101 initially missing experts required 211.25 MB. The other 75 required 157.88 MB, even though their weights had already been transferred at startup. This clarifies what the earlier estimate of about 22 ms for those 75 loads means. Protecting recently used experts would have little direct effect on this particular reply. Which untouched experts to keep is the harder problem. This workload is unusually repetitive and starts with 8,939 of 10,240 experts resident.

### Independent placement tests

The current [calibration](../tools/answerprior150.py) counts routes on a different Python project. Two [additional tasks](../tools/calibrate54.py) generated a Markdown outline parser and a CSV exporter review. Each task started 16 independent samples, using seeds 1451–1466 and 1879–1894 respectively. Each supplied 8,176 routed positions from 512-token answers. No generated source ran. Each calibration histogram covers 40 layers and 256 experts per layer.

The [experiment](../benchmarks/v54-placement.csv) held the expert pool budget at 18,673,296,128 bytes. It applied the existing 0.001 prompt weight to each calibration distribution. Mixtures gave their components equal weight. The test then replayed the recorded fixed workload without changing the model's routing choices.

| Calibration | Slots | Misses | Requested MB | Seed 17 misses |
| --- | ---: | ---: | ---: | ---: |
| Existing coding task | 8,939 | 819 | 1,728.93 | 176 |
| Outline parser | 8,943 | 938 | 2,001.90 | 197 |
| Exporter review | 8,938 | 1,035 | 2,182.60 | 201 |
| Existing and outline | 8,942 | 878 | 1,870.14 | 185 |
| Existing and review | 8,939 | 903 | 1,903.47 | 180 |
| All three | 8,945 | 954 | 2,034.40 | 200 |

The broadest new histogram observed 9,572 distinct layer and expert pairs, compared with 9,327 in the existing calibration. Broader coverage did not lower requests on this prompt. The existing calibration files remain unchanged. Each alternative changes startup ranking and eviction scores together. No test routes feed the engine.

## Page audit and allocation

The diagnostic `--audit-pages` runs alongside `--audit-experts` on the uniform layout. It records the full startup ordering and every logical selection before the [FIFO](../src/kvfifo.cuh) converts page IDs to physical slots. Each attention layer selects 512 blocks per verified position. An eight-position round can therefore request up to 4,096 distinct pages. All hits in a batch must remain live until attention finishes. The [replay](../tools/budget54.py) protects their union, fills each distinct missing page on its first occurrence and carries the eviction cursor between replies. This includes rejected verification positions. The diagnostic allocates 32 MiB of extra device storage and its timings are excluded.

The diagnostic reproduced all 2,131 IDs, rendered bytes, EOS stops, 518 batch widths and per-reply KV counts from each fresh v53 start. The expert requests in every recorded batch matched the earlier v50 route trace. The simulator checks every layer of the diagnostic before applying another budget. It uses the true fresh expert budget, since the restored diagnostic has 8,909 expert slots and the fresh starts have 8,939.

The [uniform capacity sweep](../benchmarks/v54-budget.csv) evaluates 11 page counts while giving any saved memory to expert storage. Reducing every layer to 8,000 pages lowered requested expert weights by 329 MB but added about 791 MB of page traffic. Increasing every layer to 16,000 reduced combined requests by 84 MB, at the cost of 82 MB more on the opening reply. This led to a test of unequal sizes.

| Attention layer, zero-based | Uniform pages | Split pages | Uniform MB | Split MB |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 12,000 | 20,000 | 455.64 | 132.24 |
| 3 | 12,000 | 10,000 | 49.27 | 86.94 |
| 4 | 12,000 | 10,000 | 31.64 | 44.97 |
| 5 | 12,000 | 10,000 | 23.69 | 33.23 |
| 6 | 12,000 | 10,000 | 32.04 | 45.61 |
| 7 | 12,000 | 11,000 | 43.61 | 55.59 |
| 8 | 12,000 | 11,000 | 33.42 | 42.32 |
| 9 | 12,000 | 14,000 | 116.01 | 69.37 |

Layers 0 and 1 stay fully resident. The other eight share 96,000 pages of 8,192 bytes each, totaling 750 MiB. Each directory reserves room to index up to 20,000 pages, adding 250 KiB of metadata across eight directories in both arms. Each logical page contains four tokens. The [relocation code](../src/engine.cuh) compacts layers in reverse order. For each layer the suffix moves up by the number of bytes the later layers release. Copy segments are capped at that distance to avoid overlapping device copies.

The split setting was selected on this workload. It uses only eight constant capacities during inference. There are no stored prompt page IDs, seeds, generated answers or future access hints in the policy.

## GPU checks

The [FIFO test](../tests/kvfifo.cu) compares the GPU directory and every word of the selected pages against a CPU reference at each of the five deployed capacities. It covers cursor wrap, fully missing batches, shared pages, protected hits and suffix rows. Each capacity passed 176 steps and 147,456 page checks. Both layouts passed suffix relocation at 150,001, 177,017, 192,574, 219,602 and 262,143 occupied tokens, including overlapping source and destination ranges. The [test log](../benchmarks/v54-fifo-test.txt) records all ten cases.

## Restored prefix comparison

The [four processes](../benchmarks/v54-saved.csv) used one standalone binary and identical arguments except for `--split-pages`. Every process produced the same 2,131 output tokens, six EOS stops, 518 rounds, 1,918 proposals, 1,613 accepted proposals and 855 expert fills. Free device memory at reply boundaries was 776 MiB. The page counts exactly matched the offline prediction on every reply.

| Order | Uniform tok/s | Split tok/s | Gain |
| --- | ---: | ---: | ---: |
| Uniform first | 315.18 | 319.55 | 1.39% |
| Split first | 318.18 | 319.08 | 0.28% |
| Pooled | 316.68 | 319.32 | 0.83% |

Mean sampled GPU clocks were 1,687.5 MHz in both arms. The slowest stream rose from 297.19 to 298.75 tok/s. Seed 17 saved 5.84 ms on average. Requested KV traffic fell from 95,864 to 62,289 pages, a 35.02% reduction. Copies can overlap with other GPU work. The traffic difference alone does not determine elapsed time. These process timings exclude full prefill.

## Two fresh 150K starts

Two independent unprofiled processes evaluated all 150,000 input tokens, generated the first answer with a 512-position reserve and restored the prompt for five more replies. The [arguments](../benchmarks/v54-args.json) add only `--split-pages` to v53. Model, sampling, input IDs and seeds are unchanged. No audit or profiler ran during qualification.

| Seed | Tokens | Start A, tok/s | Start B, tok/s | Uniform KV misses | Split KV misses |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 380 | 299.54 | 300.72 | 18,949 | 15,814 |
| 17 | 483 | 293.66 | 291.47 | 22,092 | 13,712 |
| 18 | 349 | 328.34 | 328.69 | 17,492 | 9,304 |
| 19 | 284 | 318.53 | 318.52 | 12,294 | 6,766 |
| 20 | 365 | 305.89 | 305.23 | 14,741 | 10,163 |
| 21 | 270 | 377.31 | 380.95 | 10,296 | 6,530 |

Both fresh processes reproduced the per-reply KV predictions exactly. Expert requests held at 819 fills and 1,728,929,792 bytes per process. KV requests fell from 785,317,888 to 510,271,488 bytes per process. Together the two categories fell from 1.183 to 1.054 MB per visible interval, a 10.94% reduction. For the ten prefix hits the drop was from 0.895 to 0.752 MB per interval. These are engine counters for requested payloads. They exclude other traffic on the shared PCIe link.

The [two starts](../benchmarks/coding150k.csv) delivered 314.45 and 314.35 tok/s. Pooled generation rose from 312.59 to **314.40 tok/s**, 0.58% over v53 and 105.93% over v4-slim. Streaming took 13.518 s for 4,250 first-to-last intervals. Including the first-token wait gives 2.40 tok/s on the two fresh requests and 13.01 tok/s across all twelve.

Nine replies cleared 300 tok/s, up from seven. The worst rate fell from 292.50 to 291.47 tok/s. The [remaining deficits](../benchmarks/v54-seed-widths.csv) are 1.92 ms on the first opening reply and 34.70 and 47.05 ms on seed 17. The pooled threshold was met. The per-stream requirement failed. These small timing changes include clock and process variation.

The [verification schedule](../benchmarks/v54-fixed-widths.csv) matched v53 on all widths, accepted proposals and rollbacks. The [mean round](../benchmarks/v54-cost.txt) took 13.048 ms, including 11.492 ms of verification. On seed 17 the 482 intervals still require 133 rounds, averaging 12.39 ms against a 12.08 ms budget. The slowest case would need 3.24% less verification time across all widths, or 4.94% less if improvements were confined to widths four through eight, assuming other costs stay fixed.

### Startup, resources and correctness

[Full prefill](../benchmarks/v54-prefill.csv) took 154.26 and 157.24 s. The first visible token arrived after 155.58 and 158.56 s, excluding 9.16 and 9.23 s of model loading. Median warm time to first token was 0.324 ms. The mean prefill changed by +0.39 s from v53 with the same 36 sweep copies. The layout changes page placement after prefill.

[Host and GPU sampling](../benchmarks/v54-host.txt) recorded PCIe 3.0 ×8 under load, 98% median generation GPU utilization, and median GPU receive rates of 224 and 388 MiB/s from 16 generation samples per process. WDDM peak process allocations were 22.38 GiB dedicated and 23.03 GiB shared. Peak working set was 45.96 GiB and the minimum sampled available system memory was 69.61 GiB. The engine reported 688 MiB free at the reply boundaries. Those readings do not establish a continuous minimum.

All 4,262 visible IDs, rendered bytes and twelve EOS stops matched the baseline. The [quality checks](../tests/quality.py) again found one failed assertion in seed 17 and fractional-input failures on seeds 17, 19 and 20. Each implementation passed the 100 integer probes after isolating seed 17 from its failing self-test. Identical outputs preserve these errors.


## Where the warm replies saved time

The [per-round replay](../benchmarks/v54-requests.csv) records counts only. The [comparison](../tools/warm54.py) checks the simulated counts against each reply’s measured KV requests and matches the start of each output burst across v53 and v54. The 424 warm rounds in each start have identical widths, committed lengths, expert requests and previous rollback work. Each start has 407 rounds with fewer page requests, 16 with more and one with no change.

| Seed | KV saved per start, MB | Rounds requesting fewer pages | Stream time saved A, ms | Stream time saved B, ms |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 68.65 | 130 / 133 | 2.97 | −5.85 |
| 18 | 67.08 | 82 / 82 | 10.10 | 20.81 |
| 19 | 45.29 | 68 / 69 | 2.14 | 5.45 |
| 20 | 37.50 | 84 / 90 | 30.07 | 9.28 |
| 21 | 30.85 | 43 / 50 | −6.85 | 5.88 |
| All warm | 249.36 | 407 / 424 | 38.43 | 35.56 |

The table uses the complete visible stream. The individual gaps before a burst exclude delivery within that burst. On the slower seed 17 run, 86 of the 133 gaps shortened. The first 100 together saved 9.02 ms. The last 33 cost 14.85 ms more than in v53. The same tail cost 0.67 ms more in start A. The two runs requested the same pages under the deterministic replay, so these timings alone cannot identify a cause for the different delays.

### Would eliminating the remaining KV transfers suffice?

For each start, fit the change in the gap before a burst to the change in requested MB. Allow a separate intercept for each seed and width pair. Across the warm replies this gives 152 and 200 µs per MB, with residual RMS errors of 197 and 198 µs per gap. Applying those slopes to all 112.33 MB remaining on seed 17 gives 17.09 and 22.51 ms. Both are below the observed deficits of 34.70 and 47.05 ms.

The estimates are sensitive to the grouping. Conditioning on width alone gives 6.30 and 25.24 ms. These extrapolations assume fixed expert placement and linear savings down to zero misses. They serve only to prioritize experiments. A larger page cache would take space from expert weights. The next comparison should measure time inside the verifier on the wide rounds, including rounds with all experts resident.

## Four-turn agent session

The [cache investigation](../benchmarks/sessions.csv) starts from 74 source files and 192,574 occupied input tokens. The user asks for a cache trace, provides new traffic measurements, asks for a speed limit and then requests a handoff. By the end the model has used 199,194 tokens. The split was chosen on the fixed prompt before testing this different conversation.

| Turn | Visible tokens | v53 tok/s | v54 tok/s | v53 KV MB | v54 KV MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trace | 1,536 | 176.74 | 176.18 | 1,298.37 | 1,359.31 |
| Traffic | 612 | 186.87 | 186.20 | 319.68 | 327.63 |
| Bound | 1,185 | 197.01 | 196.24 | 952.80 | 1,021.84 |
| Handoff | 1,182 | 185.43 | 185.20 | 882.75 | 921.20 |
| Total | 4,515 | **185.38** | **184.84** | 3,453.60 | 3,629.97 |

Each turn requested more KV data. The split added 21,530 page transfers (176.37 MB, 5.11%) across the session. Expert requests stayed at 10,685 fills and 22.33 GB. The first-to-last time increased by 71 ms over 4,511 intervals. One run per configuration is insufficient to attribute the 0.29% rate difference entirely to the page layout. The transfer counts show that a fixed choice of layer sizes can backfire. Keep the uniform option for general use.

The [widths](../benchmarks/v54-session-widths.csv) explain why optimizations for large batches have limited reach in this session. The verifier ran 2,420 rounds, including 1,694 with only one or two positions. Widths four, six and eight accounted for 24.79% of verification time here and 70.94% on the fixed prompt. The session generated 1.86 visible intervals per round compared with 4.10 on the fixed prompt.

The v54 process took 253.51 s, including model load and 209.78 s of prefill. Initial TTFT was 211.21 s, excluding load. Median follow-up TTFT was 1.80 s. Including follow-up input evaluation, the three later requests averaged 142.54 tok/s together. The full process delivered 17.81 tok/s. The link ran at PCIe 3.0 ×8 and the smallest reported free device memory at the end of a turn was 808 MiB.

All output IDs, bytes, stop conditions and recorded checks matched the v53 session. The opening response hit its length limit and contained the same arithmetic error. The [pacing comparison](../benchmarks/README.md#compare-delivery-within-a-reply) shows a slowest 64-interval window of 116.34 tok/s here and 223.12 tok/s on the fixed prompt. These overlapping windows describe local pauses. The throughput requirement applies to whole replies.

## GPU timeline

Two separate Nsight Systems node traces captured the same four restored-prefix verification rounds in the same executable. The [exporter](../tools/critical54.py) checked the binary hash, arguments, 24,576 draft rows, launch order and compiled capacity for every attention layer with a FIFO. For each of the [64 observations](../benchmarks/v54-fill.csv) it measured the time from the start of the directory lookup to the start of the first attention kernel reading those pages. That interval includes page fills, any wait for rotary position encoding (RoPE) and launch gaps.

| Positions in round | Uniform fill, µs | Split fill, µs | Uniform lookup to attention, µs | Split lookup to attention, µs |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 241.0 | 149.5 | 296.1 | 204.5 |
| 8 | 484.9 | 394.6 | 603.0 | 510.9 |
| 4 | 117.2 | 74.4 | 184.9 | 146.9 |
| 1 | 15.1 | 11.0 | 132.1 | 127.5 |
| Sum | 858.2 | 629.5 | 1,216.2 | 989.7 |

Layer 2 alone saved 303 µs in fill time. Extra work elsewhere reduced the net saving to 229 µs. Lookup time across all eight layers changed from 247 to 250 µs. The single-position fill finished by the end of RoPE, while the wider rounds spent 843 µs and 619 µs respectively filling pages after RoPE finished. These four rounds show where the time went early in the reply. They do not establish the benefit on later replies or the longer agent session.

## Reproduction

The public tables and Python 3 with NumPy are enough to check payload arithmetic, the miss classifications and both comparison orders.

```powershell
python tools/placement54.py
python tools/budget54.py
python tools/check54.py
python tools/critical54.py
python tools/warm54.py
python tools/width48.py --v54
python tools/pace_report.py --v54
```

The [build and model guide](../benchmarks/README.md) explains fresh evaluation. The following local development commands also need the calibration files and archived fixtures. Use fresh labels for new runs. The original recordings, per-position page choices and complete model outputs stay local.

```powershell
cmake -S . -B build/split54 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/split54 --parallel 2 --target spec150 kvfifo verify selector_test host_workers
ctest --test-dir build/split54 -R '^(kvfifo|verify|selector_test|host_workers)$' --output-on-failure
.\tools\qualify-spec150.ps1 -Label v54-live-split -Exe build/split54/spec150.exe -GroupDraft -HostSix -SplitFill -DraftWorkspace -ByteGate -JointPanels -StaticQ8 -SingleGate -PageFilter -InterleaveGate -MultiRow -LaneMixer -BiasGate -DraftTiles -SignedDown -SignedHead -FinishDown -TensorWindow -FinishGate -FinishPanel -TileNorm -GroupThree -ShiftGate -TileHead -RowQ8 -ScorePanel -RoutePanel -PanelDown -ColdSeparate -PromptExperts -WidthMs '8,9.5,11,12.5,15.5,18.5' -MarginalRate 250 -DualGate -BatchQ8 -GraphList -QueueCommit -MaskRoutes -HotExperts -FloatMatrices -HcVec -HostPack -Loan -FastAttention -Panels -ScalarFast -RouteCodes -BatchedRouter -HostWorkers 8 -HostLoad -WideSweep -Quad -Calibrated -PromptVocab -SourceRanks benchmarks/python314.ids -Vocab 24576 -RotateState -FutureKV -PleRows -MixRows -QueueReplay -LaneSelector -DirectJournal -PrimeGraphs -ShortGate -VectorGate -SplitPages -FusedVerification
.\tools\bench-agent.ps1 -Case cache -Tag split -Candidate build/split54/spec150.exe -SourceRanks benchmarks/python314.ids -DraftRows 24576 -WidthMs '8,9.5,11,12.5,15.5,18.5' -MarginalRate 250 -RotateState -FutureKV -PleRows -MixRows -QueueReplay -LaneSelector -DirectJournal -PrimeGraphs -ShortGate -VectorGate -SplitPages -Frozen
```

The independent calibration used the archived scalar `v4-answers.exe` with SHA-256 `8f7655cf7bf21a2f899783486e779675e03ff525cc17ecf418d4e39a809febbb`. `python tools/calibrate54.py outline build/v4-answers.exe` and the corresponding `report` command create the two count files locally. The exporter checks their hashes against the original runs. To record a new calibration with the same prompts, supply the path to a compatible `qwen.exe`. Different binaries may produce different counts.

The page diagnostic used the restored v53 candidate arguments with `--audit-experts results/v54-routes.bin --audit-pages results/v54-pages.bin`. Both output files must be new. The four timing trials used the restored v53 options, adding `--split-pages` only to the middle two processes. All four used the same new executable. The diagnostic is a separate build. Use `python tools/placement54.py export`, `python tools/budget54.py export`, `python tools/check54.py export` and `python tools/warm54.py export` only to rebuild the tables from the original local archives.


To capture the integrated timeline on the original workstation, use the archived restored prefixes and run the following commands separately from qualification. The exporter expects these local labels.

```powershell
.\tools\profile19.ps1 -Arm v54-flat -Label v54-flat-nsys -DraftRows 24576
.\tools\profile19.ps1 -Arm v54-split -Label v54-split-nsys -DraftRows 24576
python tools/critical54.py export
```
