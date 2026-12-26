# DFlash2 coverage and verification cost

The [v45 source table](SOURCE_RANKS.md) prioritizes tokens from independent Python standard library files. The [v54 configuration](PAGE_BUDGET.md) used 24,576 proposal rows. Can we save more by shrinking that table, or can a larger one avoid enough verification rounds to pay for itself?

The target always scores 248,320 entries. The 150,000 input tokens, 512 positions of reserve, target sampling and seeds are unchanged. All unprofiled comparisons use the v54 executable. The [full-reply Nsight study](WARM_REPLY.md) uses a separate build to examine the second reply.

## What the draft can propose

The [coverage tool](../tests/coverage55.cpp) first builds a proposal table from the tokenizer, prompt and independently prepared ranks. It then counts how many subsequent output tokens could never have been proposed with that table. The first token always comes from the target, so this count covers 2,125 positions across the six replies. A missing row only rules out one candidate. Coverage alone cannot establish how many rounds it costs. No answer IDs, observed probabilities or future selections go into the engine.

Four orderings use the existing prompt reservation and fallback rules.

* **Source** uses the existing [22,727 ranked IDs](../benchmarks/python314.ids).
* **Top 8K** uses just the first 8,192 IDs and fills remaining space with the original tokenizer heuristic.
* **Symbols** prioritizes short ASCII sequences of digits, punctuation and whitespace before the source ranking.
* **Spacing** adds the alternate spelling with or without a leading space when the tokenizer has it.

The last two come from the [ordering tool](../tests/order55.cpp), which takes only the GGUF tokenizer and Python ranking as inputs.

## Restored 150K screen

The [96 samples](../benchmarks/v55-rows.csv) cover 16 processes, each with the same six replies and saved prompt. Each process matched all 2,131 visible IDs, text bytes and EOS stops. The following table pools both processes when a table size was tested twice. All other rows are single-process screens.

| Priority | Proposal rows | Absent tokens | Rounds | Expert slots | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source | 8,192 | 180 | 598 | 8,942 | 287.92 |
| Source | 12,288 | 148 | 590 | 8,934 | 289.75 |
| Source | 16,384 | 101 | 564 | 8,926 | 297.03 |
| Source | 20,480 | 80 | 556 | 8,918 | 302.84 |
| Source | 24,576 | 22 | 518 | 8,909 | 318.26 |
| Source | 26,624 | 17 | 516 | 8,905 | 320.52 |
| Source | 28,672 | 17 | 516 | 8,900 | 320.54 |
| Top 8K | 12,288 | 131 | 571 | 8,934 | 299.89 |
| Top 8K | 16,384 | 122 | 565 | 8,926 | 299.67 |
| Top 8K | 20,480 | 100 | 554 | 8,918 | 302.85 |
| Top 8K | 24,576 | 91 | 550 | 8,909 | 302.33 |
| Symbols | 24,576 | 18 | 517 | 8,909 | 318.79 |
| Spacing | 28,672 | 18 | 517 | 8,900 | 319.64 |

The 8,192-row table reduced average proposal time to 1.344 ms from 1.422 ms at 24,576 rows but added 80 target rounds. The 26,624-row table required only about 1.428 ms per proposal. The extra 2,048 rows used 8,454,144 more bytes of draft workspace. All reply boundaries reported 776 MiB free on the restored runs.

### Reversing the order

| Source rows | First sequence, tok/s | Reversed, tok/s | Seed 17 first / reversed | Expert MB per process |
| ---: | ---: | ---: | ---: | ---: |
| 24,576 | 317.41 | 319.12 | 297.53 / 299.08 | 1,805.04 |
| 26,624 | 320.35 | 320.70 | 299.41 / 299.54 | 1,810.74 |
| 28,672 | 321.40 | 319.68 | 299.77 / 298.34 | 1,825.95 |

The first sequence used increasing table sizes and the second used decreasing sizes. The two larger tables saved exactly two rounds on seed 20, from 90 to 88. The remaining seeds retained their round counts. Both larger tables cost more expert transfers. Their pooled rates were within 0.02 tok/s, so we chose the smaller of the two for fresh evaluation. The restored timings do not include prompt processing.

## Two fresh starts

The [v55 arguments](../benchmarks/v55-args.json) change just the `--vocab` value from 24,576 to 26,624. Each independent process evaluated 150,000 input tokens, generated a first answer and served five prefix hits. Sampling, context, reserve, weights and executable remained identical to v54. All twelve [unprofiled streams](../benchmarks/coding150k.csv) reproduced the original 4,262 visible IDs, rendered text and EOS stops.

| Seed | Tokens | Rounds per reply | A tok/s | B tok/s | A time saved vs v54, ms | B time saved vs v54, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 380 | 94 | 300.67 | 299.03 | 4.74 | −7.14 |
| 17 | 483 | 133 | 294.18 | 293.27 | 2.93 | 10.16 |
| 18 | 349 | 82 | 328.58 | 327.17 | 0.77 | −4.92 |
| 19 | 284 | 69 | 319.56 | 316.92 | 2.84 | −4.50 |
| 20 | 365 | 88 | 311.97 | 309.50 | 23.17 | 16.45 |
| 21 | 270 | 50 | 381.59 | 377.96 | 7.99 | −5.59 |

The processes pooled at 316.44 and 314.56 tok/s. The aggregate was **315.50 tok/s** over 4,250 visible intervals in 13.471 seconds, up 106.64% over v4-slim and 0.35% over v54. The median reply was 314.44 tok/s. Including TTFT gives 2.405 tok/s on the two fresh requests and 13.03 tok/s on all twelve. The two starts ran at different clocks and times. The comparison cannot resolve small changes reliably.

Seed 20 accounted for 39.63 ms of the 46.91 ms saved. Its [width schedule](../benchmarks/v55-fixed-widths.csv) used four fewer width-four rounds, one extra width-two round and one extra width-six round per process. The whole process accepted 1,615 of 1,912 proposals, compared with 1,613 of 1,918 on v54. The mean [verification cost](../benchmarks/v55-cost.txt) barely changed at 11.491 ms per round.

Nine replies reached 300 tok/s. Seed 16 in B needed 4.11 ms less streaming time. Seed 17 needed 31.77 and 36.89 ms less, or 68.66 of the total 72.77 ms deficit. The slowest reply would need 2.56% less verification time at every width or 3.92% less across widths four, six and eight with other costs held fixed. See [time by seed and width](../benchmarks/v55-seed-widths.csv).

### Prefill and memory

[Prefill](../benchmarks/v55-prefill.csv) took 153.77 and 157.08 seconds. The first visible tokens arrived after 155.08 and 158.41 seconds, excluding 8.82 and 8.91 seconds of loading. Median warm TTFT was 0.402 ms. The average prefill decreased 0.32 s from v54, less than the variation between starts. Both configurations transferred 17,515,413,504 bytes across 36 sweep copies per process.

The [host samples](../benchmarks/v55-host.txt) recorded PCIe 3.0 ×8 under load and 98% median GPU utilization during generation. Median GPU receive rates were 268 and 306 MiB/s, with 16 samples in each process. Peak process WDDM allocations were 22.38 GiB dedicated and 23.04 GiB shared. Peak working set was 46.01 GiB. System memory available stayed above 69.38 GiB in the samples. The engine reported 680 MiB of device memory free at reply boundaries, down 8 MiB from v54. This does not establish continuous headroom.

Both fresh processes retained 8,939 expert slots and requested the same expert data as v54. Each requested five fewer KV pages overall. The larger table affected expert capacity differently in the restored-prefix experiments. Transferring five fewer pages saves only 40,960 bytes per process.

### Correctness

The target still samples all 248,320 rows. The [existing tests](../tests/quality.py) reproduced the same failed self-test in seed 17 and failed fractional-input probes on seeds 17, 19 and 20. Each implementation passed 100 integer cases after isolating seed 17 from its assertion. The increased proposal table preserved these limitations.

## Four-turn agent session

The second workload opens with 74 source files and 192,574 tokens. The user asks the model to trace a cache, interpret traffic, estimate a speed bound and write a handoff. The [recorded session](../benchmarks/sessions.csv) ends at 199,194 occupied tokens. The label `agent54-cache-source26` records the unchanged v54 executable with the v55 proposal table.

| Task | Tokens | v54 rounds | v55 rounds | v54 tok/s | v55 tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trace | 1,536 | 859 | 856 | 176.18 | 176.78 |
| Traffic | 612 | 333 | 331 | 186.20 | 188.47 |
| Speed bound | 1,185 | 590 | 592 | 196.24 | 195.18 |
| Handoff | 1,182 | 638 | 637 | 185.20 | 186.35 |

Streaming 4,511 intervals took 24.329 seconds, down 76 ms from v54. The pooled rate of **185.42 tok/s** is 0.31% above v54 and within 0.04 tok/s of v53. This single session per version cannot establish a reliable speedup. Every visible ID, output byte and stop matched the other two runs. The opening response still hit the length cap and contained an arithmetic mistake.

The draft matched 2,098 of 3,024 proposals. The target used 2,416 rounds and delivered 1.87 visible intervals per round, compared with 4.12 on the fixed prompt. [Batches of four or more](../benchmarks/v55-session-widths.csv) used 24.40% of target verification time here and 70.75% on the fixed prompt. A change that only speeds up wide batches therefore has less opportunity to help this conversation.

Requested expert and KV data fell by 23.31 MB and 3.85 MB to 22.30 GB and 3.63 GB respectively. The minimum reported device memory free at turn boundaries was 800 MiB. The link ran at PCIe 3.0 ×8.

Prefill took 209.74 s and the first visible token arrived after 211.19 s. Median follow-up TTFT was 1.82 s. Including these waits, the three follow-ups delivered 142.60 tok/s. The entire process delivered 17.80 tok/s over 253.59 seconds.

The slowest [64-interval window](../benchmarks/v55-pacing.csv) fell from 116.34 to 114.75 tok/s on the agent workload and from 223.12 to 222.05 on the fixed prompt. The longest single gaps decreased from 32.21 to 32.10 ms and from 29.68 to 26.28 ms respectively. These windows overlap and measure local delivery. The 300 tok/s minimum applies to each complete fixed reply.

## Reproduction

Run the following from the repository root with Python assertions enabled. They use the committed CSVs and produce the proposal comparison, verification breakdown and interactive charts for all sixteen replies.

```powershell
python tools/rows55.py
python tools/width48.py --v55
python tools/pace_report.py --v55
```

For live work, follow the [build and model instructions](../benchmarks/README.md). The archived comparisons used the same `build/split54/spec150.exe` for both table sizes. Use your build path and unused run labels when repeating. The fresh runs use [the full argument list](../benchmarks/v55-args.json). The frozen agent run uses the local `agent15-cache-b` input history. For a new conversation without that archive, follow the [agent harness instructions](../benchmarks/README.md#new-multi-turn-investigation). The following commands record the options for the two workloads.

```powershell
.\tools\qualify-spec150.ps1 -Label v55-live-source -Exe build/split54/spec150.exe -GroupDraft -HostSix -SplitFill -DraftWorkspace -ByteGate -JointPanels -StaticQ8 -SingleGate -PageFilter -InterleaveGate -MultiRow -LaneMixer -BiasGate -DraftTiles -SignedDown -SignedHead -FinishDown -TensorWindow -FinishGate -FinishPanel -TileNorm -GroupThree -ShiftGate -TileHead -RowQ8 -ScorePanel -RoutePanel -PanelDown -ColdSeparate -PromptExperts -WidthMs '8,9.5,11,12.5,15.5,18.5' -MarginalRate 250 -DualGate -BatchQ8 -GraphList -QueueCommit -MaskRoutes -HotExperts -FloatMatrices -HcVec -HostPack -Loan -FastAttention -Panels -ScalarFast -RouteCodes -BatchedRouter -HostWorkers 8 -HostLoad -WideSweep -Quad -Calibrated -PromptVocab -SourceRanks benchmarks/python314.ids -Vocab 26624 -RotateState -FutureKV -PleRows -MixRows -QueueReplay -LaneSelector -DirectJournal -PrimeGraphs -ShortGate -VectorGate -SplitPages -FusedVerification
.\tools\bench-agent.ps1 -Case cache -Tag source26 -Candidate build/split54/spec150.exe -SourceRanks benchmarks/python314.ids -DraftRows 26624 -WidthMs '8,9.5,11,12.5,15.5,18.5' -MarginalRate 250 -RotateState -FutureKV -PleRows -MixRows -QueueReplay -LaneSelector -DirectJournal -PrimeGraphs -ShortGate -VectorGate -SplitPages -Frozen
```

To reconstruct the alternative priority lists, configure a release build in a Developer PowerShell and supply a local copy of a six-reply log for the coverage counts. These tools only need the tokenizer from the first shard. Keep the independent ranking separate from generated answers.

```powershell
cmake -S . -B build/branches55 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/branches55 --target order55 coverage55
(Get-Content benchmarks/python314.ids -Raw).Trim() -split '\s+' | Select-Object -First 8192 | Set-Content results/v55-top8.ids
$g='C:/models/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'
foreach ($kind in 'symbols','spacing') {
    build/branches55/order55.exe $g benchmarks/python314.ids $kind > "results/v55-$kind.ids"
    if ($LASTEXITCODE) { throw 'ranking' }
    build/branches55/coverage55.exe $g results/v4-v54-live-split-a/log.txt "results/v55-$kind.ids"
    if ($LASTEXITCODE) { throw 'check' }
}
```

The restored runs started from the same saved prefix and arguments as `v54-split`. Only the values for `--vocab` and `--source-ranks` varied. The [script](../tools/rows55.py) lists the order and labels of the sixteen runs. Its `export` mode checks the original binary fingerprint, local logs and ranking files. Likewise `python tools/check55.py fixed` and `python tools/check55.py agent` require the original archives, which include local model and output data. A fresh build can reproduce the procedure without reproducing that fingerprint.
