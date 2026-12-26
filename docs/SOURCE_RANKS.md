# Choosing draft tokens from source code

[Performance](PERFORMANCE.md) · [Row selection](../src/code_rows.h) · [Saved-prefix samples](../benchmarks/v45-saved.csv) · [Recalculate](../tools/check45.py)

Warpwren predicts up to seven tokens with DFlash2, then samples the Qwen4 target at each verified position. The proposer can work with fewer output rows. A useful table must make each draft cheaper without creating enough rejected proposals to erase the savings.

The target still scores all **248,320** vocabulary entries and samples in order with temperature 1, top-k 20 and top-p 0.95. The first disagreement keeps the target draw and rolls back the rejected suffix. No expert route, context token or sampling candidate is removed from the target. The new options affect only the optional speculative path in `spec150`.

## How the rows are chosen

The [original prompt table](../src/dflash.cuh) takes frequent high-ID prompt tokens and fills open slots in vocabulary order. Two new options let us test the effect of the order separately from the size.

1. With `--prompt-vocab --code-vocab`, reserve up to one quarter of the table for the most frequent distinct tokens in the initial prompt. Break ties by smaller ID. Fill remaining slots by scoring decoded pieces. An ASCII piece with no letters gets its token ID as its score. One with letters and a period or underscore gets twice its ID. All others get four times their ID. Lower scores win. This gives punctuation and identifier fragments a better chance to make a small table.
2. Adding `--source-ranks benchmarks/python314.ids` puts a [fixed list of token IDs](../benchmarks/python314.ids) ahead of the scored pieces after reserving prompt tokens. A token that qualifies twice still takes one row. Sort the final set by ID, gather the original output rows and keep a map back to full target IDs. The GPU reads the same BF16 format as before.

The source list orders 22,727 distinct IDs by frequency in 152 top-level Python 3.14.6 standard-library modules on Windows. The [native tokenizer tool](../tests/token_ranks.cpp) counted 1,171,498 tokens. Counts tie by smaller ID. The file stores only the ordering. No answers, target logits or future user turns enter the selection. The list stays fixed throughout a session. The Python ranking may be a poor fit for other languages or tasks.

## Restored 150K prefix

Every row summarizes six real sampled replies from a process that restored the same 150,000 prompt tokens and prompt-only draft features. All 14 processes reproduced 2,131 visible IDs each, rendered bytes and six EOS stops. The screen used seeds 16 through 21, a 512-token reserve and 96 protected experts per layer. These measurements exclude fresh prefill. Timings come from unprofiled runs.

| Proposal selection | Rows | Rounds | Expert slots | Draft ms per round | Pooled visible tok/s |
|---|---:|---:|---:|---:|---:|
| Original | 65,536 | 545 | 8,874 | 1.600 | 293.50 |
| Original | 32,768 | 570 | 8,891 | 1.423 | 286.45 |
| Code pieces | 16,384 | 592 | 8,926 | 1.328 | 282.62 |
| Code pieces | 32,768 | 554 | 8,891 | 1.426 | 293.74 |
| Code pieces | 49,152 | 547 | 8,874 | 1.510 | 293.71 |
| Code pieces | 65,536 | 545 | 8,874 | 1.610 | 292.19 |
| Original, second build | 65,536 | 545 | 8,874 | 1.609 | 292.13 |
| Source ranking | 24,576 | 544 | 8,909 | 1.392 | 298.55 |
| Source ranking | 32,768 | 545 | 8,891 | 1.426 | 298.69 |
| Source ranking | 40,960 | 545 | 8,874 | 1.472 | 297.30 |

The second build added the source file reader. Comparing only that executable, the 24,576-row version ran first at 298.55 against 292.13 tok/s, then second at 298.69 against 292.68 tok/s. The 32,768-row screen was close. We selected 24,576 for fresh evaluation because it had the lower draft time, fewer requested bytes and a slightly higher minimum rate in the first comparison. The sample cannot establish which table size is fastest in general.

Draft space fell from 888,522,496 to 719,439,616 bytes. Saved-prefix placement gained 35 expert slots, expert misses fell from 890 to 841 and combined expert and KV requests fell from 2,641.4 to 2,544.6 decimal MB per six replies. These are requested payloads. The live placement differs because a fresh process also retains buffers for prompt evaluation.

## Reproduce the row selection

Run `python tools/check45.py` from the repository root to verify the ranking fingerprint, all 84 saved-prefix timing rows, visible token fingerprints against v4-slim and the two executable groups. The checked-in ranking is enough for inference.

To regenerate a ranking with an independent installation, build `token_ranks` and run the commands below in PowerShell 7.4+. The executable reads one local file path per line and the first model shard. It does not start inference. Python version, platform and line endings can change token counts. Use a separate output file when experimenting. The checked-in IDs are wrapped 16 per line.

```powershell
cmake --build build --target token_ranks
$shard = 'C:/models/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'
python -c "import pathlib,sys,sysconfig;print(*sorted(str(p) for p in pathlib.Path(sysconfig.get_path('stdlib')).glob('*.py') if p.stem in sys.stdlib_module_names),sep=chr(10))" |
    .\build\token_ranks.exe $shard > results/local-ranks.txt
if ($LASTEXITCODE) { throw 'Vocabulary count failed' }
python -c "from pathlib import Path; a=Path('results/local-ranks.txt').read_text().split(); b=Path('benchmarks/python314.ids').read_text().split(); print(len(a), 'IDs, same order', a == b)"
```

For the source-ranked configuration use `--vocab 24576 --prompt-vocab --code-vocab --source-ranks benchmarks/python314.ids`. For v44, remove the two new options including the filename and restore `--vocab 65536`. Keep the [v4-slim settings](../benchmarks/v4-args.json) for the original fallback.

## Two fresh starts at 150K

[Replay options](../benchmarks/v45-args.json) · [Per-stream results](../benchmarks/coding150k.csv) · [Time by width](../benchmarks/v45-fixed-widths.csv) · [Prefill segments](../benchmarks/v45-prefill.csv) · [Hardware samples](../benchmarks/v45-host.txt) · [Round costs](../benchmarks/v45-cost.txt)

The same executable used for the source-ranked screen started twice without a profiler. Each start evaluated all 150,000 tokens, generated an answer and reused the prompt five times, with 512 output positions reserved per answer. The six seeds stayed in order. The output ID and byte checks cover the entire reply, including tokens that were predicted and accepted in groups. The measured rate covers 4,250 first-to-last intervals across 4,262 visible tokens.

| Metric | v44 | v45 |
|---|---:|---:|
| Pooled visible tok/s | 286.53 | **293.12** |
| First answer per process, pooled tok/s | 262.88 | 274.85 |
| Five prefix hits per process, pooled tok/s | 292.24 | 297.41 |
| Lowest stream, tok/s | 261.50 | 274.22 |
| Median of stream p95 gaps | 18.36 ms | 18.09 ms |
| Mean prefill | 157.78 s | 156.67 s |
| Mean request to first token, excluding load | 159.11 s | 157.95 s |
| Verification rounds per process | 545 | 544 |
| Proposals / accepted per process | 1,867 / 1,586 | 1,854 / 1,587 |
| Draft time per round | 1.624 ms | 1.407 ms |
| Target time per round | 11.726 ms | 11.656 ms |
| Expert slots during generation | 8,824 | 8,939 |
| Expert misses per process | 934 | 805 |
| Requested expert data per process | 1,956.6 MB | 1,699.5 MB |
| Requested KV data per process | 772.7 MB | 769.5 MB |
| Minimum free CUDA memory at answer boundaries | 748 MiB | 692 MiB |

Drafting accounted for about 238 ms of the 333 ms reduction in total streaming time. Expert requests shrank 13.14% by byte count. The verification schedule also changed. The timing data cannot isolate the effect of reducing PCIe traffic. The live placement gained 115 slots and had 56 MiB less free at stream boundaries.

The smaller table let the allocator keep an extra layer on the GPU during prefill. The prompt sweep also borrows the idle draft buffer. With less space available there and no spare bank padding, the sweep shrank from 147 to 102 chunks of 256 tokens. Scheduled weight copies rose from 52 to 72 per start, or 25.30 to 35.03 GB. Prefill took 155.37 and 157.97 seconds, averaging 957.4 tokens/s. The 1.10-second improvement over v44 falls within the 2.60-second spread between starts. First-token times were 156.65 and 159.25 seconds. Loading took 8.93 and 8.89 seconds separately.

The RTX 3090 ran at PCIe Gen3 ×8. Median GPU utilization was 100% for prefill and 98% for generation. Median generation clocks were 1,665 and 1,635 MHz. Host usage averaged about one logical CPU during generation, with at least 70 GiB of physical RAM available. The peak process WDDM samples were 22.37 GiB dedicated and 22.94 GiB shared. Shared usage includes intentional host backing. The samples cannot exclude every short migration.

### How far from doubling?

Run `python tools/budget45.py` to verify these figures against the published streams, widths and segment lengths. Budgets assume the observed number of rounds and count only first-to-last intervals. The first seed also pays for more initial expert loads.

| Seed | v44 pooled | v45 A | v45 B | v45 pooled | Mean ms/round | Budget at 300 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 262.88 | 274.22 | 275.48 | 274.85 | 13.929 | 12.761 |
| 17 | 272.23 | 278.80 | 277.86 | 278.33 | 12.549 | 11.643 |
| 18 | 301.76 | 306.42 | 306.63 | 306.52 | 13.516 | 13.810 |
| 19 | 290.61 | 291.98 | 288.11 | 290.03 | 12.672 | 12.251 |
| 20 | 278.94 | 286.30 | 284.86 | 285.58 | 13.417 | 12.772 |
| 21 | 348.43 | 357.66 | 356.62 | 357.14 | 14.769 | 17.582 |

The two starts reached 293.53 and 292.71 tok/s. The pooled result is 91.99% above v4-slim and 2.30% above v44. Four of twelve streams reached 300 tok/s. The gate returned 2. To reach 305.351 pooled, the twelve replies need to finish streaming 580.83 ms sooner. The slowest stream needs 9.40% more throughput to reach 300. The original fixed answers still include an incorrect assertion for seed 17 and three failures on the fractional-input probe. Every answer retrieved the key, and each function passed the independent integer tests. The identical outputs preserve those successes and failures.

## Four-turn coding investigation

The [frozen 74-file session](../benchmarks/sessions.csv) opened at 192,574 tokens and ended at 199,194. It asked for a trace plan, traffic analysis, a speed bound and a handoff. Warpwren processed each follow-up with the conversation state left by the previous turn. The v45 run used the same executable and ranking as the fixed qualification. All four replies matched v44 in visible IDs, output bytes, stop conditions and cue checks. The first answer hit the 1,536-token limit and retained its calculation error. The other three stopped at EOS.

| Turn | Visible tokens | v44 tok/s | v45 tok/s |
|---|---:|---:|---:|
| Trace plan | 1,536 | 165.63 | 168.71 |
| Traffic analysis | 612 | 177.05 | 179.47 |
| Speed bound | 1,185 | 184.04 | 186.50 |
| Handoff | 1,182 | 175.78 | 178.72 |
| All turns | **4,515** | **174.37** | **177.18** |

The ranking added 28 verification rounds, bringing the total to 2,525. Draft time fell from 3.931 to 3.435 seconds. Verification rose from 21.548 to 21.589 seconds. The net saving was 411 ms of first-to-last time, or 1.61% more visible tokens per second. Follow-ups including first-token waits reached 137.34 tok/s. The entire session including load and fresh prefill delivered 17.66 tok/s.

Expert capacity rose from 8,138 to 8,243 slots. Expert misses fell from 11,816 to 10,522. Requested expert weights dropped from 24.68 to 22.00 GB, while KV requests rose from 3.40 to 3.42 GB. Fresh sweep copies went from 46.71 to 58.38 GB. Prefill took 210.29 seconds versus 210.20 on v44. Minimum free VRAM at turn boundaries was 812 MiB. These comparisons use one process per build.

The [width table](../benchmarks/v45-session-widths.csv) explains part of the gap between workloads. At 150K, widths four and above consumed 70.59% of verification time. On the four-turn investigation they accounted for 23.99%. Widths one and two handled 1,908 of the 2,525 agent rounds. Mean visible intervals per round fell from 3.91 on the fixed task to 1.79 on the investigation. Context length and task both changed.

## Nsight Systems

The [two captures](../benchmarks/v45-traces.txt) use the same binary as the unprofiled comparison. Both replay a saved prefix, price width eight to force the shape and capture rounds 12 through 15. The control uses 32,768 draft rows for profiler headroom, half its unprofiled size. The candidate keeps 24,576. Both have four target output grids of 15,520 blocks × 16 rows and four candidate grids of 485 × 8 blocks. All 248,320 target vocabulary entries participate.

Across four calls, the draft output projection took 0.605 ms with 32,768 rows and 0.460 ms with 24,576. The shortlist kernel took 0.110 and 0.091 ms. Both windows contained 160 resident gate calls, taking 14.136 and 14.083 ms. The amount of replay work after rejection varied. For example, DeltaNet updates ran 240 times in the control window and 180 times in the candidate. The windows contain 5,123 and 4,920 launches. Their total spans cannot isolate the effect of vocabulary size.

To regenerate the diagnostic with the local saved processes and executable archives, run these commands once per new label. The [auditor](../tools/trace45.py) checks the captured executable and both projection grids.

```powershell
.\tools\profile19.ps1 -Arm v45-control -Label v45-base-trace -DraftRows 32768 -WidthEight
.\tools\profile19.ps1 -Arm v45-rank24 -Label v45-source-trace -DraftRows 24576 -WidthEight
python tools/trace45.py
```
