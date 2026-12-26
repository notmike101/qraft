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
