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
