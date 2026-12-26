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
