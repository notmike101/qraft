# Sparse attention across neighboring queries

[Sample statistics](../benchmarks/v93-locality.csv) · [Capture checks](../benchmarks/v93-checks.csv) · [Four turns](../benchmarks/v93-turns.csv) · [Reproduction](../benchmarks/README.md#v93-through-v96-sparse-attention)

The [v89 Systems trace](../benchmarks/v92-exposure.csv) shows 12.566 s of exclusive attention tile time, plus 5.184 s of index scoring and 1.499 s of selection. This experiment targets the tile reads. It leaves scoring, selection, KV history and tie handling alone. The [eight-head test](EIGHT_HEADS.md) used independently generated block lists. To measure locality across queries we need lists from the actual model.

## Capturing the review

The [diagnostic](../tests/capture_selection.cuh) uses the frozen v89 review arguments with separate audit files. For the sampled windows it calls the existing layer code directly outside CUDA graph capture. It synchronizes the stream after attention and copies the selected IDs to the host. This adds overhead. Exclude the instrumented run from latency comparisons.

The first 256 queries from each of nine six-chunk windows cover all ten sparse layers. Starting tokens were 3,072, 38,400, 76,800, 82,944, 116,736, 148,992, 155,136, 175,104 and 190,464. These points were specified before capture. All **23,040** lists were strictly increasing, with exactly 512 distinct four-row blocks within each query's available history. The [selection and tile kernel fingerprints](../benchmarks/v93-instructions.csv) matched v89. Route and sampling audits were byte-identical to v89. The four replies reproduced all 4,515 IDs, answer bytes, stops, round counts and rollbacks. Free VRAM was 789.15 MiB at each reply boundary.

## How much work overlaps?

For each group of queries, count the selected IDs beyond the first occurrence of each distinct block. Divide by all block requests. Count within a split of 16 IDs first, then within bands of four or sixteen splits, then across all 32 splits. Never reorder the actual model selections. The [offline analysis](../tools/selection93.py) also counts blocks common to every query in a group. For a distant control, interleave the same 256 queries with a stride of 256 divided by the group size.

| Sweep starting at | Adjacent, 2 queries | Adjacent, 4 queries | Adjacent, 8 queries | Distant, 8 queries | Adjacent, 8 queries across all splits |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 11.04% | 21.96% | 32.87% | 19.45% | 66.96% |
| 79,872 | 5.48% | 11.53% | 18.00% | 8.09% | 50.73% |
| 153,600 | 4.89% | 10.37% | 16.13% | 7.26% | 49.36% |

The first four percentage columns consider only matching splits. Each row weights 30 samples equally. The early row includes the much smaller candidate pool at position 3,072. Whole-query overlap can be high even if a repeated block moves to a different split. At position 190,464, eight adjacent queries repeat 53.56% across all splits but 18.74% inside matching splits. A distant group repeats 6.50% inside matching splits.

A four-row block occupies 8 KiB of FP16 keys and values across two KV heads. One sparse query visits 4 MiB before the tail and duplicate reads by different head groups. Two complete query footprints already exceed the 3090's 6 MiB L2 before accounting for reuse. The table measures repeated logical requests. It cannot establish actual cache hits or saved DRAM bytes.

## Testing the order of independent blocks

[The replay](../tests/query_tiles.cu) uses the 90 real selections with deterministic synthetic FP32 query and FP16 KV values. Each of the 33 splits covers up to 64 positions. Four groups of four heads write independent partial results. The control launches a 33 × 4 × 256 grid. For G queries the alternative grid is (4G) × 33 × (256/G). Each block still owns the same four heads and split for its output. The launch order brings the two consumers of each KV head together, then covers nearby queries for that split. CUDA can schedule blocks in a different order. The implementation leaves row order, dot products, softmax, sums, tail handling and final combination intact.

For each process and selection, compare the three candidates against the control. Each comparison covers 34,609,152 used partial words and 1,048,576 combined FP32 words plus untouched slots and guards. This includes 64 queries each with zero, one, two or three tail positions. Compute Sanitizer memcheck separately checks all four arms at token 190,464, layer 39. CUDA events cover three tile-plus-combine pairs per measurement after warm-up, excluding setup, correctness copies and NVML sampling. Each case uses the [v92 balanced order](BALANCED_GATE.md#experiment) over twelve passes. Compare the median of each arm with the median control for that seed, token and layer. Each comparison has 180 cells. The two order columns split each cell into six passes per order. The process seeds affect the numeric inputs and run order.

### Control integrity

The first [v94 replay](../benchmarks/v94-tiles.csv) passed the numerical checks. Passing CUDA's unsigned split index through a signed parameter changed the compiled control hash and raised register use from 127 to 128. Its 2, 4 and 8 query variants were slower by 2.799%, 2.131% and 1.369% respectively. Keep the [summary](../benchmarks/v94-summary.csv) and [profiler results](../benchmarks/v94-compute.csv) separate. The diagnostic target retains the signed index. Subsequent builds also avoid constructing error messages on every successful host-side word check, outside the timed region.

The [v95](../benchmarks/v95-instructions.csv) and [v96](../benchmarks/v96-instructions.csv) controls preserve the unsigned index. Both tile and combine have the v89 instruction hashes. The [normal verifier rebuild](../benchmarks/v95-rebuild.csv) matches all 497 v89 kernel fingerprints. The five v94 probe kernel fingerprints also reproduced. These checks cover generated GPU instructions. They do not imply identical host binaries or qualify a replacement configuration.

### Measured changes

[Raw v95 times](../benchmarks/v95-tiles.csv) · [v95 pairs](../benchmarks/v95-summary.csv) · [v95 counters](../benchmarks/v95-compute.csv) · [Raw v96 times](../benchmarks/v96-tiles.csv) · [v96 pairs](../benchmarks/v96-summary.csv) · [v96 counters](../benchmarks/v96-compute.csv)

Positive values mean slower. Each row compares only with the same executable's control. Nsight Compute separately profiles the 38,400, 116,736 and 190,464 windows at layers 3, 19 and 39. DRAM columns average the nine tile grids in decimal MB. Combine counters are available separately in the same files.

| Probe | Queries | Wins / 180 | Min / median / max time change, % | Control first / candidate first, % | Seed A / B, % | DRAM read, control / test MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v95 | 2 | 0 | +0.532 / +1.398 / +1.993 | +1.382 / +1.372 | +1.431 / +1.363 | 615.39 / 731.75 |
| v95 | 4 | 1 | −0.135 / +0.974 / +1.744 | +0.961 / +0.938 | +1.004 / +0.952 | 615.39 / 640.14 |
| v95 | 8 | 30 | −0.701 / +0.375 / +1.421 | +0.356 / +0.365 | +0.356 / +0.378 | 615.39 / 500.12 |
| v96 | 16 | 91 | −0.845 / −0.007 / +1.302 | −0.015 / +0.025 | −0.011 / +0.001 | 617.90 / 409.55 |
| v96 | 32 | 12 | −0.197 / +0.522 / +1.535 | +0.525 / +0.508 | +0.539 / +0.506 | 617.90 / 399.94 |
| v96 | 64 | 0 | +0.732 / +2.128 / +3.431 | +2.113 / +2.143 | +2.156 / +2.124 | 617.90 / 536.04 |

All replay comparisons passed bitwise. All three memchecks reported zero errors on their tested span. The matched controls and candidates used 127 registers per thread and recorded zero local load or store sectors. The largest DRAM reduction came at 32 queries, **35.3% fewer bytes**, yet median time rose 0.522%. Global load sectors remained at 105.90 million, L2 reads fell only from 71.27 to 70.03 million sectors and issue activity moved from 43.03% to 42.73%. Less off-chip traffic left most on-chip work intact. The v96 clock samples averaged within 6 MHz across arms in each process. They bracket the measurements and may miss variation inside them.

## Is there a gain on the complete opening?

**Keep v89 dispatch.** At 16 queries the median result was effectively tied and changed sign with order and seed. To estimate the effect on the opening, average the 30 paired differences in microseconds within each sweep and multiply by the [observed](../benchmarks/v89-sweeps.csv) 3,120, 2,880 and 1,510 calls respectively.

| Seed, group 16 | First sweep | Middle | Last | Estimated net added time |
| --- | ---: | ---: | ---: | ---: |
| 96 | +24.51 ms | −6.53 ms | −1.55 ms | +16.43 ms |
| 97 | +23.67 ms | −6.08 ms | −0.66 ms | +16.94 ms |

These [v96 estimates](../benchmarks/v96-estimate.csv) and [v95 estimates](../benchmarks/v95-estimate.csv) use sparse sampling with independent inputs. The first sweep includes a sample near the dense transition. Its weight may overstate the cost there. Even using only the middle and last rows of work would suggest savings of roughly 7–8 ms on a 160-second opening. That is much smaller than [observed request variability](PACKED_NORM.md). No variant justified a paired full-request run. The next attention experiment should reduce actual scoring work or on-chip instructions. Avoid another pure change of tile order.
