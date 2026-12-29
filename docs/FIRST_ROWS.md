# Reusing equal rows in the first Gated DeltaNet projection

[CUDA kernels](../tests/first_rows.cuh) · [Graph probe](../tests/first_rows.cu) · [Historical request traces](../benchmarks/v191-review.csv) · [Every sample](../benchmarks/v191-rows.csv) · [Summaries](../benchmarks/v191-summary.csv) · [Instruction checks](../benchmarks/v191-instructions.csv)

## Scope

Qraft's [input expansion](../src/linear.cuh) copies one token embedding into four residual branches. The n-gram vector goes into a separate buffer. In [layerInput](../src/engine.cuh) the PLE operation first consumes it at layer 1. At layer 0, the first residual mixer precedes the convolution and recurrent update. This gives a narrow opportunity to reuse exact matrix products within one 256-position chunk, even when a repeated token is surrounded by different text.

The [trace audit](../tools/wall191.py) identifies the first 2048 × 12288 projection after expansion and the three mixer kernels on the same stream. There are 751 such calls out of 22,530 projections with this grid in the v147 review sweeps. Only these 751 are in scope. Their projection time was 0.905 s summed and 0.868 s with no other kernels or transfers active. The pack added 0.0026 s summed. On v179 the corresponding projection times were 0.912 s and 0.873 s. The other 29 GDN layers depend on earlier context. No timing estimate here extends the opportunity to them.

## Algorithm

* Compare the first FP32 word of each 2,048-value input to earlier positions. Take the first possible representative, then compare all 2,048 words as unsigned bits. A mismatch keeps the row independent, even when another earlier row would have matched. Every retained row represents itself. There are no hashes, host tables, vocabulary assumptions or cross-request state in the GPU decision.
* A single warp assigns an index to each retained row and maps every position to its representative. The pack duplicates the last retained input to pad the final 16-row tile. Unused blocks exit on the GPU. The graph grid stays fixed and never needs a count copied back to the CPU for dispatch.
* Use the original `zipProducts` and `reduceScatter` with unchanged FP32 accumulation order. Arm one writes a compact output and gathers every position. Arm two writes each result to the first position and copies only duplicates. The latter always reads a representative, whose output is never written by the scatter.
* Return all 12,288 columns at every original position before any position-dependent operation. The packed input, temporary output and plan fit within the existing 16 MiB routed workspace at batch 256. Both versions retain the full output. There is no change to precision, context or the recurrent schedule.

## Qualification of the probe

Load the original embedding and block-zero attention mixer weights. Rebuild the first mixer inputs for every complete 256-token chunk of the two frozen histories. The fixed prompt contains 114 distinct IDs overall. The 192,574-token review contains 6,508. Counting distinct IDs separately in each chunk and rounding to 16 rows predicts 28,112 and 83,616 projected rows respectively. The code decides using actual activations. It never uses these counts to schedule work.

For each chunk run three separate captured graphs on the same input and check all 3,145,728 FP32 outputs against the v147 projection. Both candidate outputs must agree bit for bit. Check the plan, memory fences, finiteness and free VRAM. The comparison uses two independent processes with opposite chunk traversal and cycles all six launch orders. Preserve all per-chunk observations. Each timer includes matching, map construction, packing, projection and output restoration where applicable. Input loading, embedding, mixer execution and correctness checks are common fixture work outside these timers. Graph setup is recorded separately. The probe covers 585 complete fixed chunks and 752 complete review chunks. The final 240 fixed and 62 review tokens are outside the experiment. The review includes one additional complete chunk beyond the historical sweeps. Only the first 751 chunks (83,472 predicted padded rows) are used when comparing with those traces.

### Test harness correction

The initial harness passed a profiled memcheck but failed before the first ordinary timing sample. On an all-equal input its two graph runs reported different row counts. The same binary failed four more times normally and passed twice with synchronous CUDA launches enabled in isolated diagnostic processes. The synthetic input upload had used the default stream with pageable host memory. The graphs used a nonblocking stream. The corrected harness enqueues the upload on that stream and synchronizes before the host buffer expires. Only the corrected build contributes performance data. The production engine was unchanged.

The corrected binary passed four ordinary smoke runs and Compute Sanitizer memcheck across seven cases with zero errors. All 14 GPU instruction fingerprints matched the earlier build. The timing runs used normal asynchronous launches. The minimum recorded free memory in this standalone probe was 23,074 MiB. That figure cannot establish the margin with the full model resident.

## Results

Sum the graph times of the complete chunks within each process, in milliseconds. Savings compare direct placement to the original projection including its pack.

| Input | Seed | Control | Compact then gather | Direct | Saved | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 191 | 659.105 | 150.727 | 148.383 | 510.722 | 77.487% |
| Fixed | 192 | 714.350 | 162.068 | 159.711 | 554.638 | 77.642% |
| Review | 191 | 920.442 | 435.086 | 424.918 | 495.524 | 53.835% |
| Review | 192 | 954.574 | 448.752 | 438.597 | 515.977 | 54.053% |

Both candidates reproduced every output bit and beat the control in each of 2,674 comparisons per candidate. The [samples](../benchmarks/v191-rows.csv) include 8,022 measurements on frozen inputs and 30 on synthetic inputs. Splitting by launch order gives direct reductions of 77.47–77.67% on fixed and 53.76–54.22% on review. The retained row totals matched the distinct ID counts summed within chunks, 26,662 fixed and 78,001 review. On just the 751 review chunks in the historical sweeps, control and direct totals were 919.158 and 424.160 ms in the first process, then 953.375 and 437.894 ms in the second.

### Break-even risk

With 256 distinct inputs the matching work adds overhead. Direct placement took 1,047.55 versus 1,015.81 µs for the original in process one and 1,044.48 versus 1,028.10 µs in process two. When only the last word distinguished the rows, direct took 1,036.29 versus 1,035.26 µs and 1,068.03 versus 1,052.67 µs. The other cases exercised identical rows, 17 representatives and a signed-zero collision with 129 retained rows. Keep the all-unique cases as regressions when evaluating a fallback for poorly compressible chunks.

### Profiling

[Nsight Systems](../benchmarks/v191-systems.csv) recorded 84 nodes across seven cases. At review chunk 376, 78 representatives survived. Packing and projection in the control took 6.528 and 1,072.100 µs. Direct placement took 5.024 µs for matching, 2.976 for indexing, 2.208 for packing, 350.273 for projection and 13.312 for scatter. Compact output required 20.352 µs for scatter. Six original kernel fingerprints matched v147. Use the unprofiled paired totals above to estimate impact.

## Decision

Take direct placement into an opt-in combined prefill trial only on full layer-zero chunks. Measure the complete fresh requests including setup and tail processing. Check graph capture, scratch lifetimes, every target output, generation, memory pressure and independent workloads before changing dispatch. The projected saving of roughly half a second applies to this single projection across a review. No full inference request was measured here.
