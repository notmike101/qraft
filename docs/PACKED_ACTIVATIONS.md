# Writing verifier activations in matrix order

The slowest v56 stream needed to save [6.14 ms across 127 rounds](BATCH_COSTS.md#two-fresh-starts) to reach 300 visible tokens/s. The v57 experiment keeps the same batch decisions and moves the conversion to the kernels that produce the activations. It also cuts redundant work in the attention reduction.

[Fixed prompt](../README.md#benchmarks) · [Restored comparisons](../benchmarks/v57-restored.csv) · [Nsight Systems rounds](../benchmarks/v57-reply.csv)

## Why there were so many launches

Each lane of a warp multiplies four weights in a Q8 tile. Lane 5 needs activation indices 5, 37, 69 and 101. The old path gathered them into one `float4` using `packInputs` before the next matrix kernel. For each multi-position round, 40 backbone layers needed an input and an output conversion. Widths four, six and eight needed a third conversion for the vectorized expert gate. One more conversion fed the vocabulary projection.

| Width | Seed 17 rounds | Old packing launches per round | New launches per round |
| ---: | ---: | ---: | ---: |
| 1 | 17 | 0 | 0 |
| 2 | 35 | 81 | 1 |
| 3 | 13 | 81 | 1 |
| 4 | 7 | 121 | 1 |
| 6 | 16 | 121 | 1 |
| 8 | 39 | 121 | 1 |

Three switches in [the verifier](../tests/spec150.cu) control the changes.

- `--pack-mix` writes a second view from the [residual mixer](../src/mix_rows.cuh) into gate scratch after the down projection consumes it. The joint input projection and wide resident gate read it on the main stream. The unchanged view still feeds the draft feature taps, sparse attention indexer, router and cold experts.
- `--pack-output` sends [DeltaNet gating](../src/linear.cuh) and [sparse attention](../src/qsa.cuh) straight to projection scratch. A separate destination prevents one warp from overwriting values another warp still needs. The [dispatch](../src/engine.cuh) checks the single-plane Q8 shape and retains the same matrix tiles and accumulation order. A scalar or unsupported projection keeps the ordinary layout.
- `--warp-combine` assigns one attention chunk to each lane for the peak reduction. At long context the selection has 32 complete chunks and up to three more positions in a tail. Lanes exchange the scales and chunk weights with warp shuffles. Both weighted sums still accumulate in chunk order. Short selections use the original loop. This switch applies during decoding, including scalar steps.

The changes leave the expert placement, page budget, model files, proposal ranking, target logits, sampling and prefill computation unchanged. Neither expert weights nor KV pages travel over PCIe for these layout conversions. This experiment reduces GPU work on the critical path between transfers.

## Same executable with and without the switches

The first measurement restored a 150,000-token prefix with the archived v56 executable. Four more unprofiled processes used one new build, alternating the switches in opposite orders. Each ran seeds 16 through 21 with the same prefix restored for every reply. These are diagnostics. The fresh qualification starts from an empty cache.

| Order | Executable | Switches | Pooled visible tok/s | Minimum tok/s |
| ---: | --- | --- | ---: | ---: |
| 1 | Archived v56 | Off | 312.95 | 299.26 |
| 2 | v57 | Off | 316.87 | 303.65 |
| 3 | v57 | On | 321.18 | 306.85 |
| 4 | v57 | On | 321.46 | 306.86 |
| 5 | v57 | Off | 319.06 | 304.62 |

Across the matched pairs, enabling all three changes raised pooled speed from **317.96 to 321.32 tok/s** (+1.06%). Mean total streaming time fell by 69.87 ms per six replies. Target verification accounted for 69.34 ms of that reduction. Seed 17 saved 15.24 ms on average. The two controls themselves differed by 2.19 tok/s. Use the paired measurements to estimate the effect of the switches. The older executable also differs in compilation and timing.

All five runs produced identical IDs and text for all 2,131 visible tokens, with six EOS stops. Each took 510 target rounds with 1,953 proposals and 1,621 accepted. Each recorded 859 expert misses and 63,448 KV page misses with 8,905 expert slots. The earlier price study changed the batch schedule. Here all six width histograms match across all five runs.

## Nsight Systems

We profiled the complete second reply through EOS after the same first reply. All four captures had 8,891 expert slots, 14 fewer than the unprofiled restored runs. Each followed the same sequence of 127 verification graphs. Enabling all three switches removed **11,280 packing launches** per reply. The last 110 calls serve the vocabulary projection.

| Order | Packing | Residual mix | DeltaNet gate | Attention combine | Input matrices | Output matrices | Resident gates | GPU busy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 14.99 | 57.66 | 7.12 | 10.49 | 189.58 | 91.60 | 265.36 | 1,349.78 |
| On | 0.13 | 59.43 | 7.18 | 6.29 | 190.27 | 91.71 | 271.71 | 1,342.79 |
| On | 0.13 | 59.03 | 7.18 | 6.29 | 191.89 | 91.82 | 270.54 | 1,342.50 |
| Off | 14.63 | 57.53 | 7.14 | 10.52 | 189.55 | 91.42 | 267.48 | 1,352.31 |

All times are milliseconds summed over verification rounds. Each named column totals kernel durations. GPU busy measures the union of kernel intervals across both streams inside the target graphs. The named columns cover only part of each graph and may overlap.

The mix kernel took longer to write the second layout. Resident gates and input matrices also ran longer on average. In total the seven named groups fell from 637.53 to 626.80 ms. GPU busy time across the full graphs fell by 8.40 ms on average. Host submission timing changes under node tracing, so all throughput results use unprofiled runs.

## Nsight Compute

To separate packing from the warp reduction, we measured the four attention variants in the CUDA test at width eight, starting with 150,000 occupied positions. Each used 128 blocks of 256 threads. The [counters](../benchmarks/v57-combine.csv) cover one launch per variant.

| Output | Peak calculation | Warp instructions | Global load sectors | Global store sectors | Duration |
| --- | --- | ---: | ---: | ---: | ---: |
| Ordinary | Sequential | 784,384 | 251,331 | 4,096 | 12.064 µs |
| Ordinary | Warp | 304,384 | 218,330 | 4,096 | 9.024 µs |
| Packed | Sequential | 790,528 | 251,450 | 16,384 | 12.128 µs |
| Packed | Warp | 310,528 | 217,565 | 16,384 | 9.184 µs |

For packed output, the warp version executed 60.7% fewer instructions. The strided packed writes touched four times as many store sectors as ordinary writes. Each variant read about 4.49 MB from DRAM. The packed version saves the separate conversion in the integrated graph. An isolated kernel time excludes that launch and cannot predict the reply speed by itself.

These PowerShell commands select the last four `combine` calls of the test. The skip count depends on the fixture's loop order. `trace57.py` validates the template arguments, block dimensions and grid size when exporting.

```powershell
$base = "profiles/v57-combine"
$metrics = "dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,launch__registers_per_thread,gpu__time_duration.sum"
ncu.bat --kernel-name-base function --kernel-name combine --launch-skip 236 --launch-count 4 --metrics $metrics --export $base build/packed_producers.exe
ncu.bat --import "$base.ncu-rep" --page raw --csv --print-units base > "$base-raw.csv"
```

## Two fresh starts

We launched the standalone verifier twice with the [same binary and flags](../benchmarks/v57-args.json). Each process evaluated all 150,000 tokens, left 512 positions for output, then restored the prefix five times. No profiler, HTTP server or concurrent inference job ran during qualification. Sampling used temperature 1, top-k 20 and top-p 0.95. DFlash2 scored a source-ranked 26,624-row draft vocabulary. Target sampling retained all 248,320 logits.

| Seed | Visible tokens | Rounds | Start A tok/s | Start B tok/s | Time to spare at 300, slower start (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 380 | 91 | 304.95 | 304.34 | 18.02 |
| 17 | 483 | 127 | 303.40 | 300.95 | 5.09 |
| 18 | 349 | 84 | 320.10 | 319.54 | 70.94 |
| 19 | 284 | 70 | 312.62 | 309.83 | 29.91 |
| 20 | 365 | 88 | 312.16 | 311.21 | 43.72 |
| 21 | 270 | 50 | 377.41 | 376.76 | 182.69 |

For each reply, the last column is the interval budget at 300 tok/s minus the longer of its two streaming durations. The count of timed intervals is one less than the visible token count. Seed 16 follows prefill in each process.

| Metric | Start A | Start B |
| --- | ---: | ---: |
| Pooled visible tok/s | 317.036 | 315.612 |
| Fresh prefill (s) | 154.413 | 157.292 |
| Prefill tokens/s | 971.4 | 953.6 |
| First token after fresh input (s) | 155.733 | 158.606 |
| Median warm first token (ms) | 0.388 | 0.398 |
| Minimum free device memory at reply end (MiB) | 690 | 690 |

**12 of 12** streams reached 300 tok/s. The [4,250 measured intervals](../benchmarks/v57-pacing.csv) took **13.435665 s** for **316.322257 tok/s** pooled. Median reply speed was 311.69 tok/s. The gain over v4-slim at 152.675430 tok/s was 107.19%. Across builds v57 gained 1.21% over v56. The earlier same-executable comparison gives a more direct estimate of the effect of the switches.

Across the 1,020 rounds, [target verification](../benchmarks/v57-cost.txt) averaged 11.592 ms of the 13.172 ms between visible batches. The tightest margin was 5.09 ms over the whole second seed 17 reply. Hardware and scheduling variation could erase it on another run.

The fresh streams pooled 304.65 tok/s and the ten warm streams pooled 318.98 tok/s. Counting the first-token wait gives 2.399 tok/s on the two uncached requests and 13.00 tok/s across the twelve requests. These request timings exclude model load. The [prefill segments](../benchmarks/v57-prefill.csv) use the same sweep plan as v56. Variation here cannot establish a gain in prefill.

## Memory and PCIe

Each unprofiled fresh process held 8,939 expert slots, used the same 96,000 prompt page slots and made the same 36 prefill sweep copies (17,515,413,504 bytes). Across six replies per start, 829 expert misses requested 1,751,949,312 bytes. The 63,448 page requests added 519,766,016 bytes. These counters match v56. They measure requested payloads and exclude other link traffic and protocol overhead. See the [hardware samples](../benchmarks/v57-host.txt) for observed PCIe throughput.

Under load the link negotiated PCIe Gen3 ×8. During generation the GPU received a median 285.72 and 369.98 MiB/s in starts A and B. Median GPU utilization was 100% in prefill and 98% in generation. Generation averaged about one logical CPU core in each process. The machine still has CPU capacity, and the sampled link rate alone does not establish the duration of individual stalls.

WDDM process counters peaked at 22.374 GiB dedicated and 23.039 GiB shared in both starts. The process working set peaked at 45.912 GiB and available physical memory remained above 69 GiB. The minimum reply-boundary free memory was 690 MiB, 50 MiB above the test threshold. These are sampled readings and boundary checks. They cannot rule out a shorter transient peak.

## Correctness and scope

All 4,262 visible IDs, rendered bytes and twelve EOS stops matched v4-slim. Each start used 510 rounds, with 1,621 of 1,953 draft tokens accepted. The [per-seed counts](../benchmarks/v57-seed-widths.csv) match v56. Each process restored the complete prefix at the five warm boundaries.

A [separate restored run](../benchmarks/v57-checks.csv) added `--check-selector --check-list` to the candidate flags. The selector compared 57,120 draft scores. The verifier matched 4,778,220 graph-produced shortlist entries against separately launched target reductions, byte for byte. The diagnostic reproduced the 2,131 visible IDs, text, widths and miss counts. Timing runs omitted both checks.

The coding checks reproduced the baseline's limitations. Seed 17 still fails a generated assertion. With the generated assertions removed for diagnosis, its function passed the 100 integer cases, as did the other five. Seeds 17, 19 and 20 still fail the fractional probe. Identical generations establish parity on this fixture. Other prompts and seeds can yield different results.

## Four-turn agent session

We replayed the frozen review of expert eviction in 74 source files. This separate workload starts at 192,574 occupied tokens, incorporates tool feedback and grows to 199,194. All four output hashes, turn lengths, stop states and check results matched v56. The first answer hit a 1,536-token cap and included an arithmetic error.

| Turn | Occupied tokens | Visible tokens | Rounds | v56 tok/s | v57 tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 194,110 | 1,536 | 851 | 176.94 | 178.32 |
| 2 | 195,328 | 612 | 328 | 188.13 | 190.02 |
| 3 | 197,260 | 1,185 | 588 | 196.43 | 198.06 |
| 4 | 199,194 | 1,182 | 637 | 184.21 | 185.81 |

The session streamed **186.73 tok/s**, versus 185.17 on v56. Follow-up requests including the wait for the first token delivered 143.76 tok/s. With process startup, 209.55 s of prefill and the remaining session costs included, the overall rate was **17.88 tok/s**. Each build was measured once on this conversation.

The [four turns](../benchmarks/sessions.csv) generated 4,515 visible tokens over 2,404 target rounds, or 1.88 timed intervals per round compared with 4.17 at 150K. [Batches of four or more](../benchmarks/v57-session-widths.csv) accounted for 22.50% of verification time here and 69.16% on the fixed prompt. The conversation requested 22.36 GB of expert data and 3.64 GB of KV pages. The smallest free-memory reading at a turn boundary was 812 MiB.

The 300 tok/s threshold applies to whole replies in the fixed exercise. The slowest rolling 64-interval windows in v57 delivered 211.91 tok/s there and 117.07 tok/s on this conversation. See the [interactive report instructions](../benchmarks/README.md#compare-delivery-within-a-reply).

## Reproduction and checks

In an SM 86 Release build, compile the opt-in validation target alongside the verifier.

```powershell
cmake --build build --parallel 2 --target packed_producers spec150
.\build\packed_producers.exe
python tools/trace57.py
python tools/check57.py
python tools/width48.py --v57
python tools/pace_report.py --v57
```

The [CUDA test](../tests/packed_producers.cu) compares FP32 bytes before sampling. It checks the ordinary and packed views against the old producer followed by `packInputs`, including a guard past the destination. All six widths passed. The attention cases start at lengths 1, 63, 64, 65, 1,984, 1,985, 2,047, 2,048, 2,049 and 150,000. Adjacent positions vary the tail within a batch.

The Python checks use NumPy and the published tables. The pacing report writes an interactive HTML file under `results/`. For a new empty-cache measurement use the [fresh replay instructions](../benchmarks/README.md) with [v57 arguments](../benchmarks/v57-args.json). Removing only the three switches reproduces the [v56 settings](../benchmarks/v56-args.json). Keep the v4-slim scalar fallback available.

Recreating the traces requires the local prompt and draft sidecar used by [the reply profiler](WARM_REPLY.md). Starting from a restored v56 command, use the same v57 executable with and without the three switches. Record the first two replies, capturing only the second with `--profile --profile-reply 1 --runs 2`. Repeat in reverse order. The local export also needs the separate selector and shortlist diagnostic and the Nsight Compute CSV. With the original archive names, `python tools/trace57.py export` checks the command lines, binary hashes, visible outputs, schedules and graph boundaries.
