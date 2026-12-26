# Where long prompts spend time

[Performance goal](PERFORMANCE_GOAL.md) · [v57 baseline](PACKED_ACTIVATIONS.md) · [Replay instructions](../benchmarks/README.md#v58-prefill-investigation)

This study uses one Windows RTX 3090 and Qraft's standalone CUDA verifier. The target is the two-shard Qwen4-35B-A3B `UD-Q4_K_XL` model. DFlash2 has a 26,624-row proposal table. The target samples all 248,320 logits. All results use fresh processes. The fixed exercise has five subsequent prefix hits per process. The coding session has three subsequent tool turns.

## Control replay

We reran the archived [v57 executable](https://github.com/notmike101/qraft/commit/ba2c2ac) with [unchanged options](../benchmarks/v57-args.json) and the frozen 74-file review. [Per-turn measurements](../benchmarks/v58-controls.csv) matched the historical prompt and generated IDs, output bytes, stop conditions, round counts, widths, expert misses and KV requests. The task checks gave the same results. Output agreement preserves [known limitations](PACKED_ACTIVATIONS.md#correctness-and-scope).

| Workload | Archived v57 prefill | Replay prefill | Archived visible tok/s | Replay visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 150,000 fixed | 155.85 s | 156.81 s | 316.32 | 316.62 |
| 192,574 opening through 199,194 occupied | 209.55 s | 209.58 s | 186.73 | 186.82 |

The fixed historical result combines two processes. The replay is one independent start per workload. First-token waits were 158.13 s and 211.01 s respectively. The three tool follow-ups delivered 143.98 tok/s including first-token waits. Pooled generation divides visible intervals by total first-to-last time. It excludes the first token in every reply. The complete agent conversation had 4,515 visible tokens and 4,511 intervals.

## Where the GPU spends the time

The Nsight Systems capture traces the actual opening from process launch through the 1,536-token first reply. It uses the archived executable with only the number of turns changed. Graph nodes are traced individually. The microbenchmark compiled on the CPU during part of this diagnostic capture. The unprofiled controls and trials ran separately. Timings from profilers are diagnostic.

### Fresh prefill

[Four sweeps](../benchmarks/v58-sweeps.csv) cover 751 full chunks of 256 tokens. They account for 192,256 of the opening tokens. The final 318 tokens are part of the full request timing and outside this sweep breakdown. Kernel time per chunk rose from 266.65 to 285.15 ms as the occupied context grew.

| [CUDA kernel](../benchmarks/v58-shapes.csv) | Summed seconds | Share of kernel time |
| --- | ---: | ---: |
| Routed expert products, `matrixExpert` | 71.83 | 34.80% |
| General packed Q8, `packedMatrix` | 47.87 | 23.19% |
| Existing large Q8 specializations, `staticPrompt` | 41.40 | 20.05% |
| Sparse attention, `attendTile` | 12.47 | 6.04% |
| Recurrent update, `delta` | 11.18 | 5.42% |

The sweeps span 208.362 s. At least one kernel ran for 206.396 s. CUDA logged 29.64 GB of explicit host-to-device copies in 4.603 s. Of that time **3.938 s overlapped kernels**. The rest of the sweep wall time breaks down into 0.665 s with H2D outside kernels, 0.446 s of other copy-only time and 0.855 s in neither. CPU n-gram gather ranges totaled 0.391 s inside these sweeps. These intervals are measured by taking unions of timestamp ranges. Simultaneous work can contend for bandwidth. The copy columns omit GPU reads of mapped host memory.

Eliminating every general packed Q8 launch for free would still leave over 160 s of sweep time at unchanged costs elsewhere. The 135 s opening target requires gains from additional kernels.

### First reply

The trace contains [851 target rounds](../benchmarks/v58-targets.csv). Widths one and two account for 661 rounds and 68.97% of target range time. Width one means only the pending token goes to the target. Width two checks one proposal as well. [Per-kernel totals](../benchmarks/v58-nodes.csv) put the input projections and expert gates high on both lists.

| Width | Rounds | Mean target range | Mean time with kernels active | Mean expert copies | Mean page fill |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 269 | 7.464 ms | 6.388 ms | 0.345 ms | 0.119 ms |
| 2 | 392 | 9.581 ms | 8.256 ms | 0.575 ms | 0.245 ms |

Expert copies took 0.528 s across all widths, of which 0.100 s overlapped the resident gate kernels. Page fills took 0.227 s. These kernels access mapped memory, so use requested bytes and sampled PCIe traffic alongside their durations. Across all widths the graph launch API ranges alone totaled 0.950 s under tracing. Profiler overhead can be substantial here. Extrapolating those host intervals to a production launch saving would be misleading.

## Testing narrower Q8 projections

The `--shape-q8` experiment makes the input width and stride compile-time constants for five projection shapes in batches of 256 and 240. The 260-row matrix has only one valid warp in its last block. The inverse projection skips the four injection values at the end of each input row. The kernel keeps the FP32 multiply order and XOR reduction. It leaves short verifier batches, expert routing, checkpoints and sampling unchanged.

[Two microbenchmark processes](../benchmarks/v58-projection.csv) use model weights and generated finite inputs. Each arm first compares the entire output and guard bytes against the existing dispatcher. Eight timed passes per process alternate forward and reverse order. Each timed sample cycles through six copies of the packed weight tensor. We compare medians within each process and order, then take the median of the four relative reductions. The 64-position experiments stay outside the dispatcher.

| Input → output | 256-token reduction | Worst of four | 240-token reduction |
| --- | ---: | ---: | ---: |
| 4096 → 2048 | 8.14% | 8.05% | 8.16% |
| 8192 → 260 | 16.27% | 13.03% | 15.42% |
| 256 → 8192 with stride 260 | 12.31% | 11.21% | 10.94% |
| 2048 → 512 | 6.09% | 4.19% | 5.62% |
| 512 → 2048 | 9.09% | 8.01% | 8.82% |

[Nsight Compute](../benchmarks/v58-compute.csv) profiled both implementations at 256 positions for each tensor. The 8192 → 260 launch cut registers per thread from 167 to 96 and raised achieved occupancy from 20.06% to 31.63%. Executed instructions fell from 52.29 to 47.55 million. DRAM read traffic rose from 12.06 to 24.95 MB. All five specializations reduced instructions and increased occupancy, with zero local load sectors measured. DRAM counters may exclude writes held in cache. Profiled times are separate from the CUDA event comparison.

## End-to-end switch comparison

The [four unprofiled trials](../benchmarks/v58-trials.csv) use one [executable](https://github.com/notmike101/qraft/commit/000bed0) and change only `--shape-q8` and the run label. We ran the fixed test on then off and the agent test off then on. Each cell has **one fresh process**. This is an initial comparison. Qualification requires opposite-order repeats on each workload and the independent transfer cases. The [v57 configuration](../benchmarks/v57-args.json) remains the fallback alongside [v4-slim](../benchmarks/v4-args.json).

| Workload | Switch | Fresh prefill | Fresh TTFT | Process wall | Visible tok/s | Slowest reply | Follow-ups with waits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 150K | Off | 157.44 s | 158.79 s | 178.40 s | 316.26 | 301.35 | — |
| Fixed 150K | On | 153.52 s | 154.83 s | 174.75 s | 314.76 | 302.97 | — |
| Agent 192K | Off | 210.20 s | 211.63 s | 252.92 s | 186.79 | 177.91 | 143.90 |
| Agent 192K | On | 207.40 s | 208.84 s | 250.13 s | 186.09 | 177.50 | 143.29 |

The fixed run saved **3.93 s (2.49%)** in prefill. All six visible rates exceeded 300 tok/s, but their pooled 314.76 fell short of 316. The agent opening saved **2.79 s (1.33%)**. The full session took 250.13 s for 4,515 tokens, or 18.05 tok/s including startup. Both generation measures fell slightly. One pair gives no reliable estimate of such small differences. The switch stays experimental.

Each process evaluated every input token from empty state. The [cumulative prefill timers](../benchmarks/v58-chunks.csv) stop at the indicated token boundaries. The end-of-prefill timer also includes final setup. The native `load_ms` field is inclusive startup inside the executable, including tokenization, prompt construction and weight setup. `map_tokenizer_ms` covers GGUF mapping and tokenizer construction. `tokenize_ms` covers prompt preparation and encoding. Both are nested in startup. The original fixed executable has no separate tokenization timer. TTFT is measured from the start of the native request. Process wall time includes startup and teardown.

### Output and memory checks

Both settings agreed with the v57 replays on every output ID, rendered byte, stop, prompt, tool input, accepted count by width and rollback count. The fixed runs kept all six EOS stops. Each agent run hit the 1,536-token cap on the first turn and EOS on the next three. All four task checks passed. These checks establish that expected cues appear. They cannot establish that every claim in an answer is correct.

At reply boundaries, at least 690 MiB remained free on the fixed exercise and 812 MiB on the review. The minimum rate across any 64 visible intervals with the switch enabled was 214.03 tok/s on the fixed test and 116.29 tok/s on the review. Per-turn gap percentiles appear in the trial CSV. Several tokens can arrive together after verification.

During prefill the GPU showed 100% median utilization at 1,365–1,395 MHz across the four switch trials. The CPU averaged 0.071–0.085 logical cores in this window. The link negotiated PCIe Gen 3 ×8 under load. The WDDM peaks remained at 22.374 GiB dedicated on the fixed task, 22.254 GiB on the review and 23.039 GiB shared on both. The transfer counters matched in each pair, with 17.52 GB in fixed sweeps and 29.19 GB in agent sweeps. Nsight also counts n-gram and other explicit copies outside those engine counters.

The [device and host samples](../benchmarks/v58-hardware.csv) give per-process memory peaks and windowed telemetry. Prefill sampling excludes the boundaries. The first-reply window is estimated from native load time, TTFT and the last token, so the short fixed reply has only a few samples. The Windows shared allocation is a process memory counter. It does not measure PCIe transfer volume. The [artifact hashes](../benchmarks/v58-artifacts.csv) identify the v57 control executable, model shards, DFlash2 weights, ranking, options and observed CUDA libraries. The candidate and control used the same five observed CUDA DLLs and NVIDIA driver 621.47.

### What limits agent speed

The [unprofiled per-width counters](../benchmarks/v58-rounds.csv) show that widths one and two used **16.41 s** in the archived-binary agent replay. The entire first-to-last budget for 300 tok/s is **15.04 s**. The other widths took another 7.73 s. The replay averaged 1.88 visible intervals per round, compared with 4.17 on the fixed exercise. The fixed run used width eight 186 times out of 510 rounds. The agent used it only 67 times out of 2,404. Forcing wider verification also risks more rejected proposals and rollback work.

The four agent turns requested 22.36 GB of expert weights and 3.64 GB of KV pages. The engine executed every selected expert. These are requested bytes, including requests that can overlap compute. They do not directly give elapsed PCIe time. A prefill-only projection change cannot improve acceptance. The next generation experiment needs to lower the cost of narrow target passes or commit more tokens per round at unchanged target sampling.

## Wider routed expert tiles

The [routed projection experiment](../tests/routed_tiles.cuh) tests an independent change to the 2048 → 512 gate and up products. It uses real GGUF weights from layers 0 and 25. Synthetic inputs and sampled routes use two seeds and historical expert frequencies. Each token selects eight distinct experts. No previous answers or routes enter the verifier. This is a microbenchmark, separate from the switch trials above.

For tiles containing five to eight routes, arm 4 assigns eight output rows per warp, up from four. Each warp reuses the input across twice as many rows, then performs two 32-output reductions in the original order. Tiles containing up to four routes keep their existing kernel. The [timings](../benchmarks/v58-routed.csv) include both kernels. Every arm matched the reference computed from unpacked weights for every output. There are eight comparisons per shape and batch across two processes, two routing seeds and both execution orders. Each compares median CUDA event times for four passes of twelve launches per arm.

| Tensor | Batch | Median reduction, arm 4 | Worst reduction |
| --- | ---: | ---: | ---: |
| Q4_K gate | 256 | 5.83% | 5.48% |
| Q4_K gate | 240 | 5.50% | 4.95% |
| Q5_K up | 256 | 1.61% | −0.25% |
| Q5_K up | 240 | 1.60% | 0.47% |

The other arms test a four-row tile with three or four blocks per SM as a launch bound, and conversion of the minimum code through an FP32 mantissa. None outperformed arm 4 across all shapes. The Q5_K result had a small reversal. Only the Q4_K gate cleared a 4% reduction in every group.

[Nsight Compute](../benchmarks/v58-routed-compute.csv) isolates the changed large tile at batch 256 and seed 22. The Q4_K kernel issued 36.82 million global load sectors, down from 68.93 million. DRAM traffic still rose from 81.22 to 90.93 MB. Registers increased from 125 to 254 per thread and achieved occupancy fell from 32.79% to 16.31%. Neither kernel recorded local loads. This shows a tradeoff between input reuse and register pressure. The next full trial should isolate the Q4_K gate and check its interaction with the Q8 switch. A 5.83% reduction for one product cannot be applied to the whole 71.83 s expert total.
