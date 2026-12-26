# Profiling an entire warm reply

The [v54 measurements](PAGE_BUDGET.md#where-the-warm-replies-saved-time) showed longer waits near the end of the second 150K coding reply. A short trace of the first answer cannot show that part of the workload. The new `--profile-reply` argument selects one reply by zero-based index. The verifier evaluates earlier replies as usual, starts capture after the selected reply’s first token, and stops after the verification loop drains. Without a reply index the existing short capture stays available.

## Two captures of seed 17

Each Nsight Systems trace contains 152,561 GPU kernel events. Both captures cover all 133 verification rounds, including the terminal round. The [analysis](../tools/reply55.py) checks the binary hash, arguments, full prompt fixture checksum, captured text, six target graph IDs, and the width of every final candidate launch. It matches those launches to the recorded sequence of 483 visible tokens. These timings include profiler overhead and exclude prefill. The 24,576-row DFlash2 table and 248,320-row target matched v54. The instrumented binary includes the new capture option.

| Time across 133 rounds | Capture A | Capture B |
| --- | ---: | ---: |
| CPU span of target verification | 1,580.37 ms | 1,618.56 ms |
| Time inside the target graph launch API | 167.26 ms | 206.80 ms |
| From verification start to first GPU kernel | 183.51 ms | 226.59 ms |
| First through last GPU kernel in each target graph | 1,391.17 ms | 1,384.19 ms |
| Union of GPU kernel time within the target graphs | 1,382.34 ms | 1,374.97 ms |
| Resident expert gates | 270.75 ms | 268.50 ms |
| Expert down projections | 170.39 ms | 169.34 ms |
| Attention and DeltaNet input projections | 197.51 ms | 195.43 ms |
| Expert fill kernel | 44.42 ms | 44.13 ms |
| Of that, overlapping a resident gate | 13.46 ms | 13.37 ms |
| Prompt KV fills | 19.93 ms | 20.19 ms |

Rows overlap. In particular, the host graph launch is inside the CPU span. The second capture spent 39.54 ms more in the launch API even though the GPU graph spans were 6.98 ms shorter. A node-level trace adds work to graph submission. The unprofiled measurements remain the speed test.

The profiler left room for 8,896 expert slots. The unprofiled restored and fresh v54 processes had 8,909 and 8,939. The [round table](../benchmarks/v55-reply.csv) includes estimated requests from replaying the independent route audit at the profiler capacity, with the startup byte budget read from the trace. That replay reproduces the preceding reply’s 404 expert fills and 847,511,552 bytes. It estimates 187 expert misses for seed 17. The fresh v54 count was 176. The table also includes the projected KV counts for the split layout. Nsight measures the durations directly.

## Why identical batch widths can cost different amounts

A width-eight batch can ask for 2,560 routed expert applications across 40 layers. Repeated choices let the GPU share weight loads between positions. The distinct counts below sum the unique experts in each layer of each batch. They exclude the shared expert. Only four of 33 eight-position rounds had zero predicted misses.

| Eight-position rounds | Count | Mean distinct choices | Predicted expert fills per round | Mean KV pages filled | Mean GPU span A / B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Within first 100 rounds | 25 | 1,335 | 2.40 | 151 | 15.30 / 15.21 ms |
| Within last 33 rounds | 8 | 1,430 | 3.88 | 296 | 16.01 / 15.97 ms |

Two sequences help distinguish the effects. The steps are zero-based.

* Steps 42–45 and 108–111 both verify 8, 8, 1 and 1 positions. Each sequence has two predicted fills. The later sequence used 3,533 distinct layer and expert combinations across those rounds versus 3,045 earlier. Its GPU span grew by 1.74 ms in capture A and 1.56 ms in B. The resident gates and down projections alone took 1.12 and 0.84 ms longer.
* Steps 93–96 and 128–131 both verify 8, 6, 8 and 8 positions. Predicted fills rose from 11 to 25. The time in the expert copy kernel rose from 2.48 to 5.44 ms in A and 2.48 to 5.12 ms in B. The whole graph sequence took 5.15 and 4.76 ms longer.

These comparisons involve different positions and routes. They show that the longer pauses recur in the GPU workload. They cannot explain the exact difference between the two unprofiled starts. For the next expert matrix benchmark, include high-diversity batches as well as ones with many repeated routes. Report cache misses and unique weight reads separately.

## Reproduction

The command below checks the 266 published rows using only Python and the benchmark tables.

```powershell
python tools/reply55.py
```

The original captures require the [local model](../benchmarks/README.md#model-files), saved prefix, route audit and archived `v55-code24` command. Pick new labels to retain earlier traces. The exporter expects the original labels.

```powershell
cmake -S . -B build/reply55 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/reply55 --target spec150
.\tools\profile-reply.ps1 -Label v55-full17-a -Candidate build/reply55/spec150.exe -Arm v55-code24 -Reply 1
.\tools\profile-reply.ps1 -Label v55-full17-b -Candidate build/reply55/spec150.exe -Arm v55-code24 -Reply 1
python tools/reply55.py export
```
