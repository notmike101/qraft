# Batched PLE projections

The per-layer embedding (PLE) path reconstructs the n-gram input from the host-backed table, then uses two BF16 matrices to turn each 2,048-element vector into an 8,192-element key and a 2,048-element value. These projections occur at layer 1. Both weights live on the GPU. This experiment changes the two matrix products and leaves the lookup, weights, attention cache and sampler intact.

## Why this pair

In the [v46 Nsight Systems capture](STATE_BANKS.md#nsight-systems), the four width-eight key projections each took roughly 300 µs. Every token used a separate set of thread blocks to read the same 32 MiB of keys. At eight tokens, this issues 256 MiB of key reads before accounting for cache reuse. A single warp can reuse its weights for multiple positions without changing the order of FP32 operations.

With `--ple-rows`, one warp handles one output row. Each lane loads its usual 64 BF16 weights in the same order, converts each to FP32 once, and reuses it across the batch. Each position has a separate FP32 accumulator. The [warp reduction](../src/warp_finish.cuh) follows the same XOR addition order as the original. Three and six positions use four and eight accumulator slots for the reduction. Only valid positions reach memory. Single-token decoding and fresh prefill keep their original kernels.

## Isolated CUDA comparison

[The benchmark](../tests/ple_rows.cu) uses the real GGUF weights and deterministic FP32 inputs. It checks every output byte against the original matrix-vector kernel before timing, cycles through four weight buffers, captures 32 launches per CUDA graph and takes the median of ten passes with alternating traversal. A second pass group reverses the initial traversal and changes the input. Each reported time is the mean of the two medians. No answer tokens enter this test.

| Width | Key before, µs | Key selected, µs | Value before, µs | Value selected, µs |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 39.81 | 39.81 | 11.63 | 11.63 |
| 2 | 76.79 | 42.53 | 14.69 | 11.38 |
| 3 | 114.00 | 42.61 | 21.31 | 11.95 |
| 4 | 151.25 | 42.35 | 27.06 | 13.26 |
| 6 | 225.58 | 58.86 | 38.76 | 17.35 |
| 8 | 299.97 | 71.95 | 49.10 | 22.84 |

The [168 medians](../benchmarks/v47-ple.csv) cover both projections and six widths. Mode 0 is the reference. Modes 1–2 use one row per warp, 3–4 use two and 5–6 use four. Odd modes unroll by two and even modes by four. The engine uses mode 2 at widths 2–4 and mode 1 at 6 and 8. Reusing the scalar path at width one avoids a regression on the larger key projection. Applying these isolated savings to [v46 width counts](../benchmarks/v46-session-widths.csv) predicts about 69.6 ms less work per six fixed replies and 105.5 ms per four-turn session. These estimates exclude scheduling, cache effects and the rest of the engine.

```powershell
cmake --build build --parallel 2 --target ple_rows blockcost spec150
.\build\ple_rows.exe
python tools/check47.py screen
```

The Python check uses only the published tables. The CUDA tests require local weights. The integrated block tests additionally use the archived 150K prefix and a recorded continuation.

## Integrated tests

Both paths scored 5,959,680 identical logits at each of six widths. The rollback test compared both starting banks, every partial acceptance length and divergent next inputs. All 58 cases matched their reference state and 14,402,560 continuation logits. Forced loads matched 179,796 expert planes.

```powershell
.\build\blockcost.exe --ple-rows-profile
.\build\blockcost.exe --ple-rows-rollback
```

## Same executable, restored prefix

The [24 streams](../benchmarks/v47-saved.csv) used the same 150K checkpoint, binary and v46 settings, with `--ple-rows` toggled. Each process made 544 verification calls and accepted 1,587 proposals. Each process produced identical tokens, rendered bytes and stop positions. The width counts also matched, along with 841 expert misses and 93,935 KV misses. Each used 24,576 draft rows and the full 248,320-row target.

| Run order | Pooled tok/s | Slowest tok/s | Mean verification ms |
| --- | ---: | ---: | ---: |
| Original | 298.21 | 279.06 | 11.483 |
| Batched | 302.96 | 281.90 | 11.274 |
| Batched | 303.22 | 282.29 | 11.252 |
| Original | 300.96 | 279.26 | 11.360 |

Across the two orders the original ran at 299.58 tok/s and the candidate at 303.09 (+1.17%). These are restored-prefix screens. Run `python tools/check47.py` for the published comparison or `python tools/check47.py saved` with the local binaries and logs to recheck settings and IDs.

## Nsight Systems in the full verifier

Both traces forced four width-eight rounds and recorded 4,920 kernels from the same executable. In each round the two projections immediately precede the embedding gate on its CUDA stream. Their combined mean time fell from 348.38 to 91.54 µs, a 73.72% reduction. Each trace retained the full target projection, 24,576 proposal rows, 160 routed gates and two partial replays.

| Projection | Reference grid | Batched grid | Reference µs | Batched µs |
| --- | --- | --- | ---: | ---: |
| Key | 2,048 × 8 | 2,048 × 1 | 299.88 | 68.26 |
| Value | 512 × 8 | 512 × 1 | 48.50 | 23.28 |

Run `python tools/trace47.py` to inspect the [recorded categories](../benchmarks/v47-trace.csv) without a GPU. The table separates the two PLE projections from the remaining matrix products. In the batched trace, expert products accounted for 32.80% of summed kernel time, other matrix products 17.37% and residual mixing 11.73%. Kernels can overlap, and forcing width eight changes the workload.

The traces confirm that the engine dispatched the intended kernels. They do not measure unprofiled generation speed. With the saved-prefix logs and archived executables, use unused labels for new captures.

```powershell
.\tools\profile19.ps1 -Arm v47-base -Label v47-base-trace -DraftRows 24576 -WidthEight
.\tools\profile19.ps1 -Arm v47-ple -Label v47-ple-trace -DraftRows 24576 -WidthEight
python tools/trace47.py --export
```
