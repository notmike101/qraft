# Building CUDA graphs during expert placement

The [v51 first-reply trace](DIRECT_JOURNAL.md#the-first-use-of-each-cuda-graph) found 43.15 ms of host setup between beginning capture and submitting the first draft and six target graph shapes. With the model already in memory, the GPU also spends hundreds of milliseconds moving experts into their generation slots. This experiment tests whether the host can use that time to build graphs before the first token.

## Execution order

The [speculative CLI](../tests/spec150.cu) has three modes. They all use the v51 DeltaNet journal and the same input data.

| Mode | Additional flags | When the uncaptured draft runs | When graph capture starts |
| --- | --- | --- | --- |
| Control | None | First draft request | First visit to each width |
| Late warmup | `--prime-graphs --late-warmup` | After submitting the last page move | After the draft warmup |
| Early warmup | `--prime-graphs` | Before KV compaction | After submitting the last page move |

The [draft](../src/dflash.cuh) already executes one uncaptured pass before its first graph launch. The two experimental modes use the final prompt token at offset zero for this pass. They discard its outputs without sampling or publishing any features. It runs after the draft has materialized the prompt history and restored any storage lent to prefill. It uses its own scratch, independent of KV compaction and page relocation. The real request overwrites the host input and the real graph overwrites the results before the selector reads them.

The [engine](../src/engine.cuh) computes slot addresses, switches to decode scratch, packs the signed head and mixer, and finalizes dispatch flags before capture. The [relocator](../src/relocate.cuh) keeps the move lists alive during the callback. It joins the stream even if the callback throws. The callback waits for the draft warmup, captures the draft and all six verification widths and requests graph uploads. It never launches a target graph. The next verified token uses the usual target input copy, state selector and target sampling order.

Both experimental modes require the packed six-width verifier. Removing the extra switches restores first-use construction. The [v4-slim fallback](../benchmarks/v4-args.json) uses the ordinary CLI.

## Validation

A separate restored-prefix diagnostic with `--prime-graphs --check-list --check-selector` checked 58,016 draft scores and 4,725,840 target candidates. The six replies matched v51 in token IDs, rendered output and stops. The timed commands omit both checks.

The three model-free CPU tests cover verification policy, candidate selection and host workers. The relocation test also checked 239,861,760 bytes including cycles, shuffled slots and host loads. The scored six-reply run exercises the graph callback on the real model.

```powershell
cmake -S . -B build/early52 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/early52 --parallel 2 --target spec150 verify selector_test host_workers relocate
ctest --test-dir build/early52 -R '^(verify|host_workers|selector_test)$' --output-on-failure
build/early52/relocate.exe
```

## Timing interpretation

An earlier first draft can shorten the first-to-last visible interval while delaying the first token. Compare the time to finish the first reply, from the start of the request, as well as time to first token, streaming time and process duration. For fresh runs, also report the full prefill duration separately.

The engine's `prime_graphs` diagnostic includes waits. The draft field spans entry into the callback through the draft upload request. The target field includes the final wait on the draft stream. The placement timer includes layout packing only when priming is enabled. These fields overlap other work. Use Nsight Systems to distinguish actual setup on the CPU from the time waiting on the GPU.

## Restored prefix comparison

One binary ran the [six measured sessions](../benchmarks/v52-saved.csv) in the order control, late, early, early, late, control. Each started a new process, restored the 150K prefix, then generated all six replies with seeds 16 through 21. All runs matched the reference on input, emitted IDs and text, stops, verification schedules, replay counts, 855 expert loads and 95,864 KV misses. Each made 518 target calls with 1,613 accepted proposals out of 1,918.

| Mode | Pooled tok/s | First token, ms | First reply streaming, ms | First reply finished, ms | Process, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 313.22 | 1,203.86 | 1,313.15 | 2,517.00 | 26.86 |
| Late warmup | 315.40 | 1,250.11 | 1,265.77 | 2,515.88 | 27.50 |
| Early warmup | 315.11 | 1,224.47 | 1,267.85 | 2,492.33 | 27.15 |

Rates pool the twelve replies per mode. Times are means of two processes per mode. Each process includes load, prefix restore, six requests and cleanup. [First-reply times](../benchmarks/v52-latency.csv) start at the request boundary and exclude load. The engine sampled the first output token after setup.

Late warmup produced the highest streaming rate but delayed the first token by 46.26 ms. It saved only 1.12 ms to the end of the first reply. Early warmup delayed the first token by 20.62 ms and saved 24.68 ms to completion. It finished earlier in both orders, by 22.89 and 26.46 ms. Neither experiment reduced the full process time in these samples. The mean of the late-run median SM clocks was 1,706 MHz versus 1,680 MHz for the other modes. The 0.30 tok/s difference between the schedules is too small to select one based on throughput here.

The [visible token timestamps](../benchmarks/v52-latency.csv) show how the two delays interact. With early warmup, token two arrived at 1,233.06 ms on average versus 1,233.77 ms in the control. Token 64 arrived at 1,504.43 versus 1,528.83 ms. The first-token delay was visible, but the shorter pause to token two had already made up for it in this sample.

Run `python tools/check52.py` for the checked-in comparison. With all local runs, `python tools/check52.py saved` also checks the raw scores diagnostic, prompt, schedule and responses, then rebuilds the tables.

## Two fresh 150K starts

The [v52 arguments](../benchmarks/v52-args.json) add only `--prime-graphs` to [v51](../benchmarks/v51-args.json). Each unprofiled start evaluated the 150,000-token prompt once and then reused the complete prefix five times. Every request retained 512 output positions, UD-Q4_K_XL weights, the same sampling settings and full target vocabulary.

The [twelve replies](../benchmarks/coding150k.csv) pooled at **309.472 tok/s**, 102.70% above v4-slim. Streaming time fell from 13.800 s on v51 to 13.733 s on v52. The two opening replies saved 94.92 ms in total, offset by 27.98 ms of additional time across the ten warm replies. Seven of twelve reached 300 tok/s. The change remains optional.

| Measurement | v51 | v52 | How to read it |
| --- | ---: | ---: | --- |
| Fresh generation | 286.85 | 297.53 | tok/s across two replies |
| Warm generation | 312.97 | 312.19 | tok/s across ten replies |
| First token | 156.734 s | 157.692 s | Mean including prefill |
| Prefill | 155.440 s | 156.392 s | Mean excluding load |
| First reply complete | 158.055 s | 158.966 s | Mean including prefill |
| First reply after prefill | 2,614.51 ms | 2,574.09 ms | Includes decode setup and first-token wait |
| Entire process | 176.45 s | 177.39 s | Mean including load and six requests |

The [fresh comparison](../benchmarks/v52-fresh.csv) shows where the benefit landed. Once prefill ended, the opening response finished 40.42 ms sooner on average. The observed 0.95 s increase in prefill outweighed that saving. The new work starts after prefill, which varied by 1.58 s between v52 starts. These samples establish no prefill or whole-process speedup. Including the first-token wait, the two fresh requests delivered 2.39 tok/s and all twelve delivered 12.95 tok/s.

### Remaining time by seed

| Seed | v51 pooled tok/s | A tok/s | B tok/s | v52 pooled tok/s | ms/round | Budget at 300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 286.85 | 298.24 | 296.83 | 297.53 | 13.551 | 13.440 |
| 17 | 290.15 | 286.27 | 290.31 | 288.28 | 12.571 | 12.080 |
| 18 | 321.80 | 323.79 | 322.05 | 322.92 | 13.142 | 14.146 |
| 19 | 313.89 | 309.77 | 312.15 | 310.95 | 13.190 | 13.671 |
| 20 | 300.06 | 300.82 | 299.44 | 300.13 | 13.476 | 13.481 |
| 21 | 372.85 | 373.88 | 373.19 | 373.54 | 14.403 | 17.933 |

Across five misses the time needed to reach the floor fell from 225.49 to 153.87 ms. Seed 16 needs 7.44 ms in A and 13.49 ms in B. Seed 17 needs 77.04 and 53.63 ms, about 85% of the remaining deficit. Seed 20 needs 2.26 ms in B. Building graphs earlier cannot solve the warm cases.

The [target](../benchmarks/v52-cost.txt) consumed 11.704 ms of a 13.256 ms mean round. Seed 17 accepted 350 of 431 proposals in 133 rounds. Its 482 visible intervals allow only 12.080 ms per round. Holding all other costs and decisions fixed, the worst stream needs a 5.20% reduction across all verification widths or a 13.90% reduction if only width eight changes. Run `python tools/width48.py --v52` against the [per-seed measurements](../benchmarks/v52-seed-widths.csv) to reproduce the calculation.

### Correctness and resources

Both processes matched the v51 input, all 4,262 visible token IDs and rendered bytes, twelve EOS stops, [width schedules](../benchmarks/v52-fixed-widths.csv), rollbacks and cache requests. Each verified 518 rounds and accepted 1,613 of 1,918 proposals. The recorded outputs keep the existing assertion failure on seed 17 and fractional-input failures on seeds 17, 19 and 20. The baseline remains available using [v4-slim settings](../benchmarks/v4-args.json).

The two [prefill logs](../benchmarks/v52-prefill.csv) show 155.60 and 157.18 s after loads of 9.16 and 8.82 s. [Host and GPU samples](../benchmarks/v52-host.txt) show 100% median utilization during prefill and 98% during generation. Generation used about 0.95 logical CPU cores on average, with median SM clocks of 1,642.5 and 1,650 MHz. WDDM sampled 22.37 GiB dedicated and 23.031 GiB shared at peak in both processes. Each had at least 694 MiB free at reply boundaries, above the 640 MiB requirement.

Each start requested 1.729 GB across 819 expert misses and 0.785 GB across 95,864 KV misses. The link remained PCIe Gen3 ×8. Device-wide sampled receive medians during generation were 338 and 353 MiB/s. These short samples do not establish a bandwidth reduction. The engine requested exactly the same bytes as v51.
