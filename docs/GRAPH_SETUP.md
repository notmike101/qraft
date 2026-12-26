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
