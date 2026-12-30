# Independent qualification of the staged draft

v221 tested the [v220 executable](STAGED_DRAFT.md) without changing its options. **Five of six timing thresholds passed.** Review prefill missed by 0.592 s. Keep v57 and v4-slim available. No release for this checkpoint.

## Matched controls

Each line combines two fresh starts in opposite orders. The first fixed order was v57, v147, v220. The review used the reverse order first. v57 used its original binary and 96 protected experts per layer. The v147 control ran on the same executable as the candidate with the candidate switches off. Both modern arms used zero protected slots. Every selected expert still ran. All used the historical sampler, 26,624 draft rows, 248,320 target rows, original weights and full input. No hardware changes.

| Workload | Arm | Prefill s ± sample SD | Process s | Pooled tok/s | Minimum reply | Follow-ups incl. wait | MHz / kJ |
|---|---|---:|---:|---:|---:|---:|---:|
| 150,000 | v57 | 159.076 ± 0.492 | 180.190 | 315.551 | 301.205 | — | 1385 / 45.75 |
| | v147 | 118.849 ± 0.087 | 139.885 | 316.722 | 300.980 | — | 1307 / 34.12 |
| | v220 | 116.745 ± 0.474 | 137.907 | 318.518 | 302.606 | — | 1291 / 33.59 |
| 192,574 | v57 | 213.019 ± 0.255 | 255.818 | 186.693 | 177.956 | 143.606 | 1370 / 61.05 |
| | v147 | 158.645 ± 0.744 | 200.700 | 192.434 | 181.285 | 149.010 | 1287 / 45.52 |
| | v220 | 155.592 ± 2.105 | 197.357 | 194.237 | 182.957 | 149.917 | 1273 / 44.72 |

Process time includes loading, cold prompt, remaining turns and exit. The clock and energy columns cover sampled prefill windows only. Compare both orders given clock drift. v220 saved 2.212 and 1.745 s through exit on fixed against v147, and 4.323 and 2.363 s on review. Against v57 those pairs saved 42.206 and 42.361 s, then 59.756 and 57.167 s. The review starts took 154.104 and 157.081 s to prefill. Keep the faster development result separate.

v220 fixed load averaged 9.139 s, tokenization 25 ms and cold TTFT 118.052 s. Review load averaged 7.339 s, tokenization 95 ms, cold TTFT 157.011 s and follow-up TTFT 1.675 s. The request clock starts after loading. The fixed run still averages 4.19 visible intervals per verification round against 1.86 on review. The v220 review has 2,429 rounds and 69.2% draft acceptance. Prefill savings do not solve that gap.

## Independent coding tasks and near-capacity replay

[Two new four-turn scenarios](../tools/holdout.py) use installed Python sources, a tool request, a two-file edit, a fixture and a review. Feedback is computed from live answers. A structural checker compares expression syntax trees without executing generated code. Equivalent formulations may fail. [Model-free tests](../tests/independent.py) check cancellation and email defect behavior. Neither scenario was used to choose v220. The ledger, rollout and hot histories reuse their original source investigations.

| Case | Input | Prefill s v57 → v220 | Process s v57 → v220 | Pooled tok/s v57 → v220 | Checks in turn order |
|---|---:|---:|---:|---:|---|
| Async batch | 194,007 | 212.57 → 156.27 | 227.97 → 171.78 | 287.70 → 289.97 | pass, fail, pass, pass |
| Mail | 195,398 | 214.84 → 157.83 | 230.12 → 173.28 | 267.09 → 272.10 | all four pass |
| Ledger | 251,669 | 280.45 → 206.30 | 302.16 → 228.14 | 192.91 → 197.05 | pass, pass, fail, fail, fail, pass |
| Rollout | 248,830 | 276.04 → 203.03 | 301.95 → 228.44 | 211.57 → 218.82 | fail, fail, pass, pass, pass, fail |
| Hot experts | 251,633 | 279.44 → 205.66 | 315.35 → 240.54 | 183.32 → 188.58 | pass, pass, fail, fail |

All four review cues passed. All 12 fixed replies stopped at EOS. Across 32 completed processes and 156 replies, prompt IDs, target IDs, rendered bytes, feedback, stop state and verdicts matched across arms. Matching outputs alone cannot establish task success. The lowest reported free memory was 657.898 MiB on v57 and 703.898 MiB on v220, above the 640 MiB floor.

[Two exclusions](../benchmarks/v221-exclusions.csv) preceded complete runs. A 121,247-token batch history failed the long KV guard before prefill. The independent cases gained relevant standard-library dependencies before measurement. The original questions and grading remained fixed. The first rollout stopped after one reply when the historical timing file needed by the tool was absent. The launcher never recorded process wall or exit code. The retry used the original archived inputs. The first ledger audit needed a CSV fix for an absent 32nd token on a five-token reply. It passed on the original data without another start. The harness now checks input and tool hashes before dispatch.

## Recheck

Run `python tools/qualify.py` and `python tools/decision221.py` with assertions enabled. They read public [attempts](../benchmarks/v221-attempts.csv), [turns](../benchmarks/v221-trials.csv), [work](../benchmarks/v221-work.csv), [resources](../benchmarks/v221-resources.csv), [clocks](../benchmarks/v221-clocks.csv), [power](../benchmarks/v221-power.csv) and [summary](../benchmarks/v221-summary.csv). GPU RX/TX estimates integrate sampled device counters across each process. Expert and KV requests count logical bytes. WDDM shared allocations do not measure PCIe traffic.

For a new run see the [benchmark guide](../benchmarks/README.md). The laboratory harness requires local executable archives, histories, and the original load manifest. Run `python tools/qualify.py preflight` and `./tools/qualify.ps1` to verify histories and print the order. Each `-Step N` requires a fresh output directory. Export with `python tools/qualify.py export` followed by `python tools/decision221.py export`. Raw model files, outputs and profiler databases remain private.
