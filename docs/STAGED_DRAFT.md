# Reusing draft inputs across projections

[Build and replay](../benchmarks/README.md#v220-staged-draft-inputs) · [Prefill configuration](COMBINED_RECURRENT.md#v219-compact-attention-and-projection-reuse) · [CUDA producers](../src/draft_stage.cuh) · [Live integration](../src/dflash.cuh)

## Why change the draft

In v219 both empty-state workloads got faster. Fixed replies at seed 17 still exceeded the allowed duration by 11.930 and 4.119 ms. At 127 rounds, recovering 94 µs per round would cover the larger miss. The v219 Nsight Systems trace of the coding review included 107,424 casts and 28,765 rotations fully contained in 1,919 live CPU draft ranges. Their summed GPU time was 205.834 ms, about 107 µs per range. Some operations publish previously accepted rows. The sum gives a scale for the opportunity. Overlap, the cost of the replacement kernels and profiler overhead all affect the actual saving.

## What changed

With the opt-in `--stage-draft` flag, use the existing BF16 scratch in the draft stream. The option requires `--tensor-window` and its prerequisites.

- The normalization producer writes both the FP32 activation and its existing BF16 projection input. Each subsequent multiply still receives the same type and order of operands.
- The first convolution makes one BF16 input for the query, key and value projections or for the gate and up projections. The gate writes the rounded input of the down projection. The output projection retains its separate cast.
- The 128-component query and key normalizations keep the 256-thread reduction. A block barrier makes the two halves available before rotary updates. Preserve the position expression and the FP32 operations.
- During publication, normalize accepted rows once and reuse the staged input for the ten key and value projections. Bulk history materialization keeps its original workspace and code. Each new draft uses the same stream as publication.

No new persistent allocation, target kernel, sampler change, skip rule or context restriction. The flag is off by default. The timed candidate also uses the v219 prefill and narrow-load switches, so the comparison against v147 measures the combination.

## Validation

The [standalone test](../tests/draft_stage.cu) checked 954,368 output elements across one through eight rows, two and sixteen heads, signed zero and offsets up to 259,860. It compared the FP32 and BF16 outputs bit for bit and checked trailing fences. Compute Sanitizer memcheck reported zero errors. Five native tests passed. The [SM86 fingerprints](../benchmarks/v220-instructions.csv) preserve all 587 control kernels and add four producers. The first host compilation hit MSVC's nested block limit. Parsing the switch in the existing early option section fixed the build.

The [audit](../tools/session220.py) verified the same [route and draft bytes](../benchmarks/v220-checks.csv), [four replies](../benchmarks/v220-profile-turns.csv), [632,838 prefill launches](../benchmarks/v220-shapes.csv) and [2,429 target rounds](../benchmarks/v220-targets.csv). The [dispatch reconciliation](../tools/draft220.py) counts 6,435 forwards including offline audit work and 2,420 publications. Each forward removes 41 casts and ten separate rotations. Each publication removes ten casts and five rotations. That eliminates 364,485 launches over the instrumented run. These counts include the extra audit work. No timing credit is taken for removing it.

| Nsight Systems measure | v219 | v220 |
| --- | ---: | ---: |
| Live CPU draft ranges | 1,919 | 1,919 |
| Total wall time inside those ranges | 2,880.946 ms | 2,663.882 ms |
| Casts fully contained | 107,424 | 9,595 |
| Separate rotations fully contained | 28,765 | 0 |
| Summed cast and rotation time inside ranges | 205.834 ms | 11.563 ms |

See [all counts and times](../benchmarks/v220-draft.csv). These are separate profiled processes. GPU durations of the fused kernels include work previously attributed to other kernels. The difference in host time, 113.113 µs per range, needs verification without tracing.

## Matched requests

[Eight independent starts](../benchmarks/v220-attempts.csv) · [All 40 turns](../benchmarks/v220-trials.csv) · [Per-width work](../benchmarks/v220-rounds.csv) · [Clock samples](../benchmarks/v220-clocks.csv) · [Energy](../benchmarks/v220-power.csv) · [Hardware](../benchmarks/v220-hardware.csv)

Run the same executable on both paths with the same sampling, prompt, context, expert work and state precision. Each arm has two independent starts per case. Every target ID, output byte, stop, task check, rollback count, expert byte and KV byte matched. The smallest free margins at reply boundaries were 703.90 MiB fixed and 827.90 MiB review, above the 640 MiB guard. Values after ± are sample SD across starts.

| Case | Mean prefill s ± SD | Cold TTFT s | Full process s ± SD | Pooled tok/s | Minimum fixed or follow-up tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed v147 | 119.194 ± 0.693 | 120.502 | 140.313 ± 0.562 | 315.685 | 299.985673 |
| Fixed v220 | 116.778 ± 0.357 | 118.085 | 137.700 ± 0.555 | 318.416 | 301.407184 |
| Review v147 | 157.526 ± 1.278 | 158.944 | 199.444 ± 1.208 | 192.405 | 148.665 |
| Review v220 | 153.772 ± 2.277 | 155.192 | 195.758 ± 1.628 | 194.109 | 149.879 |

| First arm | Prefill saved s | Through exit saved s | Candidate minus control MHz | Sampled prefill kJ, control → candidate |
| --- | ---: | ---: | ---: | ---: |
| Fixed control | 2.654 | 2.617 | −8.9 | 34.181 → 33.568 |
| Fixed candidate | 2.178 | 2.608 | −15.0 | 34.076 → 33.509 |
| Review candidate | 6.268 | 5.691 | +23.6 | 45.551 → 44.340 |
| Review control | 1.241 | 1.681 | −30.2 | 45.259 → 44.656 |

The fixed runs pooled 318.372 and 318.460 tok/s with minimum margins of 7.501 and 15.333 ms. The two reviews generated at 194.187 and 194.031 tok/s. Follow-ups include waits. Software thermal limits appeared in 2,109 of 2,119 prefill samples and a hardware thermal limit in one. No settings changed. The faster review prefill ran at 1,312 MHz versus 1,274 MHz on the other start. Keep both orders in the mean.

The [phase comparison](../tools/decode220.py) subtracts paired savings in v219 from those in v220. The change in mean draft saving was 41.363 ms per fixed process and 150.022 ms per review. The corresponding change in first-to-last streaming saving was 57.436 and 170.034 ms. These differences between studies include environmental variation. The controlled comparison within v220 measures the entire configuration.

**Decision.** Freeze v220 for independent qualification. It passed the six overnight timing gates. Historical v57 prefill means exceed these by 39.075 and 55.778 s. A separate fresh v57 comparison, held-out correctness and transfer checks are pending. Defer release until those checks are recorded.
