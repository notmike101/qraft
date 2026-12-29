# Combining the attention update with the FFN mixer

Qraft updates four residual branches after attention. The feed-forward mixer immediately reads all four back for normalization. Can we keep the updated values in registers for that reduction, still write the full FP32 residual and preserve [v114](FOLDED_MIXER.md)'s two Q8 products?

## v116 scope and cost

[Trace matching](../tools/inject_cost.py) identifies 30,040 eligible updates in the [v114 review](../benchmarks/v116-windows.csv). There are two injections per block. The one after MoE has a different producer and consumer. Adjacency alone would include updates across block boundaries. The matcher checks the producer, alternation, stream and both following products.

The eligible injection and normalization occupied 0.784 and 0.577 exclusive GPU seconds. The down and up products added 4.375 and 4.067 s. The complete intervals spanned 9.809 s. Between injection and normalization there were only 6.9 microseconds of positive gaps in total. Small apparent overlaps in the trace contributed 1.14 ms. Eliminating dispatch gaps alone offers little. The opportunity is to remove a read of the residual and duplicate work.

## v116 probe

[The probe](../tests/inject_mixer.cu) uses FFN weights from layers 0, 13, 26 and 39 with synthetic activations, including zero and small values. Each 256-thread block processes four positions. Each thread updates eight columns per branch in normalization order. All four gains come from the final columns of the previous low projection. The probe poisons the other 256 columns. The same stream finishes reading the gains before the down product replaces them.

All three variants matched the control bitwise on the residual, normalized values, 260 low outputs, packed 256-column panel and final 2,048 outputs. That covers 4,850,688 floats at 256 positions and 4,547,520 at 240 per comparison. Buffer fences remained intact. Compute Sanitizer memcheck reported zero errors on the v116 and v117 probe builds.

[CUDA event samples](../benchmarks/v116-mixer.csv) include both products. Each timed group uses eight separate residual and gain inputs restored before the event, cycling through four sets of weights. Four independent processes alternated forward and reverse order for 20 measured passes per shape. Each number below is the median change across [eight comparisons](../benchmarks/v116-summary.csv) of ten-pass medians. All eight favored the combined kernel in each cell.

| Branches per block | 256 positions | 240 positions | Registers/thread | Achieved occupancy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | −4.158% | −3.652% | 48 | 51.63% |
| 2 | −3.967% | −3.240% | 80 | 26.31% |
| 4 | −1.903% | −1.126% | 168 | 16.55% |

[Nsight Compute](../benchmarks/v116-compute.csv) at 256 positions measured 23.968 + 19.744 µs for the original front end and 32.832 µs with one branch per block. The full sequence took 275.232 versus 262.560 µs. DRAM reads fell from 53.90 to 45.35 MB while writes rose from 13.63 to 16.39 MB. The wider blocks shared more input loads, but occupancy fell and the full sequences took 262.784 and 267.904 µs. None recorded local loads. Take only the one-branch version into the engine. Applying the 256-position event result to the joined intervals suggests approximately 0.41 s on review.

## v117 integration and trace

Use `--inject-mixer` on top of v114 with `--fold-mixer` and packed normalization enabled. The option defaults off. [Engine dispatch](../src/engine.cuh) checks the two Q8 shapes and restricts the new path to grouped, non-deferred post-attention updates. Decode, post-MoE injection, final mixing and unmatched shapes keep the ordinary path. [The combined kernel](../src/folded_mixer.cuh) uses existing storage with the same lifetime for each of the six chunks. [Instruction checks](../tools/isa117.py) matched all 507 prior kernels, the new kernel against the one-branch probe, and all seven probe kernels across builds.

[Nsight Systems](../benchmarks/v117-windows.csv) recorded 30,040 fewer launches, unchanged copy sizes and counts, and unchanged [draw and schedule checks](../benchmarks/v117-audit.csv) over 4,515 visible tokens. The joined intervals shortened by **0.397 s**. The table partitions trace time by exclusive kernel intervals, including time that overlaps a copy. Positive differences indicate savings.

| Start token | Update and normalization saved | Full FFN mixer saved including products | Whole sweep saved |
| ---: | ---: | ---: | ---: |
| 0 | 139.38 ms | 175.90 ms | 743.89 ms |
| 79,872 | 129.65 ms | 143.75 ms | 352.99 ms |
| 153,600 | 68.16 ms | 76.06 ms | 216.59 ms |
| Total | 337.20 ms | 395.72 ms | 1,313.47 ms |

The [full partition](../tools/sweep117.py) also shows 445 ms saved in other Q8 products and 255 ms in routed operations despite unchanged code there. The two captures were taken at different times. Attributing 1.31 s to this patch would overstate the evidence. Only paired unprofiled starts can test repeatability. H2D outside kernels totaled 1.007 s in [the new sweeps](../benchmarks/v117-sweeps.csv).

## v117 paired requests

[All replies](../benchmarks/v117-trials.csv) · [Attempts](../benchmarks/v117-attempts.csv) · [Settings](../benchmarks/v117-settings.csv) · [Waits](../benchmarks/v117-waits.csv) · [Rounds](../benchmarks/v117-rounds.csv) · [Sweep checkpoints](../benchmarks/v117-chunks.csv)

Eight independent, unprofiled starts compared v114 settings against the same executable with `--inject-mixer`. Each fixed process evaluated all 150,000 tokens from empty state and then restored its checkpoint for the other five seeds. Each review evaluated the 192,574-token opening and three frozen follow-ups. All 40 replies matched the reference IDs, rendered bytes, stops and task checks.

| Workload and setting | Model s | Load s | Tokenize ms | Prefill s | Cold TTFT s | Warm TTFT ms | Process s | Pooled tok/s | Minimum tok/s | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed control | 6.301 | 9.261 | 37.45 | 119.848 | 121.159 | 10.52 | 141.189 | 315.541 | 292.081 | |
| Fixed injected | 6.130 | 9.093 | 26.37 | 119.479 | 120.790 | 10.53 | 140.730 | 316.472 | 299.448 | |
| Review control | 6.013 | 7.622 | 112.26 | 157.857 | 159.280 | 1,667.37 | 200.004 | 193.295 | 182.324 | 149.525 |
| Review injected | 6.214 | 7.718 | 102.35 | 156.384 | 157.807 | 1,664.79 | 198.545 | 193.655 | 182.481 | 149.838 |

Times are means. Load includes model setup. TTFT starts at the request. The warm column covers later replies, with worst review waits of 1,747.69 and 1,737.75 ms. Process time includes setup and exit. The pooled speed uses all first-to-last visible intervals. Follow-ups include waits. The slowest 64-interval windows on the candidate reached 223.16 tok/s fixed and 121.72 on review.

| Order | Control / injected prefill s | Saved prefill s | Saved TTFT s | Saved process s | Injected minus control SM clock |
| --- | ---: | ---: | ---: | ---: | ---: |
| Review, injected first | 157.989 / 155.238 | 2.752 | 2.748 | 2.864 | +25.31 MHz |
| Fixed, control first | 119.887 / 119.315 | 0.571 | 0.567 | 0.368 | +5.27 MHz |
| Fixed, injected first | 119.809 / 119.643 | 0.166 | 0.172 | 0.550 | −3.27 MHz |
| Review, control first | 157.724 / 157.530 | 0.194 | 0.198 | 0.054 | −1.59 MHz |

All four pairs improved prefill, cold TTFT and wall time. Mean prefill savings were **0.368 s fixed and 1.473 s on review**. The fastest review had a 25 MHz clock advantage. The reverse pair saved only 54 ms of process time. One middle fixed sweep regressed by 383 ms. The two pairs per case support a small prefill benefit with considerable uncertainty in its magnitude. The trace supports about 0.4 s of savings inside the mixer.

[Power samples](../benchmarks/v117-power.csv) show 99.70–99.81% mean GPU activity at 298.82–303.16 W. [Software thermal slowdown](../benchmarks/v117-clock-summary.csv) appeared in 2,128 of 2,143 prefill samples. No power or clock controls changed. [Hardware logs](../benchmarks/v117-hardware.csv) recorded peak device use of 23,478 MiB, at least 66.73 GiB available host RAM and Gen3 ×8 PCIe with peak sampled RX/TX of 11,083,447 / 1,390,039 KiB/s. The minimum free VRAM at reply boundaries was 749.71 / 753.71 MiB fixed and 877.71 MiB on both review arms. The 640 MiB guard remained enabled.

Every review accepted 2,085 of 3,012 proposals, rolled back 615 times and requested 18.774 GB of expert fills and 3.649 GB of KV data. The candidate averaged 20.465 s for verification and 2.701 s for drafting over 2,429 rounds. The [narrow target study](AGENT_ROUNDS.md#v117-narrow-verification-costs) explains the costs at widths one and two. Review yield stayed at 1.857 visible intervals per round compared with 4.191 fixed.

**Decision.** Keep the combined kernel available for prefill experiments. There is no established generation benefit. Both arms missed 300 tok/s on the second fixed seed 17 run. The candidate missed by 2.96 ms of streaming time and the control by 43.56 ms. Keep v105 as the development comparison that cleared the fixed gates, v57 qualified and v4-slim available. Leave near-capacity and unseen tasks reserved for independent evaluation.
