# Warp reductions in the v33 verifier

[Main benchmarks](../README.md#benchmarks) · [Earlier performance work](PERFORMANCE.md) · [Sweep results](../benchmarks/v33-reductions.txt)

## Motivation

The v32 Nsight Systems capture spent 8.66 ms in 160 routed gate launches and 5.72 ms in 160 joint projection launches. In both families each lane produces partial sums for several outputs. The baseline reduces each output separately unless the panel fills all 32 lanes. The experiment assigns each finished sum to a different lane. As each XOR step completes, a lane can stop working on half the sums. The order of FP32 additions within each output stays the same.

- `--finish-gate` selects [joint gate and up reductions](../src/dual.cuh) for batched Q4 experts. One half-warp finishes the gates and the other finishes the up projections. A final shuffle brings them together for the activation. The selected kernel increases the loop unroll factor from two to four. Q5 and scalar dispatch are unchanged.
- `--finish-panel` selects [joint Q8 projections](../src/panel.cuh) for DeltaNet widths 2, 3, 4 and 6 and attention widths 3, 4 and 6. Widths 3 and 6 can be split into two power-of-two groups or rounded up with zero accumulator padding. Padding creates no additional positions, token loads or output rows. The full width-eight scatter stays unchanged.

Both switches are off by default. Use them with the [v32 configuration](../benchmarks/v32-args.json). The target, draft model, 65,536 proposal rows, full target vocabulary, sampled seeds and 512 output reserve stay fixed. To try both on the fixed prompt after building `spec150` from the repository root, use PowerShell on an idle GPU.

```powershell
$options = @(Get-Content benchmarks/v32-args.json -Raw | ConvertFrom-Json)
& .\build\spec150.exe @options --finish-panel --finish-gate
```

## Isolated tests

[Gate replay](../tests/gate_tiles.cu) captures the 40 layers at offsets 24 and 96 of a restored 150K prompt. Two processes checked each of 14 arms at widths 2, 3, 4, 6 and 8 before measuring eight alternating passes of three graph replays. Weighting non-scalar times by the recorded v32 width distribution gives the following mean changes. The cache mix uses the frequency of each batch size from the agent session, with the same gate captures. It does not measure that conversation end to end.

| Format | Selected arm | Fixed mix | Cache mix |
|---|---:|---:|---:|
| Q4 | 12 | −1.45% | −2.18% |
| Q5 | 0 | unchanged | unchanged |

The fastest Q5 variant for the fixed mix lost one of the four comparisons. The runtime keeps the original Q5 implementation.

[Joint projection tests](../tests/joint_panel.cu) compare 11 arms using the checkpoint's packed weights, deterministic inputs and four weight copies. Each comparison includes input packing and 32 iterations per timing. The table shows changes in median time versus the v32 dispatch in two separate processes. The selected arms won both comparisons.

| Projection | Width | Arm | First run | Second run |
|---|---:|---:|---:|---:|
| DeltaNet | 2 | 2 | −1.52% | −1.45% |
| DeltaNet | 3 | 2 | −3.22% | −2.90% |
| DeltaNet | 4 | 5 | −3.25% | −3.29% |
| DeltaNet | 6 | 9 | −3.66% | −3.06% |
| Attention | 3 | 10 | −4.01% | −2.91% |
| Attention | 4 | 8 | −6.57% | −7.24% |
| Attention | 6 | 1 | −5.79% | −5.44% |

## Validation

The combined verifier matched 5,959,680 logits at each width of 1, 2, 3, 4, 6 and 8. Restoring the prefix passed 29 cases with 66,181,120 bytes of state and 7,201,280 divergent continuation logits. Forcing 29,966 expert loads produced 89,898 successful plane comparisons.

The optional CMake targets are `reduce_gate`, `finish_panel` and `blockcost`. The panel experiment requires only the GGUF files. The gate replay and block tests also need the original local prefix and continuation fixtures. [The sweep analyzer](../tools/reductions33.py) reads both sets of logs. [The workload audit](../tools/compare33.py) checks the historical campaign archive. Faster isolated products alone do not establish faster visible generation.

## What changed under Nsight

[Systems](../benchmarks/v33-traces.txt) captured four rounds with the same gate launch shapes and a reduced 32,768-row proposal vocabulary for tracing headroom. Each row below sums 160 kernel calls except for the capture span. Overlap means the sums do not directly predict elapsed time.

| Work | v32 flags | Both switches |
|---|---:|---:|
| Routed gate and up projections | 8.459 ms | 8.383 ms |
| Joint Q8 panels | 5.678 ms | 5.410 ms |
| Expert down projections | 5.323 ms | 5.306 ms |
| Capture span | 63.835 ms | 63.412 ms |

Both traces recorded the same explicit copy sizes, including 43,876 bytes host to device and 296,096 bytes device to host. Mapped memory accesses are outside those copy counts. The bank and KV kernels totaled 4.040 and 4.104 ms.

Nsight Compute profiled the width-six DeltaNet panel separately. Duration fell from 42.30 to 40.35 μs and DRAM throughput rose from 70.14% to 73.38% of peak. Both kernels used 64 registers per thread. Achieved occupancy fell from 60.17% to 58.78%.

## Same executable, saved prefix

Each entry below pools six complete replies using 65,536 proposal rows. The reverse order helps show drift. These runs restore a local snapshot and have a different cache allocation from fresh starts.

| Switches | Forward pass, tok/s | Reverse pass, tok/s |
|---|---:|---:|
| Neither | 272.00 | 276.21 |
| Panel only | 275.83 | 277.16 |
| Both | 278.06 | 277.85 |

The combined version was fastest in each pass, with a smaller margin on the reverse pass. Every pass took 545 rounds, accepted 1,586 of 1,867 proposals, and requested 890 expert fills and 94,321 KV pages.

## Fresh starts

The [recorded arguments](../benchmarks/v33-args.json) enable both switches. Across two processes and twelve replies the rate was 270.11 tok/s. The two runs separately reached 270.81 and 269.42 tok/s. Both matched v32 on output IDs, rendered bytes, verification widths, acceptance, cache fills and stop conditions. Each process requested 934 expert fills and 94,321 KV pages.

A restart with the archived v32 settings reached 270.19 tok/s on one set of six replies. An earlier control omitted the loan, static Q8, prompt expert and wide sweep flags and is excluded. There is no clear generation advantage over the matched restart. The [phase breakdown](../benchmarks/v33-cost.txt) leaves a gap of about 1.67 ms per round at the current acceptance rate.

## Scheduling and gaps between kernels

An [offline diagnostic](../tools/headroom35.py) combined the per-width mean times from both v33 processes with an older v24 capture of draft matches at every position. It repeated the calculation for the growing agent session with that session's own timings. The sweep kept the existing confidence formula and varied the marginal rate from 150 through 325 in steps of 25. Updating costs and using a rate of 200 reduced modeled time by 0.49% on the fixed task but increased modeled time by 0.32% on the agent session. No tested setting reduced time on both. The runtime retains the existing schedule.

The [diagnostic output](../benchmarks/v35-prices.txt) also reports an intentionally unattainable calculation that chooses each batch width knowing future matches. It bounds scheduling opportunities under constant mean costs. The optional draft discount subtracts an average draft cost per round. These simulations use older proposals and omit differences in transfer timing between batches. None of the simulated rates count as benchmarks.

The final two lines revisit the v33 Nsight Systems captures. Within the 63.412 ms combined capture, 12.175 ms had no recorded kernel, explicit copy or memset. Of those gaps, 9.242 ms coincided with CUDA Graph launch calls on the host. The corresponding control figures were 12.241 and 9.001 ms. Graph tracing itself can affect launch time. Establishing the cost in normal inference would require a measurement without node tracing. Neither the model nor the engine uses stored future matches.
