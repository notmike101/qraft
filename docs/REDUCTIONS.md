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
