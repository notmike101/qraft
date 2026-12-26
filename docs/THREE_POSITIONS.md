# Three positions, one set of expert weights

[Performance](PERFORMANCE.md) · [Kernel comparison](../tests/triples.cu) · [Screening data](../benchmarks/v38-screen.txt) · [Audit script](../tools/check38.py)

## Where the opportunity came from

A verification batch contains the pending token and any draft proposals. The router picks eight distinct experts per position per layer. If all three positions select the same expert, the previous width-three path reads its gate, up and down matrices for two positions together and then again for the third. Keeping that expert resident already avoids another trip across PCIe. This experiment targets the second read **inside the GPU**.

The [CUDA grouping code in llama.cpp](https://github.com/ggml-org/llama.cpp/blob/525dba5653262812d0a607e9ef1d81a9c74a2fee/ggml/src/ggml-cuda/mmid.cu#L76) and its [multi-token MoE kernels](https://github.com/ggml-org/llama.cpp/blob/525dba5653262812d0a607e9ef1d81a9c74a2fee/ggml/src/ggml-cuda/mmvq.cu#L1148) suggested separating the order of expert work from the order of results. Warpwren uses its existing bitmask for each selected expert. Each set bit represents a route. Consecutive bits supply the three destination slots. No sorting pass, copied code or runtime dependency is involved.

With `--group-three`, the leader evaluates all three activations against each decoded weight. The fourth slot in the warp reduction holds zero. The three real results keep their original FP32 addition order and return to their original positions before weighting. The gate uses Q4_K or Q5_K, the down projection uses Q5_K or Q6_K. All eight routed experts and the shared expert still run for every position. The switch leaves prompt evaluation, sampling, draft selection and the cache replacement policy alone.

## How much work qualifies?

Nsight Systems counted 4,921 kernels over four profiled rounds of a restored 150K prefix. Expert products took 14.175 ms, 27.18% of summed kernel time. GPU kernels overlapped for part of the 65.122 ms capture. The trace used 32,768 proposal rows to leave tracing headroom. The target kept all 248,320 rows.

Nsight Compute sampled three **width-six** Q4 gate launches in the separate block test. These show the mix of compute and bandwidth demanded by this family of kernels. They do not measure the width-three speedup.

| Launch | Duration | DRAM bandwidth | SM throughput | L2 hit rate | Achieved occupancy |
|---|---:|---:|---:|---:|---:|
| 1 | 91.81 µs | 647.32 GB/s | 75.37% | 10.50% | 60.87% |
| 2 | 78.43 µs | 589.70 GB/s | 71.79% | 12.37% | 59.60% |
| 3 | 74.82 µs | 571.83 GB/s | 70.38% | 14.71% | 59.60% |

A separate routing audit used all 65,536 proposal rows. It reproduced the six saved-prefix outputs and their expert and KV requests. We counted one set of packed weight bytes per group using the actual per-layer sizes. Hardware caches, transaction sizes, shared experts and other projections are outside this estimate.

| Archived workload | Width-three rounds | Three-way matches | Logical bytes removed | Fraction of routed weight bytes |
|---|---:|---:|---:|---:|
| 150K fixed generation | 58 / 545 | 4,178 | 8,724,381,696 | 0.871% |
| Four-turn coding investigation, generation | 231 / 2,497 | 16,019 | 33,654,734,848 | 1.257% |
| Same investigation, known follow-up inputs | 0 / 267 | 0 | 0 | 0% |

The investigation uses the [v34 route trace](EXPERT_AGING.md) for accounting only. The fixed prompt saves 9.71% of the original routed weight bytes within width-three rounds. Other widths see no reduction. This sets a narrow limit on the potential end-to-end gain.

## Comparing the kernels

Two processes each restored positions 150,024 and 150,096. At each position we captured the inputs and routed slots from all 40 layers. The test reconstructs the original group descriptors from the physical slots and checks them against the device. Each variant must reproduce every bit of the routed and shared down outputs before timing. CUDA events time three graph replays per sample. Twelve passes alternate forward and reverse variant order. These measurements exclude routing, weight transfers, attention and the rest of generation.

| Process | Offset | Three-way matches | Original median | Three-position median | Median paired time change |
|---|---:|---:|---:|---:|---:|
| A | 24 | 34 | 3.066 ms | 2.967 ms | −3.26% |
| B | 24 | 34 | 3.066 ms | 2.966 ms | −3.30% |
| A | 96 | 119 | 3.071 ms | 2.811 ms | −8.51% |
| B | 96 | 119 | 3.073 ms | 2.813 ms | −8.52% |

All 48 paired measurements favored the dedicated width-three kernel. Padding the fourth activation by repeating the third gave smaller savings. Pairing shared-expert work did not help. At widths four, six and eight, testing for three-member groups inside the existing kernel **increased** median times by 0.83–1.54%. Those widths keep the v37 implementation. Compiled register counts stayed at 64 for both gates and 72 and 96 for Q5_K and Q6_K down respectively.

## Reproducing the checks

Run `python tools/check38.py published` from the repository root with NumPy installed and assertions enabled. It uses the [576 recorded samples](../benchmarks/v38-samples.csv). Each row includes the process, offset, width, count of three-member groups, variant, pass number, number of floats compared and elapsed milliseconds for one graph. At width three, variants 0, 1 and 2 use pairs, padded triples and exact triples. Variants 3–5 repeat those choices with a paired shared expert. At the other widths variant 0 is the control and variant 1 handles both three- and four-position groups.

To repeat the CUDA screen on the original workstation, the block test needs the [model](../benchmarks/README.md#model-files), the calibration files and the local `results/v2-control/log.txt` and `results/prefix-150000.bin` archives. Use new local filenames for new runs. The remaining audit modes read the original local archives.

```powershell
cmake --build build --parallel 2 --target triples blockcost spec150
.\build\triples.exe --tile-norm
.\build\blockcost.exe --group-three-profile
.\build\blockcost.exe --group-three-rollback
```

To compare fresh generation on a new checkout, follow the [fixed 150K instructions](../benchmarks/README.md#fixed-150k-experiment) with the [v37 arguments](../benchmarks/v37-args.json), then repeat with `--group-three` appended. Use a separate label for each process. The PowerShell agent benchmark accepts `-GroupThree` and selects the v37 prerequisites automatically. Omitting the switch preserves the previous behavior.
