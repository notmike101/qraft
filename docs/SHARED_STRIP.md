# Shared expert projections in eight-chunk prefill

[Strip implementation](../tests/shared_strip.cuh) · [Timings](../benchmarks/v190-strip.csv) · [Paired medians](../benchmarks/v190-summary.csv) · [Compute](../benchmarks/v190-compute.csv) · [Instructions](../benchmarks/v190-instructions.csv) · [Historical review traces](../benchmarks/v190-review.csv)

## Opportunity

The [v179 shape totals](../benchmarks/v179-products.csv) include the first two layers and smaller batches. To price the change, filter the original Systems traces by demangled signature and grid. Each review has 3,534 eight-chunk windows. The two shared gate and up products run 7,068 times. Each other stage runs once per window. The [audit](../tools/wall190.py) partitions the three sweeps into intervals with one kernel, multiple kernels or no kernel. It counts concurrent copies and clears separately.

| Stage | v147 summed seconds | v147 alone | v179 summed seconds | v179 alone |
| --- | ---: | ---: | ---: | ---: |
| Scalar gate | 0.078 | 0.076 | 0.078 | 0.076 |
| Input pack | 0.131 | 0.129 | 0.131 | 0.128 |
| Gate and up | 3.170 | 3.125 | 3.218 | 3.170 |
| SwiGLU | 0.051 | 0.050 | 0.050 | 0.049 |
| Down input pack | 0.027 | 0.026 | 0.026 | 0.025 |
| Down | 1.740 | 1.716 | 1.767 | 1.740 |
| Weighted sum | 0.682 | 0.672 | 0.683 | 0.672 |
| **Total** | **5.879** | **5.794** | **5.952** | **5.861** |

Of the summed time above, 0.082 s in v147 and 0.088 s in v179 occurred as the sole kernel alongside a copy or clear. The activation and down pack together occupy less than 0.08 s. Fusing just those operations has limited potential.

## v190 replay

The control follows the [engine](../src/engine.cuh) after the frozen router selections. It reconstructs the expert lists, stages all eight assignments, runs routed gate, up and down including the tails, scatters the results by rank and executes the shared expert before combining the branches. All operations run on the same stream. The shared gate occupies the end of the routed buffer, the packed input becomes the final output and shared down overwrites the up buffer. The same scratch limits apply to all arms.

1. The first candidate uses one four-stage permuted input pack for both shared projections. It uses the v179 signed second-byte conversion and reduction. The shared down projection stays on the original Q8 path.
2. The second candidate additionally computes SwiGLU while packing down inputs. This removes one launch and an intermediate write and read. The packed FP32 values must match the original two launches.

Use actual model weights, five frozen strips of 6,144 positions, eight layers, two independent input seeds (190 and 191), and six additional untimed skew and capacity cases per layer and seed. The input activations and positive normalized router coefficients are synthetic. The scalar gate uses the real tensor. Every timed observation averages three full strips. Twelve observations cover all six execution orders twice. Each of 80 cells compares medians for a single process, layer and offset. Each order subset uses six observations per arm. The 2,880 unprofiled observations and 288 untimed checks are preserved. The CPU also compares the scalar gate, both shared projection buffers, packed activation, shared result and final output, in addition to all 100,663,296 ranked FP32 outputs per strip. The 19 routed and seven shared control instruction fingerprints match v147. Both reused candidate kernels match v179.

| Variant | Q4_K routed median | Q5_K routed median | Overall median (range) | Faster cells | Same cell faster in both runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Signed gate and up | −0.129% | −0.115% | −0.123% (−1.848 to +0.722%) | 67/80 | 29/40 |
| Plus fused SwiGLU and pack | −0.195% | −0.189% | **−0.192%** (−1.912 to +0.502%) | 72/80 | 32/40 |

With the control first and last respectively, median changes were −0.118% and −0.126% for the first candidate and −0.183% and −0.191% for the second. The latter won 37/40 and 35/40 cells by process. Applying the mean difference of the 40 matched strip medians per process to 3,534 windows divided by three yields 0.101 and 0.125 s of potential review savings. This assumes the sampled layers and offsets represent the full workload. The replay excludes router computation, inter-layer state, graph capture, transfers and concurrent work from other streams. The calculation cannot establish a request-level gain.

## Counter checks and decision

Compute traced all 354 launches at offset 130,816 in layers 2 and 25. Across three windows the gate and up kernels executed 959.447 million warp instructions for the control and 939.885 million for each signed variant. Each used 167 registers and had zero local load or store sectors. For activation and down packing, fusion reduced global load sectors from 1,179,648 to 786,432 and global store sectors from 786,432 to 393,216. The counters describe requests to the cache hierarchy and do not measure PCIe bytes.

| Shared stage summed time over three profiled windows | Control | Signed only | Signed and fused |
| --- | ---: | ---: | ---: |
| Layer 2, routed Q4_K | 4.154 ms | 4.108 ms | 4.092 ms |
| Layer 25, routed Q5_K | 4.127 ms | 4.125 ms | 4.133 ms |

Fusion cut activation and packing from 67.1 to 42.3 µs in layer 2 and from 66.3 to 42.3 µs in layer 25. The full shared stage regressed slightly in the layer 25 capture. Both Compute Sanitizer checks reported zero memory errors. The repeated unprofiled results support keeping the fused variant for a combined test. They do not justify changing eight-chunk dispatch or making a release. Keep the original shared down projection, launch order, precision and storage.
