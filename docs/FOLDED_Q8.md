# Folding two Q8 projections during prefill

## Hypothesis

When the K dimension is short, a warp spends a larger fraction of the product on the final reduction. Flipping a few activation positions during the existing pack lets the warp add directly from the corresponding register in a partner lane. The cost moves into a small pack kernel that runs once per input. The larger projection reuses that work for every output stripe. The test is whether this saves time over a complete opening including pack, transfer and teardown.

The [isolated screen](../benchmarks/README.md#v77-q8-reduction-checkpoint) found opposite effects for different shapes. Use three bits on the 256 to 8,192 residual expansion and two on the 512 to 2,048 shared down projection. Leave the 2,048 to 12,288 DeltaNet input on its original algorithm. Folding three bits there cost 1.66% at 256 positions.

## Arithmetic and scope

[Input packing](../src/folded_prompt.cuh) changes which logical output a register holds in each lane. The first three or two XOR stages pair corresponding values without a select. Subsequent stages use the usual scatter. Every output retains its original K lanes, products, XOR addition order (16, 8, 4, 2, 1) and bias behavior. The residual input still has a 260-float stride with four live injection values. The path borrows the same scratch storage. It adds no persistent allocation and does not change decode, routing or target sampling.

The [lane ownership test](../tools/fold77.py) checks all 32 lanes, output identities and contributing lane sets at each step. The probe compared every output byte and checked guard regions. In the full review the [route and draw hashes](../benchmarks/v78-checks.csv) matched [v76](../benchmarks/v76-checks.csv). That covers 192,574 × 40 × 8 expert indices and the [sampling audit](../benchmarks/v78-audit.csv) across 4,515 visible tokens. The [trace check](../tools/session78.py) verifies the launch counts and packed rows separately for each sweep and all 2,429 target rounds.

## What the profilers saw

[Nsight Compute](../benchmarks/v78-compute.csv) sampled the v77 probe at 256 positions on SM 86. These are executed warp instructions per launch. The shared down result here describes the small dispatch. Most shared down calls in the session process 1,536 positions.

| Projection | Product instructions before → after | Pack instructions before → after | Registers per product thread | Global load sectors in pack |
| --- | ---: | ---: | ---: | ---: |
| Residual up | 47,906,816 → 43,974,656 | 10,240 → 23,552 | 128 → 128 | 8,212 → 16,262 |
| Shared down | 22,241,280 → 21,381,120 | 19,456 → 47,104 | 167 → 162 | 16,384 → 16,384 |

The product load and store sector counts held steady. None of these launches reported local load sectors. Packing the strided residual almost doubled its global load sectors, which limits the savings.

The [machine code comparison](../benchmarks/v78-instructions.csv) found that all four new kernels matched the probe and 478 of 480 original entry points matched v76. Extracting the common product loop changed the compiled 2,048 and 4,096 input kernels. Both still have 2,704 instruction slots, with five fewer MOVs, three more CS2Rs and two more NOPs plus different register allocation and scheduling. Both arms of the unprofiled comparison therefore use the same v78 executable.

| Nsight Systems, three full sweeps | v76 archive | v78 folded |
| --- | ---: | ---: |
| Residual up including pack, 60,080 calls each | 8.348 s | 7.738 s |
| Shared down including pack, 6,290 calls each | 1.880 s | 1.772 s |
| Both products and packs, summed | 10.228 s | 9.509 s |
| Exclusive Q8 products, all shapes | 71.851 s | 70.542 s |
| Exclusive routed work including lists | 47.641 s | 47.555 s |
| Host to device copy time outside kernels | 1.005 s | 1.003 s |
| Sweep wall time | 164.265 s | 162.801 s |

The [product sums](../benchmarks/v78-products.csv) include the main sweeps over 751 full chunks. The [disjoint timeline](../benchmarks/v78-timeline.csv) counts concurrent kernels separately and puts packing in other work. Do not add these overlapping measures. Both traces contain 22.338 GB of explicit host to device copies. The targeted products and packs used 0.718 s less GPU time across the two captures. Other kernels, clocks and builds also differ. The trace comparison cannot assign the full sweep difference to folding.

## Independent starts

[All 40 replies](../benchmarks/v78-trials.csv) · [Process order](../benchmarks/v78-attempts.csv) · [Clock samples](../benchmarks/v78-power.csv) · [Memory and PCIe](../benchmarks/v78-hardware.csv) · [Replay](../benchmarks/README.md#v78-folded-q8)

Both arms use the v76 three-sweep schedule. The only changed flag is `--fold-q8`. Each row starts from an empty cache with the original checkpoint. TTFT is request time, while wall time includes startup, model loading and all turns. Rates pool first-to-last visible intervals. The follow-up column also includes the waits for turns two through four.

| Workload in run order | Fold | Load s | Tokenize ms | Prefill s | Cold TTFT s | Process s | Visible tok/s | Follow-up tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Review | On | 7.740 | 116.645 | 163.715 | 165.138 | 206.163 | 193.541 | 149.690 |
| Review | Off | 7.437 | 104.002 | 166.115 | 167.542 | 207.934 | 193.189 | 149.669 |
| Fixed | Off | 9.366 | 27.598 | 126.711 | 128.025 | 148.058 | 317.215 | — |
| Fixed | On | 9.443 | 25.669 | 125.941 | 127.252 | 147.525 | 316.941 | — |
| Fixed | On | 9.431 | 25.108 | 125.988 | 127.306 | 147.500 | 315.712 | — |
| Fixed | Off | 8.990 | 25.269 | 126.596 | 127.906 | 147.503 | 317.432 | — |
| Review | Off | 7.506 | 103.672 | 166.667 | 168.101 | 208.741 | 193.231 | 149.465 |
| Review | On | 7.494 | 98.305 | 166.767 | 168.196 | 208.668 | 193.126 | 149.466 |

At 150K, prefill saved 0.770 and 0.608 s. Mean process time saved only 0.268 s because loading varied. The second pair differed by just 2 ms of total wall time. Fixed generation fell from 317.323 to 316.325 tok/s pooled. All 12 folded streams cleared 300 with minimum 300.491 and median 313.962. The slowest 64-interval window was 223.134 tok/s.

Review prefill averaged 166.391 s off and 165.241 s on. In the first pair it saved 2.400 s at 1.33% higher SM clocks. In reverse order it cost 0.099 s at 0.72% lower clocks. Full process time saved 1.771 and 0.073 s. The GPU reported software thermal slowdown in 2,232 of 2,245 prefill samples. Mean utilization exceeded 99.7% in every sampled prefill window. Leave thermal protections intact. The minimum reply headroom was 671.125 MiB fixed and 799.125 MiB on the review, above the 640 MiB guard. Sampled link state under prefill was PCIe Gen3 ×8.

Review replies pooled 193.333 tok/s with folding against 193.210 without. Follow-ups including waits were 149.578 versus 149.567. Median and worst folded follow-up TTFT were 1.726 and 1.741 s. Both schedules used 2,429 rounds, accepted 2,085 of 3,012 proposals and rolled back 615 times per review. They requested the same 18.774 GB of expert and 3.649 GB of KV transfers. These are logical requests. The [device samples](../benchmarks/v78-hardware.csv) report link rates separately.

**Decision.** Keep the option for comparison. The fixed prefill reduction repeated, but the review result changed sign, generation showed no material gain and the combined targets remain open. The output checks establish parity with the recorded tasks. Independent near-capacity and unseen tasks remain reserved for a stronger candidate. Keep v57 qualified and preserve v4-slim.
