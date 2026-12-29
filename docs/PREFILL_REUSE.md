# Combining three exact prefill changes

[Benchmark commands](../benchmarks/README.md#v192-combined-prefill) · [Dispatch](../src/engine.cuh) · [CUDA implementation](../src/reuse_prefill.cu) · [Instruction audit](../tools/isa192.py)

## Hypothesis

The [graph mixer](FOLDED_MIXER.md#v189-residual-mixer-graph-replay), [shared expert](SHARED_STRIP.md) and [layer-zero](FIRST_ROWS.md) probes priced about 0.85 s of potential savings on a 192,574-token review. Earlier fresh reviews varied by 4.74 s even on the same configuration. The integration test asks whether the changed regions get cheaper in a complete trace and whether **both** workloads improve on unprofiled requests in **both** launch orders.

## Implementation

Only the `spec150` benchmark builds the extra CUDA module. The `--reuse-prefill` flag requires the injected mixer, eight-chunk expert windows and ordinary zipped Q8. It rejects the conflicting signed, paired and ten-chunk modes. The comparison uses the same executable without that flag for v147. The model, weight precision, sampler, verifier, journal and memory floors stay unchanged.

* During sweeps the two residual mixers keep the ordinary normalization or injection step. The signed down and adjacent-pair up kernels use the existing normalized, low and routed buffers. Injection reads all four gains before down replaces that record.
* In a full 256-position chunk at layer zero only, match every bit of all 2,048 input values before sharing a row. Use the dead mixer panel in the routed workspace for the index and packed inputs. Write direct to representative positions, restore duplicates, and evaluate the remaining operations at every position. No state, indices or matches cross chunks. The all-unique cost from v191 remains a risk. The graph uses a fixed grid without CPU inspection or prompt-specific exceptions.
* In the eight-chunk shared expert, pack one input panel for signed gate and up. The activation writes directly into the down panel once both products have finished. Retain the original shared down projection, weighted result, routing, all six-chunk remainders and single-chunk shared dispatch.

## Compiler control

Adding the kernels to the engine translation unit changed the generated SM86 instructions of 43 existing kernels. The initial [comparison](../benchmarks/v192-compile.csv) includes each affected symbol, the v179 fingerprint, the rebuild of unmodified `e7cb37a` and the first candidate. All 43 rebuilt controls reproduced v179. The initial candidate changed instruction counts in 37 cases. Its first attention specialization grew from 2,720 to 2,984 instructions. No timing trial used this build.

Moving the eight new entry points to their own CUDA translation unit restored 42 of the 43 fingerprints. The [final executable](../benchmarks/v192-instructions.csv) has 568 unchanged kernels, eight matches to v189–191 and one Q6 fallback with the same instruction count but different scheduling. The audit pins its exact symbol and fingerprint and checks the full Nsight traces for calls using mangled names. The short name `matrixExpert` includes other, frequently used specializations.

## Nsight Systems on the full review

The reference is the archived v147 Systems run. The candidate is one fresh v192 capture at node granularity on the same machine. These runs were recorded in separate sessions with no matching of instantaneous clock or temperature. They locate work and check dispatch. Use independent, unprofiled runs from the same executable for the performance decision.

Both [route and draw checksums](../benchmarks/v192-checks.csv) match [v147](../benchmarks/v147-checks.csv). That covers 61,623,680 bytes of routing records and 879,547 bytes of draw audit data. The [turns](../benchmarks/v192-profile-turns.csv) retained all 4,515 visible tokens, all four stop decisions, 2,429 verification rounds, 3,012 proposals, 2,085 acceptances and 615 rollbacks. The lowest free memory recorded at reply boundaries was 780.76 MiB. All [verification widths and graph node counts](../benchmarks/v192-targets.csv) matched. The differing Q6 fallback had [zero launches](../benchmarks/v192-fallback.csv) among 4,086,417 reference kernels and 4,085,136 candidate kernels.

The [dispatch audit](../tools/session192.py) reconstructs the exact difference in kernel counts by name, grid and block size within each sweep. The 751 first projections added three nodes each and 3,534 eight-chunk windows removed one each. The mixer changed kernel implementations without changing node count. That accounts for all 1,281 fewer launches. The [product counts](../benchmarks/v192-products.csv) are logical output work. A full layer-zero grid still launches, with surplus tiles exiting early. Do not use logical product counts to infer executed FLOPs.

| Region | v147 summed s | v192 summed s | v147 sole kernel without copies s | v192 sole kernel without copies s | Difference in sole time s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Layer-zero pack and projection including all matching and scatter work | 0.9081 | 0.4166 | 0.8699 | 0.3963 | −0.4737 |
| Both residual mixers including normalization or injection | 18.4373 | 18.2243 | 18.0848 | 17.8765 | −0.2083 |
| Complete eight-chunk shared stages including scalar, down and weighted sum | 5.8793 | 5.8989 | 5.7943 | 5.8101 | +0.0158 |

The [region breakdown](../benchmarks/v192-impact.csv) shows that direct placement retained most of its isolated gain. Shared fusion failed to improve the complete shared stage in this trace. Across all three regions the summed reduction was 0.685 s and the sole-kernel reduction without copies was 0.666 s. Sole-kernel time excludes intervals with any other active kernel or copy. It measures exposure. Causal savings require matched requests.

The [complete sweep intervals](../benchmarks/v192-sweeps.csv) increased from 148.526 to 150.124 s. The [timeline](../benchmarks/v192-timeline.csv) shows about 0.75 s more time in gate and down with no concurrent kernels, including their overlapping copies. Both runs transferred 22.338 GB host to device and 185.266 GB device to device in these intervals. Host-to-device time outside kernels changed from 1.014 to 1.017 s. The full sweep delta exceeds the regional gain and has the opposite sign. This comparison excludes load, tokenization, unswept tail work and generation.

## Matched requests

The [eight fresh processes](../benchmarks/v192-attempts.csv) used the same split executable. Both arms read every input from empty state. Fixed processes each generated six replies and review processes each replayed all four turns. The second pair reversed each order. All starts passed the [reference checks](../tools/trials192.py). Missing private review scoring fixtures before step 1 and a missing 150K identity manifest before step 3 stopped those preflights before inference. We restored the original files and retained both failure logs locally. No measured starts were excluded.

| Workload | First arm | v147 prefill s | v192 prefill s | Prefill saved s | Cold TTFT saved s | Process saved s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 150K | v147 | 116.0879 | 115.8555 | +0.2324 | +0.2367 | −0.0434 |
| 150K | v192 | 116.8862 | 115.9440 | +0.9422 | +0.9453 | +0.7676 |
| 192,574 | v192 | 153.6129 | 151.7458 | +1.8671 | +1.8718 | +2.0025 |
| 192,574 | v147 | 154.6106 | 155.6358 | −1.0252 | −1.0122 | −1.2199 |

Each row below pools two independent starts. Timing columns are arithmetic means. Cold TTFT starts with the request and excludes model load. Process time includes startup, all turns and exit. Streaming uses total first-to-last intervals divided by their total duration. See [all 40 replies](../benchmarks/v192-trials.csv) and [the analysis](../tools/request_pairs.py).

| Case | Load s | Tokenize ms | Prefill s | Cold TTFT s | Warm TTFT ms | Process s | Pooled tok/s | Slowest tok/s | Min free MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 150K v147 | 9.128 | 24.60 | 116.487 | 117.795 | 10.54 | 137.535 | 317.776 | 301.179 | 703.90 |
| 150K v192 | 9.149 | 25.05 | 115.900 | 117.204 | 10.54 | 137.173 | 317.031 | 300.592 | 703.90 |
| Review v147 | 7.523 | 103.33 | 154.112 | 155.535 | 1662.04 | 196.076 | 193.097 | 181.880 | 827.90 |
| Review v192 | 7.641 | 113.61 | 153.691 | 155.105 | 1666.01 | 195.684 | 193.057 | 181.592 | 827.90 |

Both arms cleared the 316 pooled and 300 individual fixed gates, with all 12 replies per arm counted. Each review retained 4,515 visible tokens, 2,429 rounds, 615 rollbacks and 69.22% proposal acceptance. The fixed process committed 4.19 visible intervals per round versus 1.86 for review. The [verification timings](../benchmarks/v192-rounds.csv) averaged 20.522 and 20.526 s per review, including about 13.32 s at widths one and two. Follow-ups including first-token waits fell from 149.546 to 149.371 tok/s. In both arms the engine reported 18,773,786,624 expert bytes and 3,649,323,008 KV bytes per review. These counters cover different work from the sweep-only PCIe trace.

[Prefill telemetry](../benchmarks/v192-clock-summary.csv) shows 100% median GPU utilization on all eight starts. The software thermal limit was active in 290/294, 296/298, 295/300 and 300/302 review samples in launch order. In the slower v192 review, the [mean SM clock](../benchmarks/v192-power.csv) was 1,304 versus 1,325 MHz in its control. The clock difference could mask a small gain. These are observations under normal clock control. Keep the actual times. Across 12 historical and current v147 starts per workload, sample standard deviations were 0.698 s fixed and 1.115 s review.

**Decision.** Keep `--reuse-prefill` opt-in. Mean prefill savings of 0.587 and 0.421 s do not establish repeatable request savings. The first fixed process regressed through exit and the reverse review regressed on both prefill and wall time. Neither generation workload improved in aggregate. Keep v147 as the experimental control and v57 qualified. No release or transfer qualification.

## v193 compiler exposure

Could the 43 changed kernels explain a large prefill opportunity? The [audit](../tools/drift193.py) joined full mangled symbols from the rejected build comparison to both existing Systems traces. It matched three sweep intervals and 2,429 verification intervals per trace by duration, sorted by start. The [table](../benchmarks/v193-exposure.csv) includes unused symbols and all calls outside those intervals. Each trace had 89,458 calls to nine of the 43 symbols. Only one specialization of `indexPanel` ran in the sweeps. Its 7,510 calls summed to 5.218 and 5.289 s. The other 34 symbols never ran anywhere in either session. Verification covered 72,340 calls across the affected symbols, summing to 1.990 and 1.991 s.

Neither trace executed the rejected build. These totals describe the scope for change, include overlap and cannot establish a speedup. Even a 10% reduction in that index kernel would be about 0.52 s before overlap. Keep module isolation. Prioritize the larger Q8 and routed down projections over changing compiler settings across the engine.
