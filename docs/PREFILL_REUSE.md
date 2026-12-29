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

Both [route and draw checksums](../benchmarks/v192-checks.csv) match [v147](../benchmarks/v147-checks.csv). That covers 61,623,680 bytes of routing records and 879,547 bytes of draw audit data. The [turns](../benchmarks/v192-profile-turns.csv) retained all 4,515 visible tokens, all four stop decisions, 2,429 verification rounds, 3,012 proposals, 2,085 acceptances and 648 rollbacks. The lowest free memory recorded at reply boundaries was 780.76 MiB. All [verification widths and graph node counts](../benchmarks/v192-targets.csv) matched. The differing Q6 fallback had [zero launches](../benchmarks/v192-fallback.csv) among 4,086,417 reference kernels and 4,085,136 candidate kernels.

The [dispatch audit](../tools/session192.py) reconstructs the exact difference in kernel counts by name, grid and block size within each sweep. The 751 first projections added three nodes each and 3,534 eight-chunk windows removed one each. The mixer changed kernel implementations without changing node count. That accounts for all 1,281 fewer launches. The [product counts](../benchmarks/v192-products.csv) are logical output work. A full layer-zero grid still launches, with surplus tiles exiting early. Do not use logical product counts to infer executed FLOPs.

| Region | v147 summed s | v192 summed s | v147 sole kernel without copies s | v192 sole kernel without copies s | Difference in sole time s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Layer-zero pack and projection including all matching and scatter work | 0.9081 | 0.4166 | 0.8699 | 0.3963 | −0.4737 |
| Both residual mixers including normalization or injection | 18.4373 | 18.2243 | 18.0848 | 17.8765 | −0.2083 |
| Complete eight-chunk shared stages including scalar, down and weighted sum | 5.8793 | 5.8989 | 5.7943 | 5.8101 | +0.0158 |

The [region breakdown](../benchmarks/v192-impact.csv) shows that direct placement retained most of its isolated gain. Shared fusion failed to improve the complete shared stage in this trace. Across all three regions the summed reduction was 0.685 s and the sole-kernel reduction without copies was 0.666 s. Sole-kernel time excludes intervals with any other active kernel or copy. It measures exposure. Causal savings require matched requests.

The [complete sweep intervals](../benchmarks/v192-sweeps.csv) increased from 148.526 to 150.124 s. The [timeline](../benchmarks/v192-timeline.csv) shows about 0.75 s more time in gate and down with no concurrent kernels, including their overlapping copies. Both runs transferred 22.338 GB host to device and 185.266 GB device to device in these intervals. Host-to-device time outside kernels changed from 1.014 to 1.017 s. The full sweep delta exceeds the regional gain and has the opposite sign. This comparison excludes load, tokenization, unswept tail work and generation.

## Next decision

Run the eight independent unprofiled starts in [the frozen order](../tools/trials192.py). Hold v147 as development control and v57 as the qualified fallback. No promotion or release based on profiler comparisons.
