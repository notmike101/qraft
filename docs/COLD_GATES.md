# Overlapping expert fills with resident gate products

[Overview](../README.md) · [Performance](PERFORMANCE.md) · [Benchmark guide](../benchmarks/README.md)

The [v43 timeline](EXPERT_PANELS.md#nsight-systems-and-pcie-overlap) showed that gate and up transfers ran before all the gate products, even if just one expert needed a transfer. v44 tests whether running the resident part earlier reduces the wait. The model, packing, eight routed experts, shared expert, eviction policy, precision and sampler stay fixed.

## Who owns each output

[Bank lookup](../src/residency.cuh) marks misses before it changes the physical slot assignments. Each active expert is protected throughout the batch. The existing peer table identifies up to four routes for a single expert. Two more arrays in the existing activation scratch space hold a resident-only view and the leaders for the missing experts. An expert selected by five to eight positions needs two leaders. The complete table remains available to the down projection.

The [main stream](../src/engine.cuh) computes shared and resident gates. A [second stream](../src/cold_gate.cuh) fills all three planes of each missing expert and produces its gate outputs. The two streams write disjoint rows of the intermediate buffer. Both finish before the down projection reads the result. The proposed schedules use the existing CUDA events and apply to widths 2, 3, 4, 6 and 8. Scalar generation and prompt sweeps keep their prior paths.

| Schedule | On the main stream | On the second stream |
|---|---|---|
| v43 control | Load gate and up, then compute every gate | Copy down weights |
| `--cold-gate` | Compute resident and shared gates | Copy down weights and stage four gate and up rows per thread block in shared memory. Use the incoming rows immediately and also store them in the cache. |
| `--cold-separate` | Compute resident and shared gates | Copy gate and up weights first, then compute the missing gates while loading down weights. |

## Saved 150K comparison

Six standalone processes used the same executable with 65,536 draft rows and 248,320 target rows. Each restored the 150,000-token checkpoint and produced six replies with the same seeds and 512 output positions. The order was control, fused, separate, separate, fused, control.

| Schedule | First pass tok/s | Reverse pass tok/s | Pooled tok/s | Verification time change across both runs |
|---|---:|---:|---:|---:|
| Control | 290.82 | 291.52 | 291.17 | — |
| Fused | 290.05 | 290.42 | 290.23 | +44.71 ms |
| Separate | 291.87 | 292.74 | 292.30 | −49.76 ms |

The [separate schedule](../benchmarks/v44-streams.csv) improved throughput by 0.39% over control and reduced [verification time](../benchmarks/v44-widths.csv) at every affected width. Each process used 545 rounds, proposed 1,867 tokens, accepted 1,586 and had 890 expert misses. The [audit](../benchmarks/v44-saved.txt) checked input, generated IDs, rendered output, EOS, rollback counts, expert and KV requests. Two orders provide limited evidence for a small difference. These numbers exclude fresh prompt evaluation.

## Where transfers matter

The [replay](../tools/demand44.py) counted the number of missing experts in each layer of each verification batch. It used the existing v38 and v34 route archives and the live v43 cache policy. The [recorded counts](../benchmarks/v44-demand.csv) match the v43 per-part miss counts and requested bytes as well as verification rounds by width. Each row below excludes scalar calls. Known input includes the additional text and tool responses between answers.

| Batched layer calls | All resident | One miss | Multiple misses | Requested expert weights |
|---|---:|---:|---:|---:|
| Fixed, six replies | 16,777 | 701 | 82 | 1.838 GB |
| Agent, four replies | 49,054 | 3,899 | 567 | 10.620 GB |
| Agent, known input | 6,818 | 2,617 | 1,165 | 11.534 GB |

At 150K, 95.5% of batched calls needed no transfer. The usual path benefits from moving the empty gate copy off the main stream. On a miss, the control can already hide much of the gate computation behind the down transfer. The new schedule cannot reduce the number of bytes crossing the link.

### Controlled miss counts

The [synthetic CUDA test](../tests/cold_gate.cu) constructs packed Q4_K and Q5_K gate planes and distinct down bytes in pinned host memory. It poisons the replacement slots before checking each arm. It compares every gate output including shared values and untouched padding, then compares every byte of each missing expert's gate, up and down planes. An extra width-eight case replaces all 64 unprotected slots. Repeated routes exercise both leaders for one missing expert.

Each timing includes the directory reset, selection, lookup, all fills, gate products and stream join. Both trials ran eight passes per configuration in alternating order, with six CUDA graph replays per sample. Representative medians from the [full screen](../benchmarks/v44-gate.csv) pool the four paired medians across trial and format in microseconds.

| Width | Missing experts | Control | Fused | Separate |
|---:|---:|---:|---:|---:|
| 2 | 0 | 39.45 | 38.10 | 38.68 |
| 2 | 1 | 336.81 | 335.00 | 337.68 |
| 4 | 0 | 59.94 | 59.79 | 59.16 |
| 4 | 1 | 338.68 | 337.06 | 338.90 |
| 8 | 0 | 103.44 | 104.43 | 102.81 |
| 8 | 1 | 337.44 | 334.62 | 337.73 |
| 8 | 8 | 2,623.17 | 2,617.71 | 2,618.15 |

The separate schedule won all 20 comparisons at zero misses. Its advantage largely disappeared once transfers started. Q4_K uses a 720,896-byte down plane here. The live model also has Q4_K gates with larger down planes. These controlled runs isolate the schedules and do not reproduce the entire workload.

## Nsight Systems and Compute

[Three Nsight Systems captures](../benchmarks/v44-traces.txt) used the same executable as the saved-prefix test. They forced width eight for four rounds. Node tracing used 32,768 draft rows for memory headroom and all 248,320 target rows. The [analysis](../tools/cold_trace.py) checks the recorded binary hash, command, flags and 160 occurrences of each main stage.

| Summed time, 160 layers | Control | Fused | Separate |
|---|---:|---:|---:|
| Fill kernels, including any missing gate computation | 2.665 ms | 2.511 ms | 3.395 ms |
| Concurrent with main gate | 0.784 ms | 2.278 ms | 1.412 ms |
| Main gate | 14.227 ms | 16.110 ms | 14.063 ms |
| Start of lookup to start of down projection | 17.036 ms | 17.288 ms | 16.991 ms |
| Entire capture span | 78.049 ms | 79.951 ms | 79.093 ms |

The fused path achieved the greatest overlap. Its main gate took 1.88 ms longer than the control, erasing the benefit. The separate schedule saved 0.045 ms between lookup and down projection in this capture. Both full trace spans increased. The small unprofiled difference is the more relevant measure for generation.

[Nsight Compute](../benchmarks/v44-counters.txt) inspected one width-eight Q4_K miss. The original gate and up copy took 196.45 µs. The fused kernel took 317.12 µs for three copies and the missing gate. After the separate gate and up copy, the kernel handling the down transfer and missing gate took 117.09 µs. These launches do different work. Both new kernels used 80 registers per thread, with zero reported spill requests.

## Integrated correctness

Both schedules matched 5,959,680 logits at each of widths 1, 2, 3, 4, 6 and 8. For each schedule 29 rollback cases matched 66,181,120 bytes of recurrent state and 7,201,280 logits from divergent continuations. The checks also forced 29,966 expert loads and compared all 89,898 weight planes.

## Reproducing the checks

```powershell
python tools/check44.py
python tools/check44.py screen
python tools/demand44.py
```

These commands use published data. For the synthetic CUDA check and counters, build from the [documented toolchain](../README.md) and use an idle GPU.

```powershell
cmake --build build --parallel 2 --target cold_gate blockcost spec150
.\build\cold_gate.exe
$sections = '--section','SpeedOfLight','--section','LaunchStats','--section','Occupancy','--section','WarpStateStats','--section','MemoryWorkloadAnalysis'
foreach ($mode in 0,1,2) {
    $name = if ($mode -eq 0) { 'copyPlanes' } else { 'coldGate' }
    ncu.bat --profile-from-start off --kernel-name-base function --kernel-name $name --launch-count 1 @sections --export "cold-$mode" .\build\cold_gate.exe $mode
}
```

The block tests require local weights and a 150K checkpoint. Run each of `--cold-gate-profile`, `--cold-gate-rollback`, `--cold-separate-profile` and `--cold-separate-rollback` on `blockcost.exe`. Use the [v43 flags](../benchmarks/v43-args.json) on `spec150.exe` and append one scheduling flag for fresh runs. Omitting both switches restores the previous schedule. The ordinary CLI and v4-slim remain unchanged.

The following commands require the archived saved-prefix runs and unused trace labels. The demand export additionally requires the historical route files and NumPy.

```powershell
foreach ($arm in 'ref','fuse','split') {
    .\tools\profile19.ps1 -Arm "v44-$arm" -Label "v44-${arm}32" -WidthEight
}
python tools/cold_trace.py
python tools/demand44.py export
```
