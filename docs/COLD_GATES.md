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

## Two fresh starts at 150K

Two independent unprofiled processes ran the [v44 options](../benchmarks/v44-args.json) with `--cold-separate`. Each evaluated all 150,000 prompt tokens and reserved 512 output positions. The first reply used seed 16 and five more replies restored the prompt for seeds 17–21. The target sampled the full vocabulary. The [stream table](../benchmarks/coding150k.csv) uses first-to-last visible token intervals.

| Seed | v43 pooled tok/s | Start A | Start B | v44 pooled | Mean ms/round | Budget at 300 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 261.84 | 264.28 | 261.50 | 262.88 | 14.274 | 12.508 |
| 17 | 272.40 | 272.51 | 271.95 | 272.23 | 12.738 | 11.559 |
| 18 | 300.20 | 301.81 | 301.72 | 301.76 | 13.894 | 13.976 |
| 19 | 288.54 | 290.93 | 290.29 | 290.61 | 12.984 | 12.578 |
| 20 | 280.03 | 280.42 | 277.48 | 278.94 | 13.736 | 12.772 |
| 21 | 348.72 | 349.79 | 347.08 | 348.43 | 14.847 | 17.244 |

The two starts reached 287.33 and 285.74 tok/s. **286.53 tok/s pooled** is 87.67% above v4-slim and 0.16% above v43. The v43 difference of 0.46 tok/s is smaller than the 1.59 tok/s spread between these starts. The separate schedule remains optional.

Across twelve replies, [verification time](../benchmarks/v44-fixed-widths.csv) decreased by 7.49 ms and streaming by 23.94 ms. Width eight actually took 5.85 ms longer in verification. The [interval distribution](../benchmarks/v44-gaps.csv) shows the bursts produced by speculative verification. Of 4,250 gaps, 3,158 were under 100 µs and 59 exceeded 20 ms. The medians of the per-stream p50 and p95 were 0.0026 ms and 18.36 ms. The longest gap was 35.17 ms. Use `python tools/check44.py gaps` to compare against v43.

The [recordings](../benchmarks/recordings.json) matched v4-slim on input, 4,262 visible token IDs, rendered bytes and 12 EOS stops. Every verification width count, acceptance count, rollback count, expert request and KV request matched the corresponding v43 run. The generated answers retain the failed assertion on seed 17 and failed fractional-input probes on seeds 17, 19 and 20.

### Startup and memory

[Fresh prefill](../benchmarks/v44-prefill.csv) took 157.49 and 158.06 seconds, averaging 157.78 s or 951 prompt tokens/s. That is 1.36 s slower than v43. The new schedule runs only after prefill. Each start retained 52 uploads totaling 25.30 GB. Time to first token averaged 159.11 s excluding the mean 8.99 s model load. Including the first-token wait, the fresh requests delivered 2.37 tok/s.

The [hardware samples](../benchmarks/v44-host.txt) recorded PCIe Gen3 ×8. Both runs reached median GPU utilization of 100% during prefill and 98% during generation. Median GPU receive rates during generation were 356 and 321 MiB/s. The two processes each requested 1.957 GB of expert fills and 0.773 GB of KV pages for six replies. CUDA reported 748 MiB free at each reply boundary. Peak WDDM dedicated and shared process samples were 22.32 and 23.07 GiB. The shared figure includes host backing. Short-lived paging can escape sampling.

## Can expert traffic close the gap?

At the current acceptance rate the [round budget](../benchmarks/v44-cost.txt) is 12.77 ms for 305.351 pooled tok/s. The measured average was 13.61 ms, including 11.73 ms in target verification and 1.62 ms in the draft. Over six replies we need to save **457 ms** on average. Four of twelve streams reached 300 tok/s. The slowest needs another 14.72% in throughput.

The [budget calculation](../tools/budget44.py) uses the extra bytes and elapsed time between four and eight misses on the same controlled schedule. Across 20 comparisons the median incremental rate was 6.48 GB/s, with a range of 6.26 to 6.54 GB/s. This includes GPU work and is a rough estimate for pricing the measured requests. It is separate from sampled link throughput.

| Per six replies | Bytes | Estimated time at 6.48 GB/s |
|---|---:|---:|
| All expert requests | 1.957 GB | 302 ms |
| First use of initially absent experts | 1.194 GB | 184 ms |
| Remaining requests | 0.763 GB | 118 ms |

For seed 16, the mean deficit at 300 tok/s was 178 ms. Its 909 MB of expert requests correspond to 140 ms, of which 31 ms came from requests beyond first use. For seed 17, the corresponding figures are 164 ms needed, 63 ms total and 28 ms beyond first use. The estimates count even work that overlaps other kernels. Individual misses can have different service rates, so these numbers are neither strict bounds nor achievable savings. They indicate that improving expert eviction alone is unlikely to reach the goal. Gate and down computation on the common resident path remains a larger opportunity.

## Four-turn coding investigation

The [v44 session](../benchmarks/sessions.csv) opened with 192,574 positions from 74 files and ended at 199,194 occupied tokens. The opening manifest and text matched v43 byte for byte. The model produced the same 4,515 visible IDs, rendered responses and stops. All four turn checks matched. The first reply still reached its 1,536-token limit and contained the earlier calculation error.

| Measurement | v43 | v44 |
|---|---:|---:|
| Fresh prefill | 209.96 s | 210.20 s |
| Median first token on follow-ups | 1.89 s | 1.89 s |
| Visible generation | 173.98 tok/s | 174.37 tok/s |
| Follow-ups including response waits | 134.52 tok/s | 134.90 tok/s |
| Target verification | 21.545 s | 21.548 s |
| Streaming over 4,511 intervals | 25.929 s | 25.871 s |
| Entire process | 254.49 s | 254.92 s |

The four replies streamed at 165.63, 177.05, 184.04 and 175.78 tok/s. The 0.22% increase represents 58 ms of streaming time in one comparison. Target verification took 2.82 ms longer and the complete process took 0.43 s longer. This run offers little evidence for a benefit to the whole session. The process delivered 17.71 visible tokens/s including startup and input.

[Verification widths](../benchmarks/v44-session-widths.csv) matched across all 2,497 rounds, including 1,159 scalar rounds unaffected by the new schedule. The target accepted 2,017 of 2,697 proposals. The 11,816 expert misses requested 24.676 GB of weights. KV misses requested 3.403 GB. Both totals matched v43. The PCIe link ran at Gen3 ×8 and CUDA reported at least 860 MiB free at turn boundaries.

With the frozen `agent15-cache-b` history available, run `.\tools\bench-agent.ps1 -Case cache -Tag split -ColdSeparate -Candidate build/spec150.exe` using a fresh tag. See the [benchmark guide](../benchmarks/README.md) for starting a new history. The [agent audit](../tools/check44.py) checks `--cold-separate`, the named report option and the engine's numeric `cold_gate=2` record in addition to matching work and responses.
