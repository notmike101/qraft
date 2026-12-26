# Timing the four residual gates

[Performance history](PERFORMANCE.md) · [Nsight Systems totals](../benchmarks/v48-trace.csv) · [CUDA replay medians](../benchmarks/v48-mix.csv)

Each backbone block mixes four residual streams twice. The down projection maps 8,192 values to 256 features and four injection coefficients. The up projection maps the features to four gates per output channel. Each gate controls how much of one normalized stream contributes to that channel. A change of a few microseconds can recur 80 times per target verification.

## Profiling the original path

Two Nsight Systems captures used the archived v47 executable and restored 150,000-token prompt, with 24,576 proposal rows and the full 248,320 target vocabulary. One forced four scalar rounds. The normal adaptive policy chose widths 3, 8, 4 and 1, in that order. The table reports fractions of summed kernel time. Concurrent kernels count separately.

| Kernel group | Scalar | Adaptive |
| --- | ---: | ---: |
| Residual mixing | 13.22% | 12.46% |
| Other matrix products | 23.50% | 19.90% |
| Expert products | 15.42% | 26.78% |

In the adaptive trace, `laneHC` took 8.55, 9.05 and 13.90 µs on average at widths three, four and eight. The fused scalar path used `teamDown` and `parallelMix`. The latter took 4.43 µs per call in the scalar trace.

Nsight Compute profiled the fifth matching launch in separate width-six block replays. The diagnostic configuration reserved an additional 256 MiB of scratch and had nine host layers. Replay times and counters describe these launches only.

| Metric | Down, `laneHC` | Up, `blockMix` |
| --- | ---: | ---: |
| Duration | 14.53 µs | 9.57 µs |
| Achieved occupancy | 38.83% | 47.50% |
| Registers per thread | 54 | 56 |
| Global load sectors | 2,047,334 | 569,914 |
| Local load sectors | 0 | 0 |
| Warp instructions | 2,403,408 | 1,472,512 |
| DRAM read | 2.89 MB | 2.45 MB |
| L1 hit rate | 75.24% | 83.89% |

## Testing two ways to share weights

The [replay](../tests/mix_rows.cu) used the actual Q8 attention and FFN matrices from layers 1 through 32. Inputs were independent synthetic FP32 values. Each candidate had to overwrite poisoned storage and match every FP32 result byte for byte. Each timing is the median of twelve CUDA event measurements of a 32-matrix graph, divided by 32. The replay reversed the candidate order on alternate passes. The table averages four medians per configuration from two processes and two matrix sets.

Sharing packed down weights across positions reduced the number of independent warps. The fastest alternative still took 9.00 µs at width two and 15.09 µs at width eight, versus 8.44 and 14.33 µs for the deployed path. No new down kernel entered the engine. Scalar down and injection remain fused.

The [up kernel](../src/mix_rows.cuh) assigns fewer channels to a warp at small widths. It retains the two 128-column tiles, the FP32 accumulation sequence, the XOR reduction and the four ordered gate additions. Widths three and six leave some lanes inactive at the final store. The scalar kernel combines the gates within a warp, avoiding the shared memory handoff. No extra buffer or weight copy is required.

| Width | Original µs | Selected µs | Selected mode | Minimum reduction across four pairs |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.429 | 4.353 | 3 | 1.13% |
| 2 | 5.194 | 4.393 | 6 | 15.38% |
| 3 | 4.969 | 4.806 | 10 | 3.12% |
| 4 | 5.053 | 5.053 | original | 0% |
| 6 | 6.137 | 5.914 | 17 | 0.87% |
| 8 | 7.314 | 7.314 | original | 0% |

At width eight an alternative averaged 7.136 µs but lost in one comparison. The switch keeps the original implementation there. Applying the isolated differences to the [v47 width counts](../benchmarks/v47-session-widths.csv) predicts 7.29 ms saved per fixed six-reply process and 58.93 ms in the four-turn agent session. These estimates exclude cache effects and changes in clock speed.

## Correctness

The block test matched 5,959,680 logits per width at widths 1, 2, 3, 4, 6 and 8. Across 58 rollback cases, the state and 14,402,560 divergent suffix logits matched. The test forced 59,932 expert loads, compared 179,796 weight planes and retained at least 668 MiB of free GPU memory. The new option has a distinct CUDA graph key. It leaves the packed gate layout for `laneUp` intact.

## Which transfers overlapped?

The [per-layer timeline](../benchmarks/v48-layers.csv) covers 40 lookups in each of eight rounds. For each layer, the [analysis](../tools/overlap48.py) merges intervals for copying gate and up weights and running the missing-expert kernel. It measures the intersection with the resident gate kernel. The scalar path copies all three weight planes before computing the gates. Times below are sums across layers, in milliseconds.

| Adaptive round | Width | Resident gates | Fill path | Overlap | Fill outside resident gates | Down products |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 1.474 | 0.184 | 0.179 | 0.005 | 0.915 |
| 2 | 8 | 3.473 | 2.135 | 0.610 | 1.525 | 2.038 |
| 3 | 4 | 2.025 | 0.578 | 0.264 | 0.314 | 1.220 |
| 4 | 1 | 0.763 | 0.044 | 0.000 | 0.044 | 0.588 |

Six of the 160 adaptive layers spent at least 100 µs on the fill path. Those six accounted for 1.829 of 1.889 ms outside resident gates. Five occurred in the width-eight round at layers 7, 20, 21, 31 and 32. The last occurred at layer 37 in the width-four round. The forced scalar capture also varied by round, from 1.840 ms spent on copies in round one down to 0.040 ms in round four.

The fill path includes empty launches, device work and down-weight transfers. These are kernel durations. They cannot establish the PCIe byte count, the time recoverable by caching, or the relative frequency of misses at each width. The two traces take different routes. The data makes a case for measuring the longest fills separately before changing the policy for every layer. Consecutive scalar gate and down timestamps overlap by up to 192 ns in the export. The analysis preserves the original spans.

## Restored 150K prefix

All four [runs](../benchmarks/v48-saved.csv) used the same executable, seeds 16–21, 512 reserved output positions and a saved prefix. Each completed 544 rounds and 1,854 proposals with 1,587 accepted. They matched on 2,131 visible IDs, rendered bytes, six EOS stops, 841 expert misses and 93,935 KV misses.

| Order | Switch | Pooled tok/s | Minimum tok/s | Verification ms/round |
| ---: | --- | ---: | ---: | ---: |
| 1 | off | 300.900 | 279.583 | 11.3581 |
| 2 | on | 303.530 | 281.531 | 11.2404 |
| 3 | on | 304.474 | 283.012 | 11.2223 |
| 4 | off | 304.282 | 282.773 | 11.2301 |

Pooling both orders gave 302.581 tok/s with the switch off and 304.001 with it on, an increase of 0.47%. The controls differed by 3.38 tok/s, more than twice the pooled difference. The reverse pair differed by only 0.19 tok/s. This screen supports a fresh test but gives little certainty about the size of the effect.

## Reproduction

These checks run from the repository root with standard Python and assertions enabled. They read the checked-in tables.

```powershell
python tools/check48.py screen
python tools/check48.py
python tools/trace48.py
python tools/overlap48.py
```

For the CUDA comparisons, use the model files and local fixtures described in the [benchmark guide](../benchmarks/README.md). Run one program at a time. The block tests use the archived 150K prefix.

```powershell
cmake --build build --parallel 2 --target mix_rows blockcost spec150
.\build\mix_rows.exe
.\build\blockcost.exe --mix-rows-profile
.\build\blockcost.exe --mix-rows-rollback
```

To repeat the Nsight diagnostics with the local v47 archives, run the following with unused labels. The two trace scripts accept `export` to regenerate their CSVs from the original local capture names.

```powershell
.\tools\profile19.ps1 -Arm v47-ple -Label v48-scalar -DraftRows 24576 -Scalar
.\tools\profile19.ps1 -Arm v47-ple -Label v48-mixed -DraftRows 24576
foreach ($kernel in 'laneHC','blockMix') {
    ncu.bat --profile-from-start off --kernel-name-base function --kernel-name $kernel --launch-skip 4 --launch-count 1 --metrics dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum --section SpeedOfLight --section LaunchStats --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis --export "profiles/v48-$kernel" build/batch47/blockcost.exe --ple-rows-profile
}
```

## Two fresh starts

Both unprofiled processes used the [v48 settings](../benchmarks/v48-args.json). The only new switch relative to v47 was `--mix-rows`. Each process started from the original 150,000-token input, reserved 512 output positions and ran one fresh reply followed by five prefix hits. All twelve replies matched the v4-slim visible IDs, rendered bytes and EOS stops. The target still scored all 248,320 rows. Verification widths, expert requests and KV requests matched v47.

| Measurement | A | B |
| --- | ---: | ---: |
| [Fresh prefill](../benchmarks/v48-prefill.csv) | 154.11 s | 156.78 s |
| Fresh first token excluding load | 155.39 s | 158.07 s |
| Median prefix-hit first token | 0.360 ms | 0.368 ms |
| Pooled over six replies | 299.33 tok/s | 298.76 tok/s |
| Pooled over five warm replies | 304.02 tok/s | 303.27 tok/s |
| Minimum free GPU memory at reply boundaries | 692 MiB | 692 MiB |

Pooled visible generation reached **299.049 tok/s** over 4,250 intervals in 14.212 s. That is 95.87% above v4-slim and +0.27% relative to v47. The change in total streaming time was -38.82 ms. Including first-token waits, throughput was 2.40 tok/s across the two fresh requests and 13.01 tok/s across all twelve. The switch only changes generation. Mean prefill of 155.44 s uses the same sweep plan as v47.

### Remaining time by seed

| Seed | v47 pooled tok/s | v48 A | v48 B | v48 pooled tok/s | Mean ms/round | Budget at 300 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 279.59 | 279.47 | 279.63 | 279.55 | 13.694 | 12.761 |
| 17 | 281.85 | 283.02 | 282.99 | 283.00 | 12.342 | 11.643 |
| 18 | 314.11 | 314.14 | 314.05 | 314.09 | 13.190 | 13.810 |
| 19 | 293.37 | 298.01 | 295.63 | 296.82 | 12.383 | 12.251 |
| 20 | 291.74 | 291.87 | 291.96 | 291.91 | 13.126 | 12.772 |
| 21 | 363.83 | 365.81 | 362.59 | 364.19 | 14.483 | 17.582 |

The pooled goal of 305.351 tok/s requires saving 293.32 ms across both starts. Only 4 of 12 replies reached 300 tok/s. The slowest needs 7.34% more throughput. See the [round costs](../benchmarks/v48-cost.txt) and [width counts](../benchmarks/v48-fixed-widths.csv). Run `python tools/check48.py budget` to recompute the deficits or `python tools/check48.py fixed` to verify local logs.

### Where verification needs to get faster

The [per-reply width table](../benchmarks/v48-seed-widths.csv) separates the time spent checking each batch size within every stream. A pooled improvement can leave a slow reply unchanged. Adding up each positive deficit against 300 tok/s gives **465.25 ms** to save in those replies alone. Seeds 16 and 17 account for 377.79 ms of that total. This assumes other replies stay unchanged.

The following estimates hold the proposals, width choices, cache behavior and all other phases fixed. Each row assumes a uniform percentage reduction in the **entire target verification time** at only the specified widths. Kernel-level gains apply to a fraction of that time. The width counters include terminal work through EOS, while visible intervals end at the last visible token. These are planning estimates.

| Widths improved | Reduction for pooled goal | Reduction for both goals |
| --- | ---: | ---: |
| All | 2.36% | 7.93% |
| 2 only | 26.02% | 96.66% |
| 1, 2, 3 and 6 | 5.11% | 18.20% |
| 4, 6 and 8 | 3.35% | 11.32% |
| 8 only | 6.06% | 20.84% |
| All except scalar | 2.64% | 9.35% |

Run `python tools/width48.py` to reproduce the table. In every scenario the first reply of start A sets the higher requirement. That reply spent 445 ms verifying eight positions at a time, compared with 96 ms verifying pairs. Even a 15% reduction in all pair verification would save just 14 ms of its 93 ms deficit. The measured 15% gain affected only the up projection inside that pair path.

### Hardware and output checks

[Host and GPU samples](../benchmarks/v48-host.txt) show PCIe Gen3 ×8 under load. Both starts reached median GPU utilization of 100% during prefill and 98% during generation. Generation used about one logical CPU core on average. The highest sampled GPU temperature was 78.59 °C. WDDM recorded peaks of 22.37 GiB dedicated and 23.03 GiB shared memory. Physical RAM available stayed above 69.94 GiB in the samples. Across both starts, generation requested 3.399 GB of expert data and 1.539 GB of KV data. The application byte counts stayed the same as v47. Device-wide receive samples also include other traffic.

All independent integer checks passed. One assertion in the answer for seed 17 failed. Fractional interval probes failed for seeds 17, 19 and 20. These limitations also occur in the original outputs. The comparison establishes output parity on this input. Use the [v4-slim settings](../benchmarks/v4-args.json) with the ordinary CLI to reproduce the fallback.

## Four-turn coding investigation

The same binary processed 74 source files and 192,574 initial tokens in the frozen cache investigation. The final turn ended at 199,194 occupied tokens. All 4,515 visible IDs, rendered bytes, stopping conditions and task checks matched v47. The first answer reached its length cap with the same calculation error. The last three reached EOS. This test includes new tool results between turns.

| Turn | Visible tokens | Occupied after reply | First token | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1,536 | 194,110 | 211.11 s | 171.13 |
| 2 | 612 | 195,328 | 1.60 s | 182.38 |
| 3 | 1,185 | 197,260 | 1.82 s | 189.14 |
| 4 | 1,182 | 199,194 | 1.83 s | 181.70 |

Pooled visible throughput moved from 179.46 to **179.87 tok/s** (+0.23%). Each build has one session. Prefill took 209.71 s. Median follow-up first-token latency was 1.82 s, and the three follow-ups delivered 139.45 tok/s including those waits. The full process took 253.00 s for 17.85 tok/s including load and prefill.

[Width counts](../benchmarks/v48-session-widths.csv) show how the workload changes. Widths four through eight accounted for 70.55% of fixed verification time and 23.88% of agent verification time. The agent session averaged 1.79 intervals per round, compared with 3.91 on the fixed prompt. Generation requested 21.995 GB of expert data and 3.419 GB of KV data. Minimum free GPU memory at reply boundaries was 812 MiB. The [session records](../benchmarks/sessions.csv) include the output hashes. Use `python tools/check48.py agent` with the local archives.

## Delivery within each reply

The [pacing report](../benchmarks/README.md#compare-delivery-within-a-reply) compares rolling windows of 64 visible intervals within a single reply. A larger average rate can coincide with a longer pause. In the agent investigation the longest gap grew by 2.95 ms even though the full four turns streamed in 57.89 ms less time.

| Session | Pooled tok/s | Slowest window | Median window | Longest gap | Gaps over 20 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed v47 | 298.23 | 191.08 | 322.79 | 32.57 ms | 23 |
| Fixed v48 | 299.05 | 191.37 | 323.12 | 34.66 ms | 24 |
| Agent v47 | 179.46 | 107.72 | 181.97 | 47.69 ms | 35 |
| Agent v48 | 179.87 | 105.17 | 182.54 | 50.64 ms | 34 |

Run `python tools/pace_report.py --v48` to generate the self-contained comparison using the [v47 timestamps](../benchmarks/v47-pacing.csv) and [v48 intervals](../benchmarks/v48-pacing.csv). These windows overlap. The performance goal applies to the full streams.

For a new four-turn run, use the v47 agent settings and append `-MixRows` in the PowerShell launcher or `--mix-rows` in the Python driver. Replay of the exact 74-file history requires the frozen local inputs.
