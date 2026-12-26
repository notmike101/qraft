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
