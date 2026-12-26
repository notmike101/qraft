# Choosing how many proposals to verify

[Performance history](PERFORMANCE.md) · [Policy implementation](../src/verify_policy.h) · [Recorded estimates](../benchmarks/v49-replay.csv) · [Controlled runs](../benchmarks/v49-saved.csv)

Warpwren v49 is a new configuration of the **same v48 binary**. It changes the estimated price of verifying additional positions. The 24,576-row DFlash2 proposal table, CUDA kernels, 248,320-row target, full sampling procedure and 512-token output reserve stay fixed.

## Decision rule

The first target row processes the pending token. The draft can suggest seven more. For each position, the engine raises the draft confidence to the power 1.5. Multiplying these values through position *i* estimates the chance of accepting the first *i* proposals together. The sum of those chances plus one estimates how many tokens the round will deliver.

For each available width, the verifier subtracts the estimated time multiplied by a marginal rate from that expected token count. It picks the width with the greatest remaining value, favoring the narrower width on a tie. The rate is a scheduling parameter, separate from the throughput requirement.

| Positions | Previous cost | v48 measured ms/round, start A | New cost |
| ---: | ---: | ---: | ---: |
| 1 | 9.9 ms | 8.12 | 8.0 ms |
| 2 | 12.0 ms | 9.54 | 9.5 ms |
| 3 | 14.1 ms | 11.04 | 11.0 ms |
| 4 | 15.8 ms | 12.39 | 12.5 ms |
| 6 | 19.8 ms | 15.23 | 15.5 ms |
| 8 | 23.6 ms | 18.37 | 18.5 ms |

The new table rounds the [measured cost curve](../benchmarks/v48-session-widths.csv) to 8 ms plus 1.5 ms per extra position. At the new rate of 250 tok/s, an extra position costs 0.375 expected tokens. A jump of two positions costs 0.75. The old prices at 225 tok/s charged 0.4725 for the second position and 0.855 for the jump from six to eight. Only the difference in price affects the choice.

## Offline estimates

The [audit](../tools/policy49.py) replays the draft on committed history. For each anchor it first chooses a width from the seven confidence values. Only then does the simulator consult the observed match count to advance to the next anchor. The engine never reads this audit. Neither the rule nor the input includes future matches, seed-specific weights or prior answers.

The fixed test uses a v48 audit at 150K. A second test uses a historical four-turn coding audit from v24, with different draft settings. Both charge v48 times per width from the respective workloads. The comparison below isolates each price change and their product. This is a development screen on known workloads. It omits changes in cache traffic, GPU clocks and per-round cost.

| Cost curve | Marginal rate | Fixed rounds | Estimated time saved | Historical agent rounds | Estimated time saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 225 | 544 | reference | 2,496 | reference |
| Previous | 250 | 566 | −0.98% | 2,557 | −0.63% |
| Linear | 225 | 513 | 1.17% | 2,346 | 0.83% |
| Linear | 250 | 518 | 1.58% | 2,390 | 1.01% |

The selected combination reduced estimated time on each fixed reply and each historical agent turn. Additional exploratory variations in the rate and confidence exponent gave mixed results. Conditioning the estimate on a copy of sampler state also hurt some replies. No random draw prediction or change to draft confidence entered v49.

## Restored 150K comparison

Four processes ran in opposite orders with the same executable and prefix. Every run matched the original prompt, six seeds, 2,131 visible token IDs, rendered bytes and six EOS stops. Minimum GPU headroom at reply boundaries was 778 MiB.

| Schedule | Pooled tok/s | Minimum tok/s | Rounds | Proposed | Accepted | Draft ms | Verify ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v48 first | 303.88 | 280.77 | 544 | 1,854 | 1,587 | 757.04 | 6,104.37 |
| Linear first | 308.14 | 285.05 | 518 | 1,918 | 1,613 | 717.91 | 6,047.57 |
| Linear second | 308.34 | 285.16 | 518 | 1,918 | 1,613 | 719.09 | 6,038.01 |
| v48 second | 304.77 | 282.87 | 544 | 1,854 | 1,587 | 752.95 | 6,099.04 |

Pooled generation rose from 304.32 to 308.24 tok/s (+1.29%). Each round cost more but the engine needed 26 fewer rounds. Expert misses rose from 841 to 855 and requested expert bytes rose from 1,775.08 to 1,805.04 MB. Requested KV bytes rose from 769.52 to 785.32 MB. These diagnostic runs skip fresh prefill.

The [actual width counts](../benchmarks/v49-observed.csv) matched the estimated 518 rounds. For seed 19, one more round used four positions and one fewer used six than in replay. That accounts for two fewer proposals than estimated. The cause of the difference is unconfirmed. The audit keeps the observed and estimated counts separate and checks both repetitions against the observed counts.

## Two fresh starts

The qualification used [v49 arguments](../benchmarks/v49-args.json) with the same executable hash as v48. Both processes evaluated all 150,000 input tokens, then reused that prefix five times. Each reserved 512 more positions. All 4,262 visible IDs, rendered bytes and twelve EOS stops matched v4-slim. Both starts reproduced the six measured width histograms from the saved runs.

| Measurement | Start A | Start B |
| --- | ---: | ---: |
| Fresh prefill | 154.86 s | 157.39 s |
| Fresh first token excluding load | 156.15 s | 158.68 s |
| Median first token on five hits | 0.380 ms | 0.335 ms |
| Six replies pooled | 300.70 tok/s | 301.87 tok/s |
| Five prefix hits pooled | 306.45 tok/s | 306.95 tok/s |
| Minimum free GPU memory at reply boundaries | 692 MiB | 692 MiB |

Across 4,250 visible intervals, generation took **14.106 s** or **301.285 tok/s**, up 97.34% from v4-slim and 0.75% from v48. All ten prefix hits together reached 306.70 tok/s. The two initial streams pooled at 278.64 tok/s. Including the first-token waits, throughput was 2.39 tok/s on the two initial requests and 12.96 tok/s across all twelve. The pricing change applies only to speculation. The [prefill schedule](../benchmarks/v49-prefill.csv) stayed fixed and mean prefill rose by 0.68 seconds.

### Remaining time by seed

| Seed | v48 pooled tok/s | v49 A | v49 B | v49 pooled tok/s | Mean ms/round | Budget at 300 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 279.55 | 276.79 | 280.51 | 278.64 | 14.470 | 13.440 |
| 17 | 283.00 | 282.38 | 284.36 | 283.37 | 12.789 | 12.080 |
| 18 | 314.09 | 316.12 | 313.75 | 314.93 | 13.476 | 14.146 |
| 19 | 296.82 | 308.24 | 307.03 | 307.64 | 13.332 | 13.671 |
| 20 | 291.91 | 292.80 | 295.51 | 294.15 | 13.750 | 13.481 |
| 21 | 364.19 | 369.26 | 368.16 | 368.71 | 14.592 | 17.933 |

Six of twelve streams reached 300 tok/s. Seed 19 gained the most. Seed 16 regressed on average and the slowest individual reply dropped from 279.47 to 276.79 tok/s. Reaching 305.351 tok/s pooled requires 187.84 ms less total generation time. Reaching 300 in every reply requires saving at least **430.58 ms** in the replies below the floor. Seeds 16 and 17 account for 382.33 ms of that deficit.

The [per-seed width breakdown](../benchmarks/v49-seed-widths.csv) explains why accelerating one small width has limited effect. Start A, seed 16 needs 105.93 ms less streaming time. It spent only 92.58 ms in pair verification but 470.56 ms at width eight. At the same proposal counts and fixed overhead, a uniform reduction in target verification across all widths would need to reach about 8.96% to meet both goals. The counters include terminal EOS work, so use this as a planning estimate.

[Hardware samples](../benchmarks/v49-host.txt) recorded PCIe Gen3 ×8 under load, 100% median GPU utilization during prefill and 98% during generation. The CPU averaged about one logical core during generation. The maximum sampled temperature was 78.72 °C. Peak WDDM process memory reached 22.37 GiB dedicated and 23.03 GiB shared. At least 69.82 GiB of physical RAM remained available in the samples. Requested expert and KV bytes rose from 3.399 and 1.539 GB to 3.458 and 1.571 GB across both starts. Those counts exclude unrelated traffic.

Independent integer probes passed. The generated assertion on seed 17 and the fractional probes on seeds 17, 19 and 20 still failed. Identical outputs preserve those errors. The original [v4-slim fallback](../benchmarks/v4-args.json) and [v48 prices](../benchmarks/v48-args.json) remain available.

## Four-turn coding investigation

The v49 run used the same 74 files and four turns as v48. The frozen input grew from 192,574 to 199,194 occupied tokens. All 4,515 visible IDs, rendered bytes, task checks and stops matched v48. The first answer hit its output cap with the same calculation error. The other three reached EOS.

| Turn | Tokens | Occupied | First token | Visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1,536 | 194,110 | 211.68 s | 172.60 |
| 2 | 612 | 195,328 | 1.61 s | 183.56 |
| 3 | 1,185 | 197,260 | 1.82 s | 192.92 |
| 4 | 1,182 | 199,194 | 1.84 s | 182.33 |

Generation moved from 179.87 to **181.63 tok/s** (+0.98%). Each configuration has one session. Prefill took 210.29 s. The median follow-up first token took 1.82 s. The three follow-ups delivered 140.41 tok/s including those waits. Including load and prefill, all four turns took 254.44 s for 17.74 tok/s. The v48 process finished in 253.00 s at 17.85 tok/s. Generation alone took 243 ms less with the new schedule.

The [width breakdown](../benchmarks/v49-session-widths.csv) shows that v49 spent 24.92% of agent verification time on widths four through eight, versus 71.12% during fixed verification. The actual agent round count changed from 2,525 to 2,420. The historical replay used an older draft and cannot predict that count exactly. Generation requested 22.326 GB of expert weights and 3.454 GB of KV data. At least 812 MiB of GPU memory remained free at reply boundaries. The [session table](../benchmarks/sessions.csv) identifies the linear schedule as `agent48-cache-linear` because both experiments used the same binary.

### Delivery within replies

The [interactive pacing report](../benchmarks/README.md#compare-delivery-within-a-reply) plots consecutive windows of 64 intervals inside a single reply. The ten warm streams exceeded the pooled goal together, but pauses over 20 ms became more frequent on both workloads. The longest gap on the coding session rose from 50.64 to 55.39 ms.

| Session | Pooled tok/s | Slowest window | Median window | Longest gap | Gaps over 20 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed v48 | 299.05 | 191.37 | 323.12 | 34.66 ms | 24 |
| Fixed v49 | 301.28 | 188.85 | 322.21 | 34.33 ms | 30 |
| Agent v48 | 179.87 | 105.17 | 182.54 | 50.64 ms | 34 |
| Agent v49 | 181.63 | 106.99 | 183.39 | 55.39 ms | 38 |

## NVIDIA Nsight

Two [Nsight Systems captures](../benchmarks/v49-trace.csv) traced four rounds on the 150K saved prefix. The archived executables matched the qualification hash. Both traces executed widths 3, 8, 4 and 1 and recorded 4,569 kernels. The two rules happened to select the same widths in that window. These profiles describe the work inside those rounds. Use the unprofiled sessions to compare the schedules.

| Group | v48 summed kernel time | v49 summed kernel time |
| --- | ---: | ---: |
| Expert products | 12.682 ms | 12.754 ms |
| Other matrix products | 9.422 ms | 9.479 ms |
| Residual mixing | 5.862 ms | 5.910 ms |
| Draft | 5.117 ms | 5.080 ms |

The v49 kernel activity covered 45.00 ms of a 57.05 ms span. Durations in the table can overlap. Profiling adds overhead. Nsight Compute measured the fifth Q4_K `tiledGate` launch on a width-six block replay at 79.62 µs. It read 49.46 MB from DRAM, used 64 registers per thread and reached 60.23% achieved occupancy. SM throughput was 72.03% and DRAM throughput was 67.38%. The launch recorded 9,899,866 global load sectors, zero local load sectors and 31,326,720 warp instructions. This diagnostic reserves additional memory and does not report live generation speed.

The [clock comparison](../benchmarks/v49-clocks.csv) takes the last twelve samples in each process with GPU utilization of at least 90% and over 22,000 MiB used. The two restored-prefix linear runs had median SM clocks of 1,710 and 1,680 MHz, versus 1,635 and 1,627.5 MHz after full prefill. The median memory clock was 9,701 MHz for all six runs. The samples are device-wide and cannot attribute the throughput difference to clocks alone. No power or clock settings changed.

## Reconciliation and reproduction

The [anchor audit](../benchmarks/v49-anchors.csv) compares two diagnostics with the same inputs, one for each rule. At each position the stored committed feature hash matched. The draft confidence vector differed at 1,709 of 2,131 positions and the number of matching proposals differed at four positions. Those differences did not change any of the 518 round boundaries for the linear policy. The source of the confidence variation has not been isolated.

One width decision changed. At zero-based position 162 of seed 19, the estimated benefit of advancing from four to six positions was 0.750815 tokens on the earlier history and 0.740989 on the new history. The decision threshold is 0.75. Both runs missed the first proposal and advanced by one token. Offline replay is useful for screening candidates. Check observed widths before attributing a speed difference to a predicted change in work.

From the repository root, use these commands with assertions enabled. They read the public benchmark files without a GPU.

```powershell
python tools/policy49.py
python tools/check49.py
python tools/check49.py budget
python tools/width48.py --v49
python tools/trace49.py
python tools/anchors49.py
python tools/pace_report.py --v49
```

The native `verify` test checks 32,768 combinations of confidence and calibration against an independent sum of marginal utilities. It also checks the tie rule, all six widths, the old price table and malformed settings. Run the [CPU checks](../AGENTS.md#development-commands) before repeating the [150K experiment](../benchmarks/README.md#fixed-150k-experiment).

Use the original v48 options with `--width-ms 8,9.5,11,12.5,15.5,18.5 --marginal-rate 250` replacing the two old values. For the four-turn agent test, pass `-WidthMs '8,9.5,11,12.5,15.5,18.5' -MarginalRate 250` to the v48 launcher. The saved checkpoint, raw prompts, exact four-turn inputs, profiler captures and original binary archives stay local. To verify the original local logs use `python tools/check49.py fixed` and `python tools/check49.py agent`.

The original Nsight commands used the following labels. Choose fresh labels when repeating captures. The block test samples the fifth matching kernel in the captured region. Both Systems captures use the full target and the actual adaptive policy.

```powershell
.\tools\profile19.ps1 -Arm v48-mix -Label v49-normal -DraftRows 24576
.\tools\profile19.ps1 -Arm v49-linear -Label v49-linear-trace -DraftRows 24576
ncu.bat --profile-from-start off --kernel-name-base function --kernel-name tiledGate --launch-skip 4 --launch-count 1 --metrics dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum --section SpeedOfLight --section LaunchStats --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis --export profiles/v49-gate build/live48/blockcost.exe --mix-rows-profile
```
