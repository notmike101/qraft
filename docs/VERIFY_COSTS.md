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
