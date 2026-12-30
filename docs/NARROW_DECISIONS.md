# What can another verification round reuse?

[Reproduce these studies](../benchmarks/README.md#v214-and-v215-verification-reads-and-draft-value) · [Earlier width analysis](AGENT_ROUNDS.md#v150-what-can-width-selection-save) · [Input probes](NARROW_INPUTS.md#v158-real-verification-inputs)

## v214 projection reads

Two narrow target rounds may run back to back. Can one leave enough input projection weights in cache for the next? [Read the two full Systems traces](../tools/reads214.py) from v147 and v209, restricted to target verification ranges. Require identical draw audit hashes, layer shapes, all 40 input calls in order per narrow round and the recorded input duration. Exclude wider targets, turn boundaries, draft calls and known tool inputs. Both traces have 399 one-to-one, 363 one-to-two, 355 two-to-one and 334 two-to-two transitions.

[Each of 1,451 transitions per trace](../benchmarks/v214-reuse.csv) revisits each layer after 39 different input projections. The shortest end-to-start gap was 6.833 ms in v147 and 6.803 ms in v209. At 2,048 byte codes and 64 half scales per output row the intervening input weights alone total 980.001 MB for DeltaNet or 986.825 MB for sparse attention. These are logical weight bytes. They exclude all other intervening work. They do not measure PCIe traffic, an eviction probability or cache misses.

| Target width and kernel | Calls per round | Weight MB | Replay global request MB | Replay DRAM read MB | v147 / v209 exclusive seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 narrowInput | 30 | 806.34 | 2,324.15 | 808.43 | 0.9122 / 0.9159 |
| 1 subwarpInput | 10 | 200.54 | 389.28 | 201.13 | 0.000005 / 0.000001 |
| 2 jointPanel | 40 | 1,006.88 | 4,975.17 | 1,010.53 | 0.9745 / 0.9817 |

[Source totals](../benchmarks/v214-reads.csv). The request and DRAM columns extrapolate three-layer medians from the [v158 Nsight Compute replays](../benchmarks/v158-compute.csv) by family. The last column uses measured Systems intervals when a kernel ran without other kernels, including any copy overlap. At width one the attention input took 239.3 ms summed in v209 and only 669 ns alone. Removing a concurrent kernel does not automatically save its duration.

The [width-two projection](../src/panel.cuh) loads codes and scales once for both positions. Its estimated DRAM volume is already close to one weight pass. The [scalar kernel](../src/subwarp_q8.cuh) uses the same weights on different activations. DFlash uses different projections. No identical result is available across the two model calls. Defer attempts to retain entire projections across rounds. Preserve existing within-round sharing.

## v215 deciding when to skip a fresh draft

[v115](AGENT_ROUNDS.md#v115-reusing-unused-draft-positions) reused old candidates. [v150](AGENT_ROUNDS.md#v150-what-can-width-selection-save) priced target widths with perfect future knowledge. This [causal replay](../tools/yield215.py) makes a different choice before calling DFlash. When a fresh draft in a similar situation previously cost more than the accepted tokens saved, try one scalar target evaluation instead. No stale token is proposed.

Reset observations per reply. Require the existing low-yield guard, room for eight positions and one to six positions since the previous draft. Preserve the original scalar skip. For eligible additional decisions group by the rescored tail width (1, 2 or larger) and next draw quartile. Split further by latest sampled mass at 0.5 or tail age at two positions in two variants. Only after a fresh verification, credit five ms per accepted proposal and subtract the v62 width premium above scalar plus 1.25 ms drafting. Require eight observations and at least four ms of accumulated loss before skipping. Retry after seven consecutive extra skips in a group. A simpler comparison skips whenever the old plan selects one and the next draw exceeds 0.75, including higher-mass anchors.

The control reconstructs every live review width, skip and committed count. All control histograms, accepted totals, skips and output ID hashes match the eight v209 starts. New decisions never use measured completion times or future tokens. After scheduling, price widths separately for each recorded start, restoring the assumed draft expense to the width-one price before crediting skipped calls. The same recorded proposals serve all price controls. These are sensitivity estimates from replay, not independent runs of the new policies.

| Policy | Review rounds | Draft skips | Added review ms at 1.25 ms credit | Added fixed ms |
| --- | ---: | ---: | ---: | ---: |
| Original | 2,429 | 504 | 0 | 0 |
| Extra draw threshold | 2,467 | 648 | −4.23 to −3.81 | +4.13 to +4.59 |
| Width and draw | 2,526 | 775 | +183.14 to +184.73 | 0 |
| Also split by mass | 2,542 | 792 | +194.77 to +195.58 | 0 |
| Also split by age | 2,532 | 777 | +192.65 to +193.84 | 0 |

[Turn counts](../benchmarks/v215-yield.csv) · [All cost assumptions](../benchmarks/v215-prices.csv)

Reject all four changes. Even crediting 1.5 ms per bypass, the learned rules cost at least 144.8 ms on review. The simple rule's small review saving reverses at zero credit. An initial offline check assumed the fixed path would never change. Fixed seed 19 actually triggered four skips under the simple rule and took two more rounds. Keep that regression. The revised check requires exact reproduction by the control and reports changes for every candidate. No live scheduler, sampling, state or defaults changed.
