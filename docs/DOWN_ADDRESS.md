# Addressing the routed down projection

[Commands and raw data](../benchmarks/README.md#v194-and-v195-routed-down-addressing) · [Probe](../tests/down_address.cuh) · [Previous down layouts](FORMAT_DOWN.md)

## v194 where the time goes

The 16-route grid was responsible for 14.304 summed seconds on the v147 review. We checked whether missing expert weights on PCIe or work on other streams obscured its cost. The [exposure audit](../tools/exposure194.py) combines the actual v147 and v192 Systems captures with the [recorded route counts](../benchmarks/v183-tiles.csv). It checks all 12 grouped launches against the grid, symbol and duration records. Both sessions had identical route checksums and identical window geometry.

The [window table](../benchmarks/v194-down.csv) follows the layer sweep in the engine. Layers 2–13 process all windows for each layer. Layers 14–39 process all resident layers for each window. The second sweep ends with one six-chunk window per layer at position 151,552. The last single chunk, the first two layers and the unswept prompt tail are outside this audit. Each record uses the start position of the actual window.

| Chunks | Down weights | Calls per review | Active panels | v147 summed s | v147 alone s | v192 summed s | v192 alone s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | Q5_K | 1,302 | 1,248,824 | 4.323 | 4.156 | 4.422 | 4.246 |
| 8 | Q6_K | 2,232 | 2,137,465 | 9.867 | 9.867 | 10.059 | 10.059 |
| 6 | Q5_K | 14 | 9,816 | 0.034 | 0.034 | 0.035 | 0.035 |
| 6 | Q6_K | 24 | 16,846 | 0.079 | 0.079 | 0.079 | 0.079 |

Alone excludes simultaneous kernels, transfers and clears. Concurrent kernels take precedence over copies in the breakdown. No transfer or clear overlapped the main eight-chunk Q6_K grid. Kernel overlap amounted to 139 and 153 microseconds respectively. Layers 16–23 accounted for 3.286 s alone on v147, layers 24–39 for 6.581 s. Across individual Q6_K layers this varied from 409.85 to 412.90 ms. There is little reason to specialize one layer. Each active panel starts 128 blocks and 512 warps with the same list lookup. The time is exposed, but the fraction spent on these lookups needs measurement.

## v195 preparing route addresses

The control looks up the tile index in the pair list, then the expert and offset in the tile list, then the live count for that expert. Can a single preparation step remove enough dependent reads to offset its own cost?

The probe retains the eight-chunk gate, the 16-route grid, all smaller residual grids and the original ranked output. A separate nine-block kernel reads the same schedule and writes one record per active pair before the main down grid. The compact arm uses 12 bits for the tile, eight for the expert, seven for the offset in units of 16, and five for the active count. The second arm writes four 32-bit fields. At most 1,072 records require 4,288 or 17,152 bytes. Both fit in the existing panel budget. The original expert product still performs all weight decoding, FP32 operations and reductions. The original row list determines the scatter destination.

A faster main grid must repay preparation and improve complete routed strips in both relative orders to justify an engine experiment. Each strip uses real weights and frozen routing choices with seeded synthetic FP32 inputs. Each arm checks 100,663,296 output words against the production control per case. Six constructed boundary cases per layer exercise unusual schedules and remain outside timing. At each of five real positions per layer each arm occupies each slot four times in 12 passes. Each event times three full 6,144-position strips. Comparisons use medians within a seed, layer and position. The two processes vary the input seed and starting order. They share the route history.

## Nsight Compute

The [19 reference kernels](../benchmarks/v195-instructions.csv) match v147. Separate Compute Sanitizer runs on layers 2 and 25 reported zero errors. Each [Compute capture](../benchmarks/v195-compute.csv) contains 114 launches. The totals below include preparation and the 16-route grid for three windows at position 130,816. The main-grid long scoreboard column averages the three kernel measurements. The last column counts local-memory sectors.

| Format | Record | GPU ms | Warp instructions, millions | Global load sectors, millions | Long scoreboard % | Local reads / writes, millions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q5_K | Control | 7.955 | 3134.8 | 1585.0 | 22.32 | 0 / 0 |
| Q5_K | 4 bytes | 8.134 | 3357.1 | 1579.1 | 10.41 | 0 / 0 |
| Q5_K | 16 bytes | 7.717 | 3136.4 | 1579.1 | 16.18 | 29.26 / 23.40 |
| Q6_K | Control | 10.092 | 4400.2 | 1615.5 | 12.29 | 0 / 0 |
| Q6_K | 4 bytes | 10.735 | 4594.9 | 1609.6 | 6.79 | 0 / 0 |
| Q6_K | 16 bytes | 10.081 | 4373.9 | 1609.6 | 8.76 | 0 / 0 |

The compact record cut long-scoreboard stalls, but increased executed instructions by 7.1% on Q5_K and 4.4% on Q6_K. Global load sectors fell by less than 0.4% for either record size. The 16-byte Q5_K main grid used local memory. Its faster isolated sample needs confirmation on the complete operation. Kernel replay and profiler clock conditions differ from unprofiled requests.

## Unprofiled comparisons

Negative time changes favor the candidate. The [raw runs](../benchmarks/v195-strip.csv) retain the boundary cases and every timing. The [summary](../benchmarks/v195-summary.csv) includes medians in both relative orders and the full set of 12 passes. The last column counts matching layer and position combinations that won on both seeds.

| Format | Record | Faster comparisons | Median change | Control first | Candidate first | Range | Repeated wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q5_K | 4 bytes | 0/20 | +2.209% | +2.137% | +2.187% | +0.366 to +3.153% | 0/10 |
| Q5_K | 16 bytes | 10/20 | −0.004% | +0.166% | −0.084% | −0.880 to +0.636% | 2/10 |
| Q6_K | 4 bytes | 0/60 | +2.658% | +2.696% | +2.715% | +1.078 to +4.199% | 0/30 |
| Q6_K | 16 bytes | 26/60 | +0.005% | +0.032% | +0.004% | −1.955 to +1.890% | 5/30 |

**Reject both before integration.** Every correctness and guard check passed across 176 cases per arm. The compact variant lost every timed comparison. The wider variant failed to improve complete strips consistently. The faster Q5_K sample in Compute did not predict repeated improvements. Keep the original addressing and the prior qualification record. No new full request was warranted.

## v196 expert transfer overlap

The [two-trace audit](../tools/joins196.py) measures how long the cold branch finishes after the resident branch. It pairs each lookup with its gate and up copy, cold gate, resident gate and down projection in execution order. The cold gate also fetches the missing down weights. The join precedes the down projection. The [raw breakdown](../benchmarks/v196-joins.csv) retains all layers, turns and widths. Width one has a different scalar path. Short remainders outside the known-input ranges are excluded.

| Trace | Phase | Layer calls | Time across both branches ms | Cold finishes later | Cold later by over 50 µs | Sum of positive cold delays ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v147 | 2,088 known rows | 10,440 | 2025.384 | 2,981 | 2,980 | 1061.426 |
| v192 | 2,088 known rows | 10,440 | 2024.714 | 2,982 | 2,980 | 1064.939 |
| v147 | Verification widths 2–8 | 59,400 | 3665.214 | 3,727 | 3,724 | 1207.271 |
| v192 | Verification widths 2–8 | 59,400 | 3658.449 | 3,729 | 3,724 | 1205.208 |

The time across branches starts at the earlier of the two branch starts and ends at the later completion. The delay includes computation and scheduling as well as mapped weight reads. It is neither a PCIe byte count nor a prediction of savings. Changing residency also changes work on the resident path. For tool ingestion the cold side finished over 50 µs later on 28.54% of calls, compared with 6.27% of multi-position verification calls. Compare this distribution with [row aging](EXPERT_INTERSECTIONS.md#matched-reviews) in an independent cache experiment. Even eliminating all of the observed multi-position verification delay with unchanged resident timing would recover only about 1.21 s of the 8.33 s v192 streaming gap.

## v197 gate input permutation

The [ordered-tree check](../tools/fold_gate197.py) tests a change to gate inputs, separate from the [folded down activation](ROUTE_FOLD.md). Each 16-route pair already owns four adjacent groups of four inputs in the staging panel. XOR the relative group with bit 4 of the feature lane shifted down one place, optionally including bit 3 the same way. The relative base matters because experts can start on an odd tile. Keep unpaired eight-route tiles and short tails unchanged.

The first one or two reduction stages can then send a fixed upper register to the partner lane. The script checks the complete ordered addition trees of gate and up separately, both base parities, both halves of the 32-route grid, panel boundaries and unmatched singles. The frozen eight-chunk counts give 1,517,604 full-width panels and 351,081 narrower pairs. A two-stage permutation could remove 83.22 billion warp-level select operations in source across those grids. This counts logical operations, with no allowance for producer writes, compiler scheduling or overlap. Verify actual instructions, registers, spills, bitwise results, staging cost and complete strip time before assigning any savings.
