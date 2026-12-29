# Expert reuse in the four-turn coding review

[Route accounting](../tools/intersect126.py) · [Per-batch counts](../benchmarks/v126-intersections.csv) · [Layer placement](../benchmarks/v126-placement.csv) · [Fingerprints](../benchmarks/v126-checks.csv) · [Policy replay](../tools/retention127.py) · [All replay results](../benchmarks/v127-retention.csv)

[v198 phase-specific eviction scores](GATE_INPUTS.md#v198-independent-heat-for-tool-inputs-and-verification) extend this replay with independent input and verification histories.

## v126 measured intersections

The [narrow verification analysis](AGENT_ROUNDS.md#v117-narrow-verification-costs) assigned about 0.67 ms of the observed scalar to dual difference to expert work. How often do the two rows need the same weights? Record all eight logical expert IDs per position and layer before slot remapping. Include all draft rows, even those eventually rejected. Separate the three tool responses from target verification. Keep traces private. Neither recorded demand nor future decisions enter the running scheduler.

The diagnostic is a fresh run of the v117 settings in the v121 executable with draw and expert audits. All 74 files, 192,574 opening tokens, given tool feedback, 4,515 visible tokens, EOS decisions, target draws, task checks, 2,429 verification rounds and final 199,194 occupied tokens matched the control. The 640 MiB guard held with 877.33 MiB minimum free at turn boundaries. This is instrumented evidence. The [clean controls](TRIPLE_GATE.md#v121-paired-requests) remain the speed reference.

| Target width | Rounds | Distinct experts per layer | Separate weights GB | Unique weights GB | Rounds without a fill | Requested fills GB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 944 | 8.000 | 631.03 | 631.03 | 568 | 1.331 |
| 2 | 889 | 12.734 | 1,188.53 | 944.85 | 332 | 3.322 |
| 3 | 241 | 16.782 | 483.30 | 337.37 | 43 | 1.241 |
| 4 | 143 | 20.835 | 382.36 | 248.43 | 7 | 1.324 |
| 6 | 136 | 27.562 | 545.47 | 312.72 | 6 | 1.437 |
| 8 | 76 | 34.205 | 406.43 | 217.30 | 0 | 1.506 |

Separate weights charge each selected expert once per position. Unique weights charge it once per layer and round. Both use the actual packed byte count for each layer. These are logical work estimates. The engine already groups matching experts, and wider groups can require multiple reads. Neither column measures DRAM transactions or PCIe traffic. Requested fills count the payload for nonresident experts only.

Among 35,560 layer visits at width two, 3,070 had no overlap and only 114 matched all eight experts. Mean overlap was 3.266 experts. Sharing reduces logical weight demand by about 20.5% relative to two independent rows. Any new direct weighted reduction must retain this reuse. Even the 332 rounds with no fills still need both outputs. Only 1,440 of those 35,560 layer visits needed a fill. A kernel designed for the common all-resident case should measure its dispatch and fallback cost at that frequency.

## Where fills occur

| Phase | Batches | Distinct expert requests | Fills | Layer visits with a fill | Requested GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Follow-up input | 267 | 370,290 | 4,066 | 3,019 | 8.612 |
| Target verification | 2,429 | 1,289,773 | 4,906 | 4,334 | 10.162 |

The three tool responses account for 45.9% of requested expert bytes. Ingesting them in batches of eight dominates input fills. Any policy that lowers their cost has to preserve the useful resident set for the next generation. Reducing the input cost alone cannot close the 8.30 s streaming gap.

## v127 retention replay

Use the same independent calibration, prefix histograms, 8,243 slots, zero permanently locked slots and 17,225,211,904 allocated weight bytes. The control multiplies heat by 0.999 per batch and adds the number of uses. Reproduce all 160 measured layer and turn counts exactly, then vary the discount and credit for ingestion only. Protect all experts in use during each batch. Retain stable expert-ID tie breaking. Include the [v34 row-based policy](EXPERT_AGING.md) with the current placement and no locked slots. Its score decays by 0.999 per position and receives one credit per distinct active expert, across both phases.

| Setting | Tool input GB | Verification GB | Total GB | Saved MB by turn, including tool input |
| --- | ---: | ---: | ---: | --- |
| Control | 8.612 | 10.162 | 18.774 | 0 / 0 / 0 / 0 |
| Row aging, both phases | 7.642 | 9.910 | 17.552 | −27.7 / +274.7 / +655.3 / +319.3 |
| Bulk 0.999, once | 8.703 | 10.189 | 18.892 | 0 / −65.1 / +2.7 / −55.5 |
| Bulk 0.990, count | 8.018 | 9.930 | 17.948 | 0 / +141.1 / +415.1 / +270.0 |
| Bulk 0.990, once | 8.109 | 9.939 | 18.048 | 0 / +74.1 / +393.7 / +257.7 |
| Bulk 0.950, count | 7.655 | 10.335 | 17.990 | 0 / +301.4 / +599.0 / −116.2 |
| Bulk 0.950, once | 7.701 | 10.382 | 18.083 | 0 / +259.6 / +555.3 / −124.3 |
| Bulk 0.800, count | 7.868 | 10.661 | 18.529 | 0 / +286.1 / +262.8 / −304.3 |
| Bulk 0.800, once | 7.885 | 10.660 | 18.545 | 0 / +274.5 / +259.1 / −304.8 |

The strongest replay saves 1.222 GB (6.51%). About 0.970 GB comes from tool responses and only 0.251 GB from target verification. The first turn regresses. The next test combines row aging with the current separate cold gate path, which previously excluded it. Check every predicted miss count, all outputs and the actual wall time before deciding. Changing eviction decisions cannot compensate for a loss of routing, correctness or context.

## v128 row aging with separate cold gates

[Opt-in dispatch](../src/engine.cuh) · [Instruction inventory](../benchmarks/v128-instructions.csv) · [Layer audit](../benchmarks/v128-audit.csv) · [All turns](../benchmarks/v128-trials.csv) · [Hardware](../benchmarks/v128-hardware.csv) · [Clock samples](../benchmarks/v128-clocks.csv) · [Replay guide](../benchmarks/README.md#v126129-expert-intersections-and-eviction)

For a multi-position batch, combine `--row-aging` with the cold partition. The new two- and four-slot variants of `lookupBank` record the cold routes and peers exactly as before. Each active expert gets one credit. Heat retention is 0.999 raised to the batch width, rounded to FP32. The scalar lookup already has these semantics. The decay applies to known inputs and every verified target position including rejected drafts. Eviction still excludes the whole active set. No cache allocation or additional stream dependency is required. All 515 earlier SM 86 kernels retained their machine instructions.

**The prediction matched live execution.** The two diagnostics gave identical ordered route hashes across all positions, all 160 layer and turn miss counts in each matched replay, and the draft and draw trace matched v121. The clean runs independently confirmed each turn total. The engine requested **1,221,664,768 fewer bytes** of expert weights, with 8,391 misses instead of 8,972. The first turn added 13 fills. The three follow-ups removed 132, 314 and 148. The transfer figure counts expert payload and excludes PCIe protocol, unrelated traffic and KV. KV requests held at 445,474.

### Matched reviews

Four independent starts used the same executable with the [v117 settings](INJECTED_MIXER.md) and only the row-aging switch varied. All 16 replies matched input, visible IDs, bytes, stops and task checks. The four-turn sessions used 2,429 rounds, 2,085 acceptances out of 3,012 proposals, 615 rollbacks and 4,515 visible tokens each. Task replay agreement does not certify independent task quality.

| Order | Setting | Fresh prefill s | Cold TTFT s | Stream s | Follow-ups s | Process s | Stream tok/s | Follow-ups tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Aging | 157.013 | 158.444 | 23.322 | 19.767 | 198.685 | 193.426 | 150.703 |
| 2 | Control | 158.202 | 159.630 | 23.353 | 19.960 | 200.185 | 193.169 | 149.245 |
| 3 | Control | 158.317 | 159.743 | 23.374 | 19.929 | 200.115 | 192.994 | 149.478 |
| 4 | Aging | 159.137 | 160.570 | 23.353 | 19.815 | 200.748 | 193.166 | 150.343 |

Mean load was 7.289 s control and 7.322 s aging. Tokenization averaged 94.61 and 94.56 ms. Follow-up first-token waits averaged 1,671.64 and 1,631.84 ms with maxima of 1,767.05 and 1,701.73 ms. Streaming uses 4,511 visible intervals per session. Follow-up rates cover 2,979 tokens per session including their first-token waits, overlapping streaming. The slowest reply fell from 181.77 to 181.68 tok/s and the worst 64-interval window from 121.72 to 121.63 tok/s. The first stream took 12.64 and 4.38 ms longer with aging. Average target verification fell from 20.524 to 20.501 s.

Minimum free memory at reply boundaries was 877.33 MiB on both sides. Available host memory stayed above 66 GiB. The [clock summaries](../benchmarks/v128-clock-summary.csv) show median GPU activity of 100% and software thermal slowdown in 1,218 of 1,226 prefill samples. The median SM clock was 15 MHz higher with aging in the first pair and 15 MHz lower in the second. The hardware thermal counter also advanced about 30 ms in three openings despite no active flag at sample time. PCIe ran at Gen3 ×8 with peak sampled RX/TX of 11,119,873 / 1,363,574 KiB/s in the measured windows. No hardware settings were changed.

**Decision.** Retain the combination as an opt-in experiment. Follow-ups including first-token waits improved in both orders by 193 and 115 ms, from 149.361 to 150.523 tok/s pooled (+0.78%). Review streaming rose from 193.081 to 193.296 tok/s (+0.11%). The small streaming deltas of 31 and 21 ms need more evidence. Total process time improved by 1.501 s then regressed by 0.632 s. Aging begins after prefill so it receives no credit for opening differences. Fixed, near-capacity and unseen qualification remain outstanding. Keep the original default and v57 reference.

## v129 verification with resident experts

[Analysis](../tools/reuse129.py) · [All five captures](../benchmarks/v129-reuse.csv)

Map v126 demand onto the v105, v112, v114, v117 and v121 Nsight Systems target intervals by turn, global round and verification width. The five captures have the same draw fingerprint, the same ordered width sequence and the same verification policy. The route audit comes from a separate run. These associations cannot measure how changing the number of misses in a particular round would affect latency.

Of 889 width-two rounds, 332 have no expert fills. Sort those 332 by total distinct experts across all 40 layers, keeping chronological tie order, and form four groups of 83. The table reports medians within each group followed by the median across traces. GPU busy counts overlapping kernels once. Gate times cover the regular gate and down times cover the panel projection. The weighted sum runs separately. Copies can overlap the regular gate, so these columns should not be added.

| Warm group | Experts per layer | GPU busy µs | Gate µs | Down µs | Copy kernels µs | Copies over gate µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Highest reuse | 11.580 | 7,250.19 | 1,157.51 | 701.89 | 49.79 | 43.81 |
| Second | 12.361 | 7,270.58 | 1,196.55 | 720.22 | 50.11 | 44.16 |
| Third | 12.986 | 7,352.11 | 1,229.19 | 733.15 | 49.92 | 44.03 |
| Lowest reuse | 13.761 | 7,403.38 | 1,276.71 | 748.54 | 50.08 | 44.00 |

Across individual captures the lowest-reuse group spent 110–120 µs longer in the gate and 46–48 µs longer in down. Copy kernel time differed by less than 0.3 µs. The single-fill group had median busy time of 7.669 ms, compared with 7.328 ms for all resident and 8.320 ms for multiple fills. Different inputs, context positions and KV demand remain possible confounders.

The [v121 exclusive cost](../benchmarks/v121-verification.csv) of the width-two weighted sum was only 63.96 ms across 35,560 calls. Eliminating that launch alone has little leverage on the 8.30 s streaming gap. Preserve reuse across matching rows in any direct reduction experiment. A stronger change would reduce the cost of the main projection on both resident paths or reduce the number of verification rounds.

## v155 redistributing expert slots

[Replay](../tools/placement155.py) · [All layers and turns](../benchmarks/v155-placement.csv) · [Reproduction](../benchmarks/README.md#v155-through-v157-offline-experiments)

[Basalt PR 5343](https://github.com/jesdga95/basalt/pull/5343) prompted a test of layer-level scarcity. That change uses separate decode data and a different model profile. Qraft tested a causal alternative using only the existing calibration prior and the opening prompt counts. No third-party code or profile was imported.

For each layer, count opening assignments outside the initial resident set. Pair the highest count with the lowest within each equal-size, equal-placement pool. Transfer at most 4, 8 or 16 slots per pair. Preserve the original expert ranking, active-rank protection, 160–256 slots per layer, 13 host layers, 17,225,211,904 bytes and ordinary heat decay. Freeze the allocation before reading subsequent requests in the replay. The v126 recording has the same target draw fingerprint as v154. The zero-shift control reproduces all per-turn and per-layer fills.

| Shift limit | Slots moved | Tool input GB | Verification GB | Total GB |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 8.612 | 10.162 | 18.774 |
| 4 | 76 | 8.806 | 10.183 | 18.989 |
| 8 | 152 | 9.119 | 10.306 | 19.425 |
| 16 | 304 | 10.297 | 11.191 | 21.489 |

The smallest shift saved 22.6 MB on the last turn but increased traffic on the first three. Reject this proxy. High uncovered demand alone does not tell us the incremental benefit of another slot. These are requested bytes on recorded routes. No live speedup, PCIe timing or conclusion about Basalt's own allocator follows from the replay.
