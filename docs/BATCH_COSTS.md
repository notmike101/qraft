# Batch size and the slowest reply

[Performance history](PERFORMANCE.md) · [Price replay](../benchmarks/v56-prices.csv) · [Eight restored runs](../benchmarks/v56-saved.csv)

The [26,624-row proposal table](DRAFT_COVERAGE.md) let v55 deliver 315.50 visible tok/s across two fresh starts. It still left seed 16 under 300 once and seed 17 under 300 twice. The second reply used 133 target rounds. It had 27 single-position rounds, 19 pairs and 19 triples. Could the engine save enough time by checking more pairs when draft confidence is marginal?

## Decision and calibration

Each batch includes the pending token. The engine can check zero to seven additional proposals. The [existing decision rule](VERIFY_COSTS.md#decision-rule) scores each width using the expected number of committed tokens minus a price. It uses the seven probabilities from the current draft pass and one fixed price table for every request. Only the price differences matter.

We changed the six values passed to `--width-ms`. The marginal rate remains 250 tok/s. The v54 executable, v55 DFlash2 table, full target sampler, expert layout, KV split and rollback logic are unchanged.

The local audit ran the v55 control and then repeated it with `--audit-draws results/v56-draw.csv`. The audit replays the proposal model at all 2,131 committed positions after generation. It compares the live decisions, outputs, stops, requests and accepted lengths against the original run. Timing the diagnostic would include extra work, so the timed comparison keeps it separate.

The [replay](../tools/prices56.py) varies the last five prices in quarter-millisecond increments up to ±0.75 ms around v55. It keeps successive price increases between 0.75 and 2.25 ms per additional position. That leaves 9,947 tables. For each table, it chooses a width **before** looking at how many of the proposals matched. The match count only advances the simulated position. No answer, seed, token index or audit data enters the live decision.

To estimate elapsed time, the replay charges each width its mean round cost in the two earlier fresh starts of the same reply. It adds the estimated change in work to the previously measured streaming time. This accounts for the observed difference in expert traffic between fresh and warm requests only in the average cost. A different schedule can change the routes, transfers and time per round. The independent sensitivity check uses a historical four-turn draft audit with the v55 agent cost curve. That older audit used a different proposal configuration.

| Rule | Prices for widths 1, 2, 3, 4, 6, 8 in ms | Estimated minimum tok/s | Estimated pooled tok/s | Historical agent time saved |
| --- | --- | ---: | ---: | ---: |
| Control | 8, 9.5, 11, 12.5, 15.5, 18.5 | 293.72 | 315.50 | 0 |
| Edge | 8, 9.25, 11.25, 13, 15.5, 17.75 | 300.42 | 314.24 | −0.27% |
| Bend | 8, 9.25, 11.25, 13, 16, 18.75 | 300.03 | 316.06 | −0.25% |
| Compact | 8, 9.25, 10.5, 12.25, 15.25, 18.75 | 299.84 | 313.80 | +0.02% |

The estimated minimum uses the average time for each seed across starts. The qualification test checks each reply separately. The screen used the same prompt and six seeds as the performance target, so these estimates cannot establish generalization. The four-turn conversation is the separate workload check.

## Both orders on a restored prefix

[All 48 streams](../benchmarks/v56-saved.csv) used the same executable and restored 150,000 tokens. Each process started with a new expert cache and served six replies. We ran control, edge, bend and compact, followed by compact, bend, edge and control. The diagnostic ran after the first control. Every run reproduced the fixed token IDs, output bytes and EOS stops. Each rule matched its six predicted batch histograms in both orders. Free device memory at reply boundaries was 776 MiB.

| Rule | First pooled tok/s | Reverse pooled tok/s | Paired pooled tok/s | Median | Slowest | At least 300 | Rounds per process |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 315.28 | 319.76 | 317.50 | 316.96 | 294.93 | 9/12 | 516 |
| Edge | 318.61 | 318.89 | 318.75 | 313.97 | 304.40 | 12/12 | 510 |
| Bend | 320.64 | 320.03 | 320.33 | 315.96 | 303.01 | 12/12 | 516 |
| Compact | 317.77 | 317.81 | 317.79 | 312.67 | 300.67 | 12/12 | 518 |

**Edge** had the highest minimum in each order. Its pooled rate beat the control in the first order and trailed it in the second. Bend had the best aggregate throughput. We chose edge for the fresh trial because the minimum was the outstanding constraint.

On seed 17, edge used 17 single-position rounds and 35 pairs, compared with 27 and 19 on the control. It also used 39 batches of eight, up from 33. The total fell from 133 to 127 rounds. Across all six replies, expert transfer requests increased from 1,810.74 to 1,814.63 MB and KV requests from 510.23 to 519.77 MB per process. Changing when the draft stops can change the expert and page requests even though the committed sequence stays identical.

## Reproducing the development screen

Use Python with NumPy and assertions enabled. Run `python tools/prices56.py` from the repository root to check the published histograms, generation rates, output fingerprints, memory and transfer counts. The [input table](../benchmarks/v56-prices.csv) records the predicted changes in time relative to v55 for the four selected rules. The estimated agent changes use a historical workload. No model is required to audit the published tables.

For the local experiment, start with the six-reply restored `v55-code26` arguments described in the [proposal study](DRAFT_COVERAGE.md#reproduction). Copy the same executable to a new path for each run. Change only the value of `--width-ms` using `PRICES` and the order in `ORDER` in the [replay script](../tools/prices56.py). The separate audit appends `--audit-draws results/v56-draw.csv` to the control. Run `python tools/prices56.py export` only with the original binary archives, histories and audit logs. That mode recomputes the grid and checks the source of each measurement before writing the two tables.
