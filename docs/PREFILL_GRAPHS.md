# Releasing prefill graphs before generation

[Qualification](PERFORMANCE_GOAL.md) · [Previous panel experiment](FUSED_PANEL.md) · [Replay instructions](../benchmarks/README.md#v72-prefill-graph-lifetime)

## A 12 MiB margin can disappear

In the v71 fixed control, the driver reported 652 MiB free after a successful reply. A later verification graph check in [one process](../benchmarks/v71-exclusions.csv) found only 597.69 MiB free and stopped. Each completed run had also built target graphs to evaluate the opening. Once the target has saved the prefix, generation and prefix hits use different graph keys. Could removing those first graphs leave more room for the verifier?

The [v72 opt-in switch](https://github.com/notmike101/qraft/commit/4f8ecb49d1e289e4cb61e801bea142fad6285b1e) requires a fresh start and CUDA graphs. It runs after the engine synchronizes the opening, including the fixed prefix checkpoint copy. It checks that the graph table is populated before the decoder or journal is active, destroys those target executables, clears their keys, and samples CUDA free bytes on both sides. Draft graphs and the target's KV, recurrent state, weights and checkpoint stay live. The entire cost remains inside prefill and TTFT. The comparison changes neither the 640 MiB device minimum nor the 16 GiB host minimum.

The [four processes](../benchmarks/v72-attempts.csv) ran in opposite orders on one executable with four-chunk grouping, the v71 fused panel and the original 150K fixture. The controls keep the prefill graphs. Each process evaluated every prompt position from empty state and completed one cold and five warm replies. Setup includes the model load and tokenizer. Process time includes all six replies.

| Process in order | Model s | Setup s | Tokenize ms | Prefill s | TTFT s | Process s | Pooled tok/s | Minimum tok/s | Minimum free MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v72-retire72 | 6.418 | 9.436 | 24.372 | 126.813 | 128.160 | 148.094 | 316.913 | 300.44 | 696 |
| v72-keep72 | 6.183 | 9.085 | 23.957 | 128.490 | 129.807 | 149.387 | 314.745 | 297.61 | 652 |
| v72-keep72b | 6.050 | 8.961 | 24.836 | 128.854 | 130.172 | 149.627 | 315.792 | 300.04 | 652 |
| v72-retire72b | 6.200 | 9.232 | 25.924 | 129.668 | 130.982 | 150.940 | 314.883 | 299.93 | 696 |

All four started with 798 MiB free at the diagnostic sample. In both experimental starts the graph table held 23 executables. Destroying them took **7.626 and 5.254 ms**. The allocator reported 734 MiB free immediately before and after both destructions, a direct change of zero. At [reply boundaries](../benchmarks/v72-trials.csv), each retirement run had a minimum of **696 MiB** and each control had **652 MiB**, a repeatable 44 MiB difference. This is consistent with later reuse inside the driver. The two samples do not identify the allocator mechanism or guarantee the margin for other drivers, prompts or applications.

Retirement finished 1.293 seconds sooner in the first pair and 1.313 seconds later in the second. Mean process time was 149.517 seconds versus 149.507 for the controls. Mean prefill was 128.240 versus 128.672 seconds. Almost all of that work finishes before destruction. The [median prefill clocks](../benchmarks/v72-clock-summary.csv) were 1,365 and 1,335 MHz for the retirement arms versus 1,350 for each control. Do not assign prefill or speed gains to graph destruction from this test.

[All 24 replies](../benchmarks/v72-trials.csv) matched the earlier candidate in target IDs, rendered bytes, EOS, seeds, [width counts](../benchmarks/v72-rounds.csv), rollbacks, expert fills and KV requests. The retirement arm pooled **315.895 tok/s**, compared with **315.268** for the controls. Median rates were 313.03 and 311.11. One reply in each arm fell below 300. Warm first-token wait with retirement had a median of 0.326 ms and worst of 0.399 ms. The slowest 64-interval window was 222.70 tok/s.

**Decision.** Keep `--retire-prefill` available to test as a memory safeguard. It does not yet meet the fixed speed requirement. This experiment covered only the fixed workload. Before using it with a long coding session, verify follow-up projection, graph recapture and every generated token on all four turns. The previous qualified settings remain unchanged.

## Can six chunks fit without another transfer sweep?

The four-chunk switch serves 1,024 positions at once for independent expert products. We screened a 1,536-position layout using the [frozen expert choices](../benchmarks/v71-checks.csv), before testing the expert kernels in isolation. This [capacity calculation](../tools/window72.py) leaves attention, recurrence, the last incomplete window, the first two layers and the context limits unchanged.

The attention scratch loan has 133.03 MiB. The straightforward form of the fused panel needs 110 MiB of input and 27.5 MiB of output before lists, router scores and scratch. Moving the output into the sweep allocation would cut its permanent capacity from 91 to 85 chunks. At 150K that adds a **fourth sweep of just two chunks**. Each extra sweep costs about 5.84 GB of logical weight copies on the fixed workload.

Instead, reserve 102 MiB for regular inputs and write the 27.5 MiB activated output after it. Once the regular grid finishes, stage the short tails in the space it just released. The down product can write the first 96 MiB after that. For the shared product the same scratch above 96 MiB can hold the input transpose, shared results and output at different stages. This [arithmetic check](../benchmarks/v72-capacity.csv) leaves **425,472 bytes** in the loan after list and router storage. Four extra residuals and the six input arrays need 44 MiB in the sweep allocation, leaving 88 permanent chunks.

| Prompt | Four chunks today | Six with external output | Six with delayed tails |
| --- | --- | --- | --- |
| 150K | 269 / 195 / 121 | 269 / 189 / 125 / 2 | 269 / 192 / 124 |
| Review | 269 / 245 / 170 / 67 | 269 / 239 / 169 / 74 | 269 / 242 / 170 / 70 |

With those sweep boundaries, [replaying the route counts](../benchmarks/v72-six.csv) over the first 192,256 review positions gives 6.309 TB of logical gate and up weights with four chunks and 5.849 TB with six (−7.29%). Scheduled position slots including padding fall from 61,043,340 to 60,292,496. This is a count of tile reads including singleton chunks. It predicts neither DRAM traffic nor PCIe savings. Larger batches can introduce tail work and affect clocks, graph sizes and cache reuse. Test those costs before changing the engine.
