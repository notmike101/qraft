# Direct DeltaNet journal writes

A speculative block needs the raw input projections again whenever the target keeps only part of the block. In v50 each of the 30 DeltaNet layers wrote its projections to scratch, copied them into the journal, updated a causal convolution in place and then normalized the result. The v51 experiment writes the projection result into the existing journal. A single kernel prepares the inputs for the recurrence in scratch. The raw gate values stay in the journal for the output gate.

The switch is `--direct-journal` in `spec150`. Omit it for the previous path. The change applies to journaled verification at widths 2, 3, 4, 6 and 8 and to partial replay. Single-token generation and prompt ingestion keep their existing kernels. All experts and all 248,320 target logits remain available. The DFlash2 proposal table has 24,576 rows.

## How parallel preparation preserves the prefix

Each verification block starts with a snapshot of the last three input rows. The [preparation kernel](../src/linear.cuh) runs a block of 128 threads for each position and head. When a convolution tap falls before position zero, the kernel reads it from that snapshot. Otherwise the tap comes from the projection journal. Both inputs remain unchanged throughout verification and replay.

For example, after verifying eight positions and keeping only the first, replay reads the three snapshot rows and the first new row. The new history contains the two most recent snapshot rows and that one new row. A rejected position never supplies a tap. Only the block for the final position writes history for its head. A zero-length commit restores the snapshot directly.

The convolution expression, per-head FP32 reduction order, beta and decay expressions are unchanged. The [engine](../src/engine.cuh) still runs the recurrence in token order and uses the same two state banks. The target stream owns the scratch arrays during replay. The draft stream has its own scratch. Separate graph keys distinguish each path in both verification and replay.

Each multi-position round avoids 60 device-to-device copies and 30 preparation launches. For width 8, that is 30 × 8 × (12,288 + 64) × 4 = 11,857,920 bytes of copy payload. The projection still writes those values once and the new kernel reads the required taps. This change does not reduce expert or KV transfers over PCIe.

## Reproducing the checks

Use the [build setup](../README.md) and a local 150K fixture. Run the CPU tests and the two rollback tests before timing.

```powershell
cmake -S . -B build/live51 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/live51 --parallel 2 --target spec150 blockcost verify selector_test host_workers
ctest --test-dir build/live51 -R '^(verify|selector_test|host_workers)$' --output-on-failure
build/live51/blockcost.exe --direct-journal-rollback
build/live51/blockcost.exe --queued-journal-rollback
```

The first test compares the complete recurrent state immediately after rollback, then compares the logits for a divergent token. The second submits that token without a host wait and compares both state and logits after it. Each test includes both state banks and all prefix lengths, with empty expert directories before verification. The reference evaluates the committed tokens one at a time.

[Both rollback modes](../benchmarks/v51-rollback.txt) passed 58 cases each. Each checked 66,181,120 state bytes per case and 14,402,560 divergent logits overall. Each forced 59,932 expert loads and checked all 179,796 planes. Minimum free VRAM was 670 MiB in each run.
