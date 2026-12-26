# When can the next draft start?

[Performance history](PERFORMANCE.md) · [Source](../tests/spec150.cu) · [Eight restored runs](../benchmarks/v50-saved.csv) · [Offline check](../tools/check50.py)

Warpwren v50 changes how two steps run after a proposal. The verifier can queue a rollback without waiting on the host before the next draft. The CPU also scores four DFlash2 candidates together. Both changes are optional. The [v49 pricing rule](VERIFY_COSTS.md), 24,576 draft rows, 248,320 target rows, sampling and expert residency policy are unchanged. A separate [CUDA gate experiment](LANE_SCALES.md) was slower and stays in the test suite.

## Ordering after a rejection

A rejected proposal leaves a valid prefix of the target batch. For example, if the first proposal in a batch of eight fails, the pending token still belongs in the context. The engine replays one position from its journal to recover the correct state. The other seven positions must never become visible to the next decode.

1. The target graph completes before the CPU reads its candidate list and samples the reply. Only the target sampler can emit a token.
2. For a partial batch, the target stream restores the convolution and index state and recomputes the committed part of DeltaNet. This work reads saved projections, the existing device token buffer and the previous bank selector.
3. A separate stream publishes the accepted feature taps and runs the next draft. The draft reads a committed prefix of immutable features. It has its own input, output and scratch buffers for these operations.
4. With `--queue-replay`, the host can submit that draft without first synchronizing the target stream. The next target run writes its bank selector and transfers staged token data on the same stream as the replay. CUDA orders those writes after the replay. The next host read still waits for the complete target run.
5. The last round, EOS and short tails still drain pending rollback explicitly. The switch requires staged graph verification, overlapping replay and queued draft publication. It excludes the draft bypass mode.

## CPU candidate scores

The [SSE2 selector](../src/selector.h) widens BF16 codebook entries by placing their bits in the upper half of an FP32 word. It forms 256 products of the predecessor row and hidden vector once for each draft position. Four matching successor values enter one SIMD register. A lane owns one candidate from start to finish. It adds its 256 products to its original logit in the scalar order. No horizontal reduction or change to tie handling is needed. The next position still depends on the winning token.

A model-free test covered 65,536 scores with unaligned inputs, mixed signs, shuffled IDs and repeated rows. On a restored 150K prefix, `--check-selector --check-list --queue-replay` compared all 58,016 live draft scores and 4,725,840 target candidates byte for byte. The comparison switches were off for timings.

## Restored prefix

One binary ran in the order shown, then in reverse order. All eight processes emitted 2,131 visible IDs across six replies and ended at EOS. Each process made 518 rounds, proposed 1,918 tokens and accepted 1,613. Verification widths, rollbacks, 855 expert fills and 95,864 KV page requests matched the saved v49 control.

| Configuration | First order tok/s | Reverse order tok/s | Pooled tok/s | Draft + commit ms/round | Target ms/round |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 309.08 | 308.52 | 308.80 | 1.5730 | 11.6421 |
| Queue replay | 308.94 | 309.00 | 308.97 | 1.5343 | 11.6660 |
| SIMD scoring | 308.97 | 308.98 | 308.98 | 1.5514 | 11.6555 |
| Both | 310.07 | 310.25 | 310.16 | 1.4988 | 11.6608 |

Counting just the last CPU wait would overstate the gain. With both switches, the commit bucket fell from 0.186 to 0.043 ms, while draft time rose from 1.387 to 1.456 ms. The two together saved about 74 µs per round. Target time rose by 19 µs. The combined setting improved pooled generation by **0.44%**. Either change alone was within the spread between the controls. Late GPU samples also varied between 1,680 and 1,710 MHz. The restored results exclude a full prefill and the slowest combined reply reached 284.20 tok/s.

Recalculate these tables with `python tools/check50.py`. The local log audit uses `python tools/check50.py saved`. It checks the binary hashes, width schedule, all sampled IDs, rendered bytes, stops, expert fills, KV requests and headroom before writing the public CSV.
