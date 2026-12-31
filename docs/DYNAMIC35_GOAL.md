# Dynamic 3.5 qualification milestone

Start at `a54e4eb1821001ef8466ba342ef52b18c04121c2` on `perf/mixer-v188`. See [the initial compatibility, storage and panel evidence](DYNAMIC35.md). This is separate from the completed overnight preview trial.

**Decision after v265** — No Dynamic 3.5 Q5 profile qualifies. The [v250 M experiment](#v250--age-eviction-scores-only-around-appended-input) meets both mean prefill gates and improves follow-ups, but misses decode and quality gates. [S](#v254--native-q5_k_s-compatibility-and-rejection-screen) fixes the independent mail case while missing the review opening and throughput requirements. The [wider paging window](#v259--page-more-immutable-kv-rows-to-retain-more-experts) improves warm follow-ups but has no consistent full-session win. The [v261 hit protection trial](#v261--protect-recently-reused-prompt-pages) reaches 179.00 review and 144.22 follow-up tok/s. [Overlapping resident down products](#v263--overlap-resident-down-products-with-cold-expert-transfers) improves matched fixed, review and follow-up throughput to 291.01, 179.95 and 145.75 tok/s. Keep v223. See [remaining request budgets](../benchmarks/v254-gaps.csv).

## Objective as received

Qualify the highest practical Unsloth Dynamic v3.5 Qwen4-35B-A3B quant for Qraft on our existing RTX 3090 at 150K and 192,574-token contexts, preferably UD-Q5_K_XL. First reproduce and explain the v225/v229 quality regression using an independent trusted implementation of the exact same weights, prompts, tokenization, sampling, reasoning effort, and stopping behavior. Then implement missing quant formats and expand host-layer placement to fit Q5 without weakening context, precision, or the 640 MiB free-VRAM and existing RAM safety guards. Qualify Q5 with the full real workloads: all 4 coding review checks, no material independent quality regression against v223, and comparable or better performance (150K prefill ≤118s, 192,574 prefill ≤155s, fixed pooled decode ≥316 tok/s and each of 12 ≥300, coding review ≥190 tok/s, follow-ups including waits ≥148 tok/s). Use repeated matched controls and separate model behavioral changes from engine throughput; validate exact outputs/state for same-weight engine changes. Improve causal speculative draft acceptance and verify real end-to-end wins only after correctness/fit; predictive SSD Engram overlap optional if measurable, existing mapping default; direct native llm.asm benchmarking deferred. Preserve original weights, v223 release and existing defaults; check disk headroom, no deleting data or boot/hardware changes; keep work on research branch, tag and push every experiment including failures using bot identity, document exact weights and evidence, run clean tests, publish preview only after gates pass. If Q5 cannot meet these gates, establish a reproducible quantified blocker, keep the best verified alternative opt-in and report what is needed instead of claiming success.

## v230 — Independent tokenizer control

The original run used local llama.cpp b12973, commit 59b716523f1ba73be12a9f0f51eb4c072b7fa523, with corresponding C headers. [Reference hashes](../benchmarks/v230-reference.csv) identify binaries. The [pinned model manifest](../benchmarks/v224-layout.csv) identifies both verified v3.5 Q4 shards. The engine under test uses standalone Qraft v225/v229, with the v223 fixed and review settings. Keep reference results separate from inference qualification. Initial disk headroom was 148.99 GiB. The Q5 pair needs 40.23 GiB separately. No original files are replaced.

Use the x64 VS developer environment and `tools/ref230.ps1 -Mode tokens -Label UNIQUE` with the saved opening directory. The driver uses the b12973 API to tokenize each boundary independently with the historical prompt template. Matching an entire chat through an arbitrary default template would test a different workload. Encode typed content without interpreting embedded control strings. Only explicitly inserted specials use special token parsing. The harness compares each integer against the Qraft tokenizer. The initial DLL lookup needed explicit Windows search paths and two GGML memory symbols from ggml-base. Both attempts failed before inference and were corrected in the driver.

[All 192,574 input IDs](../benchmarks/v230-tokens.csv) match, including the reasoning-off prefix and each completed tool history group. This rules out an opening-tokenizer mismatch. It does not settle model behavior, forward arithmetic or sampling. No release.

The review reference runs a single-user independent forward pass with FP16 K and V, 256-token physical batches, a 200,960-token context, 10,496 MiB expert cache budget, full host expert and mapped PLE backing. A separate MSVC sampler reproduces temperature 1, top-20, cumulative 0.95, mt19937 seeded at 16 plus turn index, and the standard discrete distribution. Stops are IDs 248044 and 248046 with 1,536 review or 512 fixed visible tokens maximum. No draft or restored Qraft state. The driver records the first logits and sampled path locally. Only compare logits on shared history before divergence. Subsequent answers need behavioral checks. No server or hardware changes.

## v231 — Actual weight drift

Run `python tools/drift231.py` in a checkout with both verified Q4 revisions and an unused CSV destination. The scanner parses both tensor directories, verifies dimensions and block sizes, and hashes every payload and the entire first shard including metadata and padding. The v223 control digest starts with `c70ce391`, and the Dynamic 3.5 digest with `a890a0e1`. Both matched their pins. The second shard has the identical verified `419b9385` digest.

Of 911 first-shard tensors, [483 changed bytes](../benchmarks/v231-payloads.csv). Only two changed type. Of the other 481, 331 are Q8_0, 65 Q5_K, 48 Q4_K, 24 Q6_K, 11 F32 and two BF16. All 120 routed gate/up/down tensors across the 40 backbone blocks changed, along with attention projections. The 40 backbone router matrices and six layer-1 PLE tensors are byte-identical. No conclusion about the sign or magnitude of a logit change follows from a digest alone. This excludes a two-tensor model swap as a faithful explanation of the revision. It motivates the independent same-weight forward comparison. Research evidence only.

## v232 — Where the changed Q4 answers begin

This is a correctness diagnostic on the pinned Dynamic 3.5 Q4, not a speed comparison. The [draw audit](../benchmarks/v232-draws.csv) matches the v225 visible IDs and response bytes. For all 4,198 review decisions and 2,059 fixed decisions, including eight EOS draws, a second CPU sampler scanning all 248,320 logits chose precisely the ID selected by the running Qraft verifier. The verifier used the v229 Q8 panel head. Host copies and synchronization make timing unsuitable for promotion.

The [independent paths](../benchmarks/v232-comparisons.csv) used the local b12973 C API and the exact same GGUF, prompt IDs, stop rule, reasoning-off format and historical sampling. Only compare distributions where the two contexts are still identical. The first two comparisons below have zero shared generated IDs.

* Opening, seed 16. The independent answer reaches EOS after 1,314 visible tokens and meets all five cues. Qraft emits a 32-token file request and misses all five. Both sample rank two. Token 3840 (“Check”) is second in Qraft and sixth in the reference. The first top-20 sets overlap on 16 tokens. Full-vocabulary total variation is 0.403. This difference predates draft acceptance and rollback.
* Handoff, seed 19. Force the same three previous answers and actual tool feedback, checking the input at each boundary through 197,339 tokens. The independent engine asks to read files and stops after 37 tokens, missing all five checks. Qraft hits the 1,536-token limit without the requested v4-slim rollback. First-draw total variation is 0.339. This is a failure in both engines with different continuations, not a second independent four-turn session.
* Fixed, seed 19. Both start with the same two IDs and diverge on draw three. The first distributions are much closer (total variation 0.037). The [reference answer](../benchmarks/v232-reference-quality.csv) reaches the 512-token cap, recovers the key and passes integer cases and its included assertions, but fails the fractional probe. It does not reproduce the same assertion error.

[Separate code checks](../benchmarks/v232-fixed-quality.csv) on the two Qraft targets recover the key and pass 100 independent integer cases per reply in all six draws each. Five of six pass including their own assertions on each revision. The standalone fractional probe passes 3/6 on v223 and 6/6 on v225. The v225 seed-19 example incorrectly merges two disjoint intervals in a test assertion. That error is distinct from the function's behavior.

The revision changed hundreds of tensors. On identical new weights the two engines also produce different forward scores. Their different evaluation order, KV arithmetic, physical batches and caching are not isolated in this comparison. The evidence excludes a mismatched opening template and a shortlist draw error on these runs. It does not identify a faulty layer or imply either backend is an exact numerical oracle. A file request can be a reasonable continuation in other settings, but the frozen review requires an answer on that turn. Keep the original gates.

### Reproduction

Use the v230 environment. Run `tools/ref230.ps1` in a VS x64 shell with `-Mode review -Label ref230-open -Batch 256`, then modes `handoff` and `fixed` with labels `ref232-handoff` and `ref232-fixed` at batch 2048 and 8,192 MiB expert cache. The larger batches reduced reference runtime. The opening executable was built at v230, the other two at v232. SHA-256 respectively `0fe7c49ac7d82ed68d159c32d2eaf7b64a948dba82eb506d70c0c65bd3ad10ac` and `7a71d9416b4fbadf4137ae8b7014bf383fe7b947b1731bb6c86dba1d8efb02e9`. Reference elapsed time starts at the first decode call after load. Private paths, prompts, full logits and generations stay local.

Build spec150 with `-DQRAFT_DYNAMIC35=ON -DQRAFT_REFERENCE_AUDIT=ON` (tested executable `401b29c97c506baee344b7d75f2af18675cd5249d5f3b991bf40df4cc4b23404`). Follow the [panel instructions](DYNAMIC35.md) using mapped PLE and panel head enabled for q232-review and q232-fixed. Before each launch set QRAFT_AUDIT_ROOT to the absolute path of an empty results/<label>-audit directory. Run `python tools/evidence232.py export` with fresh CSV destinations. Recover per-reply files using `tests/answers150.py --gguf` on each matching first shard and score with `tools/quality232.py`. The local ref232-oldquality label holds a copy of the original v223 fixed answers.

## v233 — Native UD-Q5_K_XL fit and arithmetic

The two [Unsloth Dynamic 3.5 shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q5_K_XL) are pinned independently of v223. Free storage was about 149 GiB before and 109 GiB after the download. No files were removed. SHA-256 was checked for each complete download.

| Shard | Bytes | SHA-256 |
| --- | ---: | --- |
| 1 | 27,838,636,640 | `22db74d363c3e30d1c5d6aee2a73cecbf845cb4d072119bafe2b942cd26639a3` |
| 2 | 15,360,344,256 | `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |

Build in a separate directory with `-DQRAFT_DYNAMIC5=ON`. Only spec150 and the test reader use this layout. The separate Q4 options and the original release remain available. Keep the v223 benchmark flags, DFlash2 and target sampler. The new reader separates Q6_K token rows from the Q8_0 output and handles 96-byte Q5_1 PLE rows on the existing mapping. There is no PLE conversion or discarding of experts. The 32 early gate/up layers use the packed Q5_K kernels, and the other eight consume native Q6_K via a grouped prefill kernel with the original activation layout and a full-slot verifier. The verifier stages those two planes ahead of use and overlaps the signed down fill. All 40 down projections retain signed Q6_K. The unused native prediction layer is shape-checked. No native MTP claim.

Fixed placement permits up to 16 host layers on this experimental build. The v225 static estimate's review limit of 15 applies without window KV. The actual frozen review already permits 16 with window KV. Keep the 640 MiB device floor and 16 GiB host guard. The backend allocates immutable host backing for all experts and rotates resident banks through prefill. Decode uses the existing ranked cache and fetches misses.

### Validation and reproduction

1. Use the x64 VS environment and CUDA 13.3. Fetch with `python tools/fetch224.py UD-Q5_K_XL C:\models\Qraft-v35` on a fresh destination. Set QRAFT_DYNAMIC35_ROOT to the revision directory, QRAFT_PLE_MODE to mapped and QRAFT_Q8_PANEL_HEAD to 1.
2. Configure Ninja Release in build/d5stagec233 with the flag above and build q5_check and spec150. The measurements used an isolated source copy with matching files. Run `python tools/gold233.py RUNTIME REVISION_ROOT results/q233-gold.bin` with the pinned b12973 directory and then `build/d5stagec233/q5_check.exe REVISION_ROOT results/q233-gold.bin` on an idle GPU. The test checks 24,576 real token, PLE and head values exactly against GGML and compares 45,056 activations across eight real layer-32 expert pairs, including partial tiles. Both passed. A stale 1,168-byte staging assertion rejected the initial compile and has an explicit 1,552-byte Q5 case now.
3. Run `python tools/dynamic225.py q233-fixed-a --launch build/d5stagec233/spec150.exe` and then `python tools/agent15.py cache q233-cache-a --candidate build/d5stagec233/spec150.exe --history q223-cache-223-a @opts` with `$opts=Get-Content benchmarks/v223-agent.args`. Only the opening is replayed. Live answers receive deterministic feedback. Use separate fresh labels for repeats.
4. Run `python tools/runs233.py benchmarks/v233 q233-fixed-a q233-cache-a` with unused CSV destinations. Energy integrates sampled board power over the logged span. Cache and sweep bytes are logical counters. Neither is a direct measurement of PCIe stall time.

[Starts](../benchmarks/v233-starts.csv) · [Device and RAM](../benchmarks/v233-resources.csv) · [Fixed](../benchmarks/v233-fixed.csv) · [Review](../benchmarks/v233-review.csv) · [Code checks](../benchmarks/v233-quality.csv)

The first 150K start took 119.887 s, with 277.636 pooled tok/s and 235.144 at the slowest reply. Minimum observed CUDA free memory was 641.898 MiB. The review started with all 192,574 tokens, ended at 199,578 and used 16 host layers, versus 13 for fixed. It took 158.976 s to prefill and delivered 172.926 pooled and 127.086 follow-up tok/s. Only three of four turns passed. The speed-bound response repeated intermediate arithmetic, mentioned the time budget and reached the 1,536-token cap without naming 305 tok/s. No rubric change or retry.

All six fixed answers recover the key and pass the 100 independent integer cases. Only two preserve both fractional intervals. The strict code checker passed four complete replies. Seed 18 uses the name data in the main guard. Substituting only the allowed name original in a separate diagnostic passed all six assertions. Seed 19 has an unsupported top-level assignment and independently expects the disjoint intervals ending at 4 and starting at 5 to merge. The checker flag alone cannot distinguish unsupported syntax and wrong output. The original bytes and strict results stand.

The new weights fit on this start with less than 2 MiB above the fixed guard. That is not enough evidence for reliable operation. The review moved 60.907 GB of expert fills across 25,841 misses. First-pass thresholds and the behavioral gate fail. Keep this build opt-in. Repeat against the actual v223 executable before attributing a slowdown to kernel cost, transfer traffic or draft acceptance.

## v234 — Qualification decision

**Fail.** Keep [v223](https://github.com/notmike101/qraft/commit/a0dfad1fababf678843efca06f7ddfbdf46d40c0) and its original Q4 files. The v233 Q5 binary reads and evaluates both contexts and produces repeatable answers. It fails the absolute performance gates and the frozen review. There is no qualified Dynamic 3.5 replacement here. The prior opt-in Q4 path also misses the review (2/4). A different speculation depth cannot fix the third Q5 answer while preserving the tested target IDs and cap.

| Two independent starts per workload | v223 control A / B | Q5 A / B | Pooled or mean Q5 | Gate |
| --- | --- | --- | ---: | ---: |
| Fresh 150,000, s | 118.307 / 117.556 | 119.887 / 123.220 | 121.553 | ≤118 |
| Fresh review, s | 185.665 / 155.335 | 158.976 / 161.329 | 160.153 | ≤155 |
| Fixed generation, tok/s | 243.51 / 317.69 | 277.64 / 277.20 | 277.42 | ≥316 |
| Slowest fixed reply, tok/s | 199.91 / 302.72 | 235.14 / 234.36 | 234.36 | ≥300 each |
| Review generation, tok/s | 141.91 / 193.80 | 172.93 / 172.62 | 172.77 | ≥190 |
| Follow-ups with waits, tok/s | 113.22 / 149.49 | 127.09 / 126.82 | 126.95 | ≥148 |
| Review checks | 4/4 / 4/4 | 3/4 / 3/4 | 3/4 each | 4/4 each |

Two Q5 fixed replies out of 12 meet the unrounded per-reply gate. Q5 needs 3.55 s and 5.15 s less mean prefill, 13.9% more fixed throughput, 10.0% more review throughput and 16.6% more follow-up throughput. Its fixed CUDA low point was 641.898 MiB on both starts. Review had 909.898 MiB. Available RAM stayed above 60 GiB for the primary Q5 starts. Preserve both guards. Beyond Q5 the [layout estimates](../benchmarks/v225-residency.csv) require 18 host layers for Q6 and 25 for Q8 on review, beyond the current 16-layer planner. These are estimates, not executed models.

### Controls and variability

Run order was Q5 fixed, Q5 review, v223 review, v223 fixed, v223 fixed, v223 review, Q5 review, Q5 fixed. These are eight fresh processes without prefix restore. The first Q5 pair is v233, not two extra samples. The old executable matches the published binary hash. CLI arguments excluding per-run paths, the entire initial source history and fixed prompt IDs match across arms. Same-arm IDs, answer bytes, stop flags, round, proposal, acceptance, rollback and fallback counts matched on repeats. Both fresh v223 controls also reproduced the historical output paths. No claim of bitwise hidden-state equality across different quantizations.

The [aggregate](../benchmarks/v234-aggregate.csv) includes all starts. Mean control prefill was 117.931 s fixed and 170.500 s review. The review deltas Q5 minus v223 were −26.689 s in A and +5.994 s in B. Control A spent about 35.26 s below 50% GPU utilization in its approximate review prefill interval, including gaps of 19.2, 8.0 and 8.1 s near sweep boundaries. Control B had no such long gap. The control also went from 243.51 to 317.69 fixed tok/s. The two-start control pool was 275.70 fixed, 163.85 review and 128.85 follow-up. This variability prevents claiming a Q5 gain from the pooled comparison. The old preview remains the historical reference, not a guarantee about every fresh start.

[Utilization](../benchmarks/v234-utilization.csv) uses board samples with an approximate interval based on load and prefill duration. PCIe samples cover the process and can miss bursts. [System counters](../benchmarks/v234-paging.csv) started during the second fixed control. They cover the second review control and both last Q5 starts. They cannot prove what caused the earlier idle periods. No page cache flush, clock change, preloading or selective rerun.

### What limits throughput

* Fixed Q5 averages 4.382 visible tokens per round against 4.203 for v223. Review averages 2.007 versus 1.859. Fixed draft acceptance is 83.2% versus 83.5%, review 69.9% versus 69.2%. The different continuations prevent interpreting those differences as improvements to the draft algorithm.
* Review verification took 10.50 and 10.52 ms/round on Q5, compared with 12.00 and 8.50 ms on v223. Q5 fixed verification took 14.36 and 14.39 ms, compared with 15.74 and 11.73 ms. The fixed Q5 visible interval would need to shrink from 15.34 to at most 13.47 seconds across both starts at the same outputs. Review would need to shrink from 56.66 to 51.53 seconds.
* The review cache has 180 initial slots per layer before ranking on Q5 versus 206 for v223. It missed 25,841 versus 8,972 times per session and filled 60.91 versus 18.77 GB. Fixed fell from 223 slots to 197, with 3,313 versus 825 misses and 7.89 versus 1.74 GB. Prompt sweeps transferred 26.52 GB fixed and 31.82 GB review on Q5, versus 17.52 GB and 21.89 GB. Counters include overlapping work. No estimate of exclusive transfer time is subtracted from latency.
* For a future engine experiment, first isolate exposed demand fills and Q6 gate time with an Nsight trace on the same input and output trajectory. Only then try reusing resident groups in the Q6 verifier. For quality, evaluate a separately versioned model or prompting change on held-out data. Keep the historical sampling and current checks intact.

### Independent tasks

Use the full v221 batch and mail histories. One fresh Q5 run each, compared with the first archived v223 start with matching arguments and initial history. The batch-debugging conversation opens at 194,007 tokens. Both score 3/4 and miss the two-file edit. Wall time rises from 171.14 to 185.80 s. Email corruption opens at 195,398 tokens. The old control scores 4/4. Q5 scores 3/4 because the first tool response includes extra prose. The remaining edit, fixture and review pass. Wall time rises from 171.34 to 188.07 s. These are separate validation histories and unequal answer lengths, not a general estimate of model accuracy or a replicated speed comparison. The extra miss blocks a claim of quality equivalence.

### Reproduce

Use the v233 instructions and fresh labels in `tools/qualification234.py` order. The control is build/join223/spec150.exe with the original pinned model and no Dynamic options. Use the same v223 fixed args and agent options in both arms. For q234-batch-a and q234-mail-a replace cache and the source label with batch and hold221-batch-full, then mail and hold221-mail-full. Launch `tools/paging234.ps1` before control B's review to record system activity until mail finishes. Run `python tools/qualification234.py` with fresh output paths.

[All starts](../benchmarks/v234-starts.csv) · [Fixed replies](../benchmarks/v234-fixed.csv) · [Review turns](../benchmarks/v234-review.csv) · [Round counts](../benchmarks/v234-draws.csv) · [Resources](../benchmarks/v234-resources.csv) · [Independent checks](../benchmarks/v234-holdouts.csv) · [Independent resources](../benchmarks/v234-independent-memory.csv)

## v235 — Independent Q5 control and clean builds

Replay the speed-bound question with the same pinned Q5 in b12973. Run `tools/ref230.ps1 -Mode bound -Batch 2048 -Label ref235-bound` in the v230 environment. Force just the two preceding answers from q233-cache-a and the actual tool returns, never the third answer. Run `python tools/compare235.py`. The executable built from this driver had SHA-256 `dc4f121346985b1a315b971ad44a11ea0a840cc717ef416bb242cd6445f3f012`.

[Both engines](../benchmarks/v235-bound.csv) used 196,348 identical input IDs, seed 18, reasoning off, the historical sampler and 1,536 visible tokens before stopping at the cap. Only the first output ID, 332, was shared before divergence. The independent answer mentioned 305.351 and satisfied all four literal checks, but ended mid-sentence after repeating intermediate calculations. Qraft missed the numeric target cue. Both are incomplete. A passing cue check alone does not establish that the answer solved the task. This comparison neither proves an implementation error nor isolates a particular layer. It shows that changing the quant or backend changes answer behavior enough to affect the qualification decision.

The opt-in Q5 build now rejects incompatible experimental panels and phase aging before allocating model banks. The default build keeps rejecting raw Q6 gate planes. No scheduling, sampler or weight change to the tested profile. Build clean Release configurations with both Dynamic flags off for the default and only QRAFT_DYNAMIC5 enabled for opt235. The default CLI and spec150 built. All [11 CTest checks](../benchmarks/v235-tests.csv) passed. CUDA also reported unused staging-variable warnings in cold_gate.cuh. Both v233 arithmetic checks passed again in the clean Q5 build. These are correctness tests, not new performance claims.

Repeat v233's two fresh requests with build/opt235/spec150.exe and labels q235-fixed and q235-cache. Run `python tools/parity235.py`. [Parity data](../benchmarks/v235-parity.csv) checks IDs, bytes, seeds, EOS, speculation and rollback counts, cached and evaluated rows, review frontiers and occupancy, and KV and expert counters. These observable invariants do not constitute a bytewise dump of hidden state. The [fixed](../benchmarks/v235-fixed.csv), [review](../benchmarks/v235-review.csv) and [resource](../benchmarks/v235-resources.csv) rows are a separate guard-only rebuild check. Do not fold them into v234.

All ten replies matched the v233 observable invariants, covering 7,033 visible tokens and 787 rollbacks. Fixed prefill took 119.04 s and pooled generation reached 277.24 tok/s. Review prefill took 159.85 s with 172.93 tok/s and 127.12 tok/s including waits on follow-ups. The same speed-bound turn failed. The rebuilt profile remains research-only.

## v236 — Q5_K_M compatibility

The Q5_K_XL failure leaves a measurable question. Can a different official v3.5 Q5 layout preserve the high-precision PLE and output, keep more experts resident and meet the same behavioral gates? This is a separate target model. Use the same sampling and fixtures but do not expect identical output across models.

[Layout estimates](../benchmarks/v236-layout.csv) come from `python tools/layout236.py`. The M variant uses Q5_K for all 40 routed gate/up pairs, Q6_K for down and 30 dense Gated DeltaNet projections, Q5_K for input embeddings and Q8_0 for output. This removes the eight raw Q6 expert pairs. Q5_K_S and both smaller Q4 alternatives introduce IQ4_XS expert matrices, and Q6_K needs an estimated 18 host layers for review. The estimate covers weight allocation, the original safety reserve and updated record size. Check actual free memory after draft and graph allocations.

Fetch with `python tools/fetch236.py C:\models\Qraft-v35` using the same pinned revision and an existing verified Q5_K_XL PLE shard. Only the 27,017,822,816-byte first shard was needed. Full SHA-256 `c771c1adb2327a9948a272853e727b2e416a2e8f05b1f2dd4dfc73a9cb05db5d`. The existing 15,360,344,256-byte shard matched both manifest entries by size and full SHA-256. Both readers open it read-only by path. No rewriting, re-quantization, symlinks or duplicated payloads. Storage went from about 108 to 83 GiB free.

Build Release in build/q5m236 with only `-DQRAFT_DYNAMIC5M=ON`. Compile spec150 and q5m_check. Runtime variables are the same as v233. The new GDN reader packs the signed six-bit codes without changing block size and keeps the original FP16 scales. Each lane decodes before the FP32 FMA. Prefill groups sixteen positions and two output rows per warp. Verification consumes only the active inputs. Both feed the original convolution and state journal.

[Checks](../benchmarks/v236-checks.csv) used `python tools/gold233.py RUNTIME REVISION_ROOT results/q236-gold.bin --medium` then `build/q5m236/q5m_check.exe REVISION_ROOT results/q236-gold.bin` on an idle GPU. All 8,192 sampled input values matched the b12973 GGML CPU reader. All 14,622,720 packed GDN outputs matched raw scalar Q6_K on layers 0 and 38 at widths 1 through 8, 15, 16, 32, 240 and 256. Sentinel checks covered writes beyond each requested width. The v230 native driver now accepts an optional explicit second path after the batch size. In tokens mode using the q225-cache-a fixture, batch 2048 and the shared second file, the independent tokenizer matched every ID of the 192,574-token opening. This is a format and arithmetic test only.

## v237 — Repeated Q5_K_M qualification

**Fail.** The M variant recovered all four automated review checks and increased minimum fixed free VRAM from 641.90 to 783.90 MiB. All 12 fixed replies were below 300 tok/s. The text review also found errors the keyword checks missed. Keep this variant opt-in and preserve the v223 release.

| Measurement | M start A | M start B | M combined | Fresh v223 A / B |
| --- | ---: | ---: | ---: | ---: |
| Fixed prefill, s | 123.741 | 123.867 | 123.804 | 119.157 / 119.544 |
| Review prefill, s | 159.195 | 164.057 | 161.626 | 183.127 / 156.154 |
| Fixed pooled, tok/s | 266.15 | 265.50 | 265.82 | 210.10 / 316.51 |
| Minimum fixed, tok/s | 237.16 | 236.36 | 236.36 | 163.84 / 300.30 |
| Review pooled, tok/s | 166.78 | 166.19 | 166.48 | 148.51 / 193.59 |
| Follow-ups, tok/s | 129.38 | 128.86 | 129.12 | 115.36 / 148.57 |
| Review rubric | 4/4 | 4/4 | 4/4 each | 4/4 each |

The [two-order aggregate](../benchmarks/v237-aggregate.csv) includes every start. Each fresh request evaluates all input tokens. Q5_K_M reached 199,987 occupied tokens on both reviews. The model used 12 host layers for fixed and 15 for review. The review minimum sampled free memory was 905.90 MiB. All same-arm target IDs, output bytes, stops, acceptance, fallback and rollback counts repeated. Different model outputs explain part of the change in speculative efficiency. M committed 4.264 visible tokens/round on fixed and 2.053 on review. Verification averaged 14.58 and 11.10 ms/round respectively. The first reply is particularly expensive on fixed.

The M model's initial cache grew to 202 fixed and 187 review slots compared to XL's 197 and 180. Review misses fell from 25,841 to 24,148 per session and fills from 60.91 to 55.59 GB. Fixed misses dropped from 3,313 to 2,334 and fills from 7.89 to 5.37 GB. Neither workload improved pooled decode over XL. M needs at least 5.80 s and 6.63 s off the two mean prefills, and 18.9%, 14.1% and 14.6% higher fixed, review and follow-up rates respectively. The slowest fixed reply alone requires a 26.9% gain. Use a same-weight profile to select optimization targets.

### Behavioral validation

All review cue checks pass in the [two complete sessions](../benchmarks/v237-review.csv). Both opening and handoff reached the 1,536-token cap. The handoff ended in an incomplete JSON write request. The speed-bound answer treated a 3.874 ms four-round total as one round. The correct optimistic saving is 0.9685 ms/round before accounting for overlap. The response concluded that cache changes alone fall short but overstated the available saving. These outputs were scored, never executed. The original automated rubric remains unchanged.

The [fixed code probes](../benchmarks/v237-quality.csv) recovered the key and passed 100 independent integer cases in each of six unique responses. Five pass their own assertions and five preserve fractional endpoints. Seed 19 incorrectly expects touching intervals to remain separate. The corresponding v223 pass counts were six, five and three.

[Independent workloads](../benchmarks/v237-holdouts.csv) use the same source histories and the archived v223 A controls. M passed 3/4 on batch, missing the same two-file edit as v223. Wall time was 182.41 versus 171.14 seconds. M passed 3/4 on mail versus v223's 4/4, with 187.68 versus 171.34 seconds of wall time. Its first response contained prose after the required single tool object, just as XL's did. No repair or retry. The extra independent failure and unfinished handoff preclude a quality-equivalence claim.

### Run-order effects

The first v223 review reproduced the stall seen in v234. In the [one-second observations](../benchmarks/v237-phases.csv), approximately 31.16 s of prefill samples below 50% GPU utilization coincided with 40.91 GB of system disk reads. The active portion had 1.80 GB of reads. The immediate repeat saw roughly 3.4 MB of total prefill reads and completed 26.97 s earlier. During generation the first fixed control also coincided with page-ins. These are system counters, not file attribution or causal latency measurements. The driver samples board utilization at a different cadence. A cold prompt does not guarantee cold or warm OS pages. No run was excluded, and no OS caches were flushed.

### Reproduction

Follow v233 using the v236 model, executable, mapped PLE and Q8 panel. Use the v223 executable for ref237 labels. Use q237-cache-a, q237-fixed-a, ref237-fixed-a, ref237-cache-a, ref237-cache-b, ref237-fixed-b, q237-fixed-b, q237-cache-b in order, followed by q237-mail-a and q237-batch-a with the v234 holdout settings. All processes start independently. Start `tools/paging234.ps1 -Destination results/paging237.csv -LastReport results/q237-batch-a/agent.json` before ref237-fixed-a. Run `python tools/qualification237.py` on fresh output paths. Recover the six fixed answers from q237-fixed-a via tests/answers150.py with the M first shard and score via tools/quality232.py. B repeats the same IDs and bytes.

[Starts](../benchmarks/v237-starts.csv) · [Fixed](../benchmarks/v237-fixed.csv) · [Counts](../benchmarks/v237-draws.csv) · [Resources](../benchmarks/v237-resources.csv) · [Utilization](../benchmarks/v237-utilization.csv) · [Paging](../benchmarks/v237-paging.csv) · [Holdout resources](../benchmarks/v237-independent-memory.csv)

## v238 — Where the Q5_K_M verifier spends time

Use the v236 binary and the two v237 A manifests. Run `python tools/profile238.py fixed capture` then `python tools/profile238.py fixed report` and repeat with `cache`. Nsight Systems captured CUDA graph nodes at occupied context. Both runs reproduced the unprofiled generated IDs, cache boundaries and decoded text prefix (normalize the Windows harness CRLF). The SQLite sweep counts a copy, memset or kernel alone only where no other recorded GPU activity intersects it. The GPU union excludes gaps. Neither the summed kernel times nor the alone intervals measure removable critical-path latency.

* [Fixed reply 2](../benchmarks/v238-fixed.csv) after a fresh 150K prompt took [1,286.56 ms across recorded GPU activities](../benchmarks/v238-fixed-span.csv), with 1,165.89 ms busy. Across 74 verification rounds, Q6 GDN input projections ran alone for 182.06 ms, ahead of tiledGate at 154.50 and panelDown at 112.92 ms. Widths 6 and 8 account for 1,230 calls and 140.52 ms of that Q6 time. Reuse the existing full-precision HC panel and share loads across rows first. Even eliminating those 140.52 ms entirely would save only 10.9% of the span.
* [Review opening](../benchmarks/v238-cache.csv) after 192,574 tokens captures **only rounds 12–15** of 845, two scalar and two width-two rounds. Of the [72.06 ms span](../benchmarks/v238-cache-span.csv), 61.60 ms was busy. Expert copyPlanes ran alone for 20.34 ms, coldGate for 9.51 and Q6 for 3.47. This small window motivates checking expert traffic across a longer trace before changing cache policy. It cannot establish a whole-session bottleneck.

Keep the original profiles and SQLite databases locally. Use unprofiled sessions for any throughput decision.

## v239 — Reuse HC inputs for narrow Q6 verification

The v238 trace identified GDN projections as the largest fixed decode family. Test whether the 2048-column FP32 panel already written by the residual mixer can feed multiple rows directly. The probe preserves the packed six-bit codes and scales, lane ownership, dequantization, FMA order and reduction. There is no activation requantization or extra buffer in the proposed engine path.

Build `q5m_probe` with the same CMake profile as v236 and pass the verified model root as its sole argument. Probe SHA-256 `9cd9af5c0a62182c462b578a7d2683571c12af8130587fdfc11c32162faa5943`. [All 400 CUDA event batches](../benchmarks/v239.csv) alternate forward and reverse order eight times with 128 calls per sample. Each shape first compares every output byte to the unpacked scalar Q6 GEMV on actual layers 0 and 38 and checks untouched tail sentinels. All 2,826,240 comparisons passed across the five shapes including control. Synthetic FP32 input, standalone warm launches, packInputs outside timing. Shape 0 uses v236. Shapes 1–3 use 1, 2 or 4 rows per warp respectively. Shape 4 uses 2 rows with loop unroll 2.

| Width | Control median µs, layers 0 / 38 | Selected shape | Median µs, layers 0 / 38 |
|---|---:|---:|---:|
| 2 | 39.92 / 40.60 | 2 | 29.94 / 29.81 |
| 3 | 64.39 / 66.44 | 2 | 31.32 / 31.84 |
| 4 | 65.98 / 66.68 | 2 | 35.74 / 35.52 |
| 6 | 118.54 / 119.10 | 3 | 39.59 / 40.06 |
| 8 | 120.81 / 140.89 | 3 | 45.27 / 48.65 |

Use two rows for widths 2–4 and four for 6 and 8. Check full sessions with the actual mixer and CUDA graphs before drawing any application-level conclusion. The engine still uses v236 here.

## v240 — Opt-in Q6 verification in real Q5_K_M sessions

**Keep as a decode optimization only. No qualification or release.** With `QRAFT_DYNAMIC5M=ON`, set `QRAFT_Q6_PANEL=1` to consume the mixed HC panel at verification widths 2, 3, 4, 6 and 8. The default is still 0. The original path remains for all other cases including scalar and full prefill. This adds no persistent buffers. The harness now also accepts `--profile --profile-reply 0` for a session opening. No profiling flags were used for timing.

Build spec150 and q5m_check in a fresh Release directory as in v236. The check passed all 8,192 embedding and 14,622,720 projection values again. Run v237's fixed and frozen review commands with the same mapped PLE and Q8 head, using spec150 SHA-256 `22a306ee1142e42f06fbaf7c6e91e2081474021e129a57d16acf98c8a116d274`. Use the [exact order](../tools/compare240.py), base240 with the flag 0, panel240 with 1. Run `python tools/compare240.py LABEL` after each independent process and omit LABEL to export. Both orders are included, with no excluded starts.

| Measure | Control | Panel | Required |
|---|---:|---:|---:|
| Mean 150K prefill | 123.81 s | 122.21 s | ≤118 s |
| Mean 192,574 prefill | 163.86 s | 164.74 s | ≤155 s |
| Fixed pooled tok/s | 265.96 | 288.17 | ≥316 |
| Lowest fixed tok/s | 236.83 | 252.88 | ≥300 |
| Fixed replies ≥300 | 0/12 | 5/12 | 12/12 |
| Review pooled tok/s | 166.25 | 173.03 | ≥190 |
| Mean follow-up tok/s with waits | 128.83 | 135.27 | ≥148 |
| Automated review checks per start | 4/4 | 4/4 | 4/4 |

[Fixed](../benchmarks/v240-fixed.csv) control → panel rates were 266.11 → 288.64 and 265.80 → 287.71. Round-weighted verification fell from 14.574 to 13.342 ms. [Review](../benchmarks/v240-review.csv) rates were 166.43 → 173.10 and 166.07 → 172.96. Pooled decode rose 8.35% fixed and 4.08% review. The gains saved 0.60 and 1.25 s on average in visible generation. The unchanged prefill path varied by several seconds, so avoid crediting it to the new kernel. [Full process](../benchmarks/v240-starts.csv) wall time fell by 2.97 and 1.35 s fixed. Review wall time rose by 1.03 and fell by 2.29 s. The latter is inconclusive across orders.

[All eight replays](../benchmarks/v240-parity.csv) matched v237 A on generated IDs, bytes, stop flags, speculation and rollback counts, cache boundaries, final occupied positions and expert and KV counters. These are observable state checks, not a dump of every internal tensor. The v237 math, handoff and independent quality issues remain. [Resource samples](../benchmarks/v240-resources.csv) show ≥783.89 MiB free fixed, ≥905.89 review, ≥62.13 GiB available host RAM, active clocks 1,297–1,367 MHz, maximum 78.5 °C. Sampled GPU energy ranged from 40.67–41.56 kJ fixed and 62.18–62.71 kJ review. No change to safety guards, settings or v223.

## v241 — Independent Q5_K_M speed-bound replay

**The literal score overstates quality.** Both implementations failed the same unit conversion in different ways. The question supplies 3.874 ms of summed bank and KV activity in **four** traced rounds. Removing it could save at most 0.9685 ms per traced round under an unchanged schedule, less if overlapped. The separate unprofiled cost gap is 18.125996 − 12.983590 = 5.142406 ms per round. Even treating those four rounds as representative would cover at most 18.83% of that gap. The trace alone cannot establish that representativeness.

Qraft subtracted 3.874 ms from a single round and still passed all literal cues. The independent response applied the 1,072-round denominator from the unprofiled data to the trace, reported a value near 3.61 ms and ended with a 6.68 ms gap. It failed the gap cue. Keep historical scores unchanged and separate from this manual task failure. The same weights can fail without Qraft speculation. Different answers do not prove identical forward passes or explain every quality difference.

Use the v230 MSVC driver build with [ref230.cpp](../tests/ref230.cpp) at this revision. SHA-256 `1b3fa54274fa0fd5706cdeb950a024a9a439de0fc8473f7dfc5503e7a63754d2`. Pass the b12973 runtime, v236 medium first shard, `results/q237-cache-a-inputs results/q237-cache-a bound results/ref241-bound 2048`, then the verified shared PLE shard. The driver now validates the prefix against actual logged cached and evaluated counts for the given model. Both implementations consumed 196,375 matching IDs including the two previous visible replies and identical tool returns. Use seed 18, reasoning off, historical top-20 / 0.95 sampler and the same EOS and 1,536 limit.

[The first nine draws matched](../benchmarks/v241-prefix.csv). At zero-based index 9 the reference chose 321 and Qraft chose 488. The logits shown are from b12973 only. [Both stopped on EOS](../benchmarks/v241-bound.csv), at 1,475 visible tokens for b12973 and 1,324 for Qraft. Independent minimum free VRAM was 5,688,545,280 bytes. Run `python tools/compare235.py --medium` for the evidence. The original XL report still reproduces exactly. Reference timing is not an engine performance comparison.

## v242 — Full review opening under Nsight Systems

The v238 four-round sample was too short to motivate a cache rewrite. Profile all 845 rounds of v240's panel path after the full 192,574-token prompt. Set `QRAFT_DYNAMIC35_ROOT` to the pinned directory, then use `python tools/profile238.py opening capture`, repeat with `report`, and run `python tools/slices242.py`. The first launch lacked that environment variable, failed before inference and produced no trace. A preflight now checks it. The successful launch used a separate path. Both logs are retained locally.

[Across 829,386 activities](../benchmarks/v242-opening-span.csv), span was 10,481.34 ms and GPU busy union 9,360.63 ms. Generated IDs, text and prompt boundary matched v240 panel A. [The full kernel ledger](../benchmarks/v242-opening.csv) includes 16,080 panel and 9,270 scalar GDN calls as expected. The two ran alone for 486.55 and 251.25 ms, respectively. Expert copyPlanes ran alone for 997.86 ms and coldGate for 531.85 ms. Together this was **14.59%** of the span, well below the 41.4% in v238's different four-round window. The [first tenth](../benchmarks/v242-slices.csv) accounted for 358.17 ms and the last for 106.38 ms. Slices use equal elapsed GPU time, split intervals at boundaries and reconcile to the full union and alone totals.

The profiler left 186 slots versus 187 normally, producing 4,668 versus 4,623 expert misses, 10.746 versus 10.642 GB of fill payload. KV payload stayed at 1.593 GB. These are demand bytes from counters. Neither kernel durations nor payload counts directly measure physical PCIe throughput. coldGate also computes products. Test the existing fused schedule against separate upload on the same unprofiled v240 binary before changing cache policy.

## v243 — Reject fused Q5_K_M demand fills

Run the v240 panel binary with the frozen review, `QRAFT_Q6_PANEL=1`, and the [four-start order](../tools/compare243.py). Only substitute `--cold-gate` for `--cold-separate` in the fused starts. Check each against panel240-cache-a, allowing just that flag difference, and run `python tools/compare243.py`. In the fused arm a CTA consumes incoming rows from shared memory while writing them to the bank. The hypothesis was that both reads would save more than the added shared memory and synchronization cost.

* [Review generation](../benchmarks/v243-review.csv) slowed both times. Separate vs fused pooled 173.26 vs 171.43 tok/s (−1.05%), with mean follow-ups of 135.52 vs 134.30 tok/s. [Full process times](../benchmarks/v243-starts.csv) favored fused by 3.43 seconds on A and separate by 1.55 on B. On A, prefill alone varied by 3.36 seconds. Retain separate uploads.
* [All starts](../benchmarks/v243-parity.csv) matched v240 panel A on 5,308 visible IDs, answer bytes, stops, rollback and state counters. [All four](../benchmarks/v243-resources.csv) had 187 slots, 24,148 expert misses, 55,587,536,896 fill bytes and at least 909.33 MiB free. Neither schedule reduces the demand traffic.
* A fresh **default** Release build produced qwen SHA-256 `7c2b8e5c9f8ac9401b2e4ceac9cba7493165c9b6d3e32790ec6d552e13468ab2` and spec150 `70e3498ffecdd0dc2109873017ad9da01268f3aa3b3074eb6ba23b18c5fb2e48`. The first CTest invocation lacked the VS environment in the parent shell. Rerunning inside the developer shell passed [all 11 tests](../benchmarks/v243-tests.csv) without skips. The compiler still warned about unused staging in the nonfused coldGate template.

## v244 — Independent replays and qualification blockers

**Keep v223.** The strongest tested Dynamic 3.5 option for the frozen checks is UD-Q5_K_M with the v240 panel and separate expert uploads. It fits but does not qualify. The two independent cases were held out from kernel selection. These are repeats of v237 cases, not newly unseen tasks. The Q5 weights and samplers remain unchanged.

Run the v240 panel configuration with the v234 independent case commands, mail then batch, using `q244-mail-a` and `q244-batch-a`. Keep the same frozen histories and v223 flags. Run `python tools/heldout244.py`. [All 810 visible IDs](../benchmarks/v244-parity.csv), answer bytes, verdicts, stops, rollbacks and cache counters matched v237. [Both runs](../benchmarks/v244-resources.csv) retained ≥905.89 MiB free and ≥61.17 GiB available system RAM.

| [Task](../benchmarks/v244-heldout.csv) | Opening | v223 archived score and wall | v240 panel score and wall | Missing check |
|---|---:|---:|---:|---|
| Batch debugging | 194,007 | 3/4, 171.14 s | 3/4, 180.59 s | Both missed the two-file edit |
| Mail corruption | 195,398 | 4/4, 171.34 s | 3/4, 180.90 s | Q5 added prose after a required single tool object |

These single starts compare different responses. Do not infer engine speed from their difference. The mail regression and the manual unit error in v241 remain independent blockers even at unlimited throughput. On the same third-turn question v223 got the per-round 0.969 ms bound right but also misstated the resulting rate. At unchanged productivity the implied rate is about 231 tok/s, using (4250 / 1072) × 1000 / (18.126 − 0.9685). Match the two user-input files by SHA-256 `8e0611466c2962148e6bb6eb35604c8de78ddd67c60f44ed8a2026f28b3806c8` in ref237-cache-a and q237-cache-a. Previous answers can differ between models.

### Remaining budget and restart

Run `python tools/budget244.py` offline on the published v240 tables. [Per-reply limits](../benchmarks/v244-budget.csv) hold the output trajectory constant. Mean prefill must fall by 4.21 s fixed and 9.74 s review. Fixed generation needs 635 ms less per six-reply start on average, with the first reply alone needing 200–209 ms less to clear its floor. Review needs 2.738 s less across its four first-to-last intervals. Follow-ups need 2.38–2.42 s less including the waits. These intervals overlap and the savings cannot be added together.

1. Address the independent task failures before any promotion. A lossless engine change cannot repair the same bad response while preserving its IDs. Evaluate any changed model, reasoning or constrained sampling policy separately on fresh cases with tool parsing and numeric checks. Keep these fixtures unchanged.
2. For further lossless work, start with the v240 panel and separate uploads. Profile exposed Q6 prompt projection time during actual cold prefill. A kernel-only result is insufficient. Compare verification and transfer costs on the entire reply as in v242. A new causal proposal must save more verification time than it spends drafting while retaining exact acceptance and rollback.
3. Preserve v223 and the original GGUFs. Do not infer a hardware ceiling or a general failure of every v3.5 quant from these two Q5 profiles. No new preview is warranted.

## v245 — Full prompt traces on both workloads

Profile the verified v240 binary with panel verification, mapped PLE and separate uploads. Set `QRAFT_DYNAMIC35_ROOT` to the v236 model directory. Run `python tools/prompt245.py fixed capture`, then `python tools/prompt245.py fixed report`, then repeat with `cache`. Nsight Systems traced CUDA graph nodes with NVTX. The interval starts at draft park and ends after synchronous draft restoration. It excludes model loading, most checkpoint work and decode. Both first replies, visible IDs and prompt boundaries matched the unprofiled controls.

| Prompt | GPU union / interval | Full 256-row calls | Full Q6 time alone | All Q6 time alone / summed |
|---|---:|---:|---:|---:|
| [150,000](../benchmarks/v245-fixed.csv) | [122.559 / 122.854 s](../benchmarks/v245-fixed-span.csv) | 17,550 | 26.893 s | 26.937 / 27.797 s |
| [192,574](../benchmarks/v245-cache.csv) | [161.593 / 162.233 s](../benchmarks/v245-cache-span.csv) | 22,530 | 35.033 s | 35.152 / 36.197 s |

The original report assumed floor division for full batches. The review tail has **318** rows split 128 + 190. The corrected report checks all 751 full chunks plus both tails against all 30 GDN layers. Fixed has 585 chunks plus 240 rows. The SQLite sweep counts a kernel alone only where no other GPU kernel, memset or copy is active. This is neither a measured critical path nor an unprofiled latency guarantee. Profiles changed the available sweep capacity, so use matched uninstrumented starts for decisions.

Q6 is the largest individual kernel on both prompts. Covering the v244 gaps from full Q6 alone would require roughly 15.7% and 27.8% savings on these intervals. Test compact row reuse against an exact FP32 expansion amortized across a window. No release for a diagnostic.

## v246 — Compact versus expanded Q6 GDN prompt products

The 16-position v236 warp owns two weight rows. Try four or eight rows to reuse the same activation reads, and group neighboring blocks along the position axis to reuse a small weight stripe. Separately decode to a full FP32 plane with adjacent weights in float4. Its setup could be shared by an entire layer sweep or a short eight-chunk window. Preserve the FMA chain and XOR reduction for every lane in both families.

Build `q6_prompt` in a fresh v236 CMake configuration. Set the same model root and run `python tools/prompt246.py` with each action in order, `forward`, `reverse`, `summary`, `profile` and `counters`. [Binary and sample digests](../benchmarks/v246-inputs.csv) identify the inputs. Use the private v90 256 × 2048 activation panels at positions 38,400, 116,736 and 181,248. Only those FP32 activations come from the older model, with real Q5_K_M GDN weights from layers 2, 6 and 14. Compare against raw scalar Q6 GEMV. Each of ten arms matched 9,437,184 output words per direction with 64 intact fence words per panel. Compute Sanitizer memcheck on the profile path reported zero errors.

[Each direction](../benchmarks/v246-events.csv) used a fresh process, ten rotated orders per panel and six calls per CUDA event. Reverse flips panel and slot order. [Across the six panel-direction medians](../benchmarks/v246-summary.csv), relative to arm 0:

| Arm | Layout | Median time reduction |
|---|---|---:|
| 1 | Compact 16 × 4, linear grid | 27.47% |
| 2 | Compact 16 × 4, four-block stripe | 27.78% |
| 3 | Same stripe, unroll two weight blocks | **29.92%** |
| 4 | Compact 8 × 8 | 20.86% |
| 5–9 | Expanded, varying shape and unroll | 12.81–48.73% slower |

Arm 3 won every panel in both directions, 28.20–34.32% faster in elapsed time. Expanded products lost even before charging the 96 MiB temporary and roughly 149 µs setup (arm 10). [Nsight Compute](../benchmarks/v246-counters.csv) on the middle panel measured 332.43 vs 24.34 MB DRAM reads, 415.24 vs 213.91 million global load sectors, 34.79% vs 46.92% FMA pipe activity and no local load sectors for arms 0 and 3. Arm 1 achieved most of the time improvement without reducing DRAM reads. Do not attribute the whole gain to DRAM. No release for this replay. Integrate only arm 3 for full chunks and rerun both orders.

## v247 — Lower fresh prefill time on both long prompts

**Keep the new prompt path opt-in. No release.** Both prefill means met the time targets, with little margin on the review. All four matched pairs improved full-process wall time. Fixed and agent generation, individual fixed replies and independent task quality still miss qualification.

Build a fresh Release configuration with only `QRAFT_DYNAMIC5M=ON`. The v247 spec150 SHA-256 is `1ce9893759824491fb2dea28667d2f0ffa7ddb923ebea8864bbe440f46545585`. Use the v236 shard pair, mapped PLE and the v240 verification panel. The new setting is `QRAFT_Q6_PROMPT=1` for tile247, 0 for base247. It defaults to 0. Keep `QRAFT_Q6_PANEL=1` and `QRAFT_Q8_PANEL_HEAD=1` on both arms. Only full 256-row GDN prompt calls change. They use v246 arm 3, retaining the original packed coefficients, float4 panel, FMA order and warp reduction. No additional buffers or persistent allocations. The expanded-weight experiment remains in the probe. The integrated arithmetic check matched all 8,192 GGML embedding values and 20,914,176 projection outputs.

Run fresh starts in [this order](../tools/compare247.py) using the same v223 fixture options and frozen review history as v240. Run `python tools/compare247.py LABEL` after each and omit the label to export all tables. The shared exporter was also checked against all five v240 tables.

| [All matched starts](../benchmarks/v247-starts.csv) | Control A / B | Tile A / B | Mean control → tile |
|---|---:|---:|---:|
| 150K prefill s | 121.869 / 125.712 | 112.419 / 117.157 | 123.791 → 114.788 |
| 192,574 prefill s | 163.178 / 165.333 | 154.567 / 155.097 | 164.256 → 154.832 |
| Fixed full process s | 144.834 / 148.487 | 135.409 / 140.434 | 146.661 → 137.922 |
| Review full process s | 215.270 / 217.716 | 206.875 / 207.376 | 216.493 → 207.126 |

The reductions in prefill time were 7.27% and 5.74%. Review B exceeded 155 s by 97 ms. With just two independent starts per arm, do not assume consistent sub-155 performance. Mean cold TTFT fell from 125.29 to 116.30 s fixed and from 165.87 to 156.44 s review.

[Fixed decode](../benchmarks/v247-fixed.csv) pooled 287.19 → 288.55 tok/s. The minimum was 254.20 → 253.81 and 5 of 12 tiled replies reached 300. [Review](../benchmarks/v247-review.csv) pooled 173.07 → 173.14 tok/s, with follow-ups averaging 135.46 → 135.50 including waits. All review runs passed the four historical checks. Treat generation as essentially unchanged. [All eight starts](../benchmarks/v247-parity.csv) matched the corresponding v240 panel A generated IDs, output bytes, stop and rollback counts, cache and traffic counters. The v241 unit error remains.

[Resource measurements](../benchmarks/v247-resources.csv) show at least 783.89 MiB free fixed and 905.89 review, over 61 GiB available RAM, active clocks of 1,293–1,361 MHz and a 78.34 °C peak. Mean sampled GPU energy fell from 41.08 to 38.44 kJ fixed and 62.04 to 58.85 kJ review. No hardware changes.

### Independent replays

Run `q247-batch-a` and `q247-mail-a` as in v244 with the tiled prompt option. Export via `python tools/heldout244.py --tile`. The [810 visible IDs and eight answers](../benchmarks/v247-heldout-parity.csv) match v237 and v244. Both [independent tasks](../benchmarks/v247-heldout.csv) still score 3/4. Batch opens at 194,007 tokens with 154.45 s prefill and 171.65 s wall time. Mail opens at 195,398 with 156.31 s prefill and 176.06 s wall time. Both [sampled](../benchmarks/v247-heldout-resources.csv) at least 905.89 MiB free. These are individual reruns. Mail still adds prose after the correct JSON. Investigate the sampler boundary rather than silently truncating it.

## v248 — Why the mail answer kept going

All three engines saw the same 195,398-token opening, including the ten recorded tool exchanges. The independent b12973 driver reconstructed all boundaries and checked every ID. The v223 and v247 native audit builds reproduced their archived answer bytes after transport newline normalization and matched all generated IDs. Reasoning remained off, seed 16, historical top 20 and cumulative probability 0.95, unchanged cap and EOS handling. This is a diagnostic, not a timing benchmark.

[The first 44 visible IDs](../benchmarks/v248-mail.csv) are identical. They contain a correct single JSON tool request, including the closing fence. Every one of those draws had just one eligible token after truncation. At zero-based step 44 the first real choice was between EOS (248046) and a continuation (271). EOS ranked first in every engine. The [conditional probabilities](../benchmarks/v248-boundary.csv) below use the original sampler on the captured row, without forcing any previous tokens.

| Weights and runtime | Stop probability | Draw | Visible tokens | Historical tool check |
|---|---:|---|---:|---|
| [v223 weights, native audit](../benchmarks/v248-legacy.csv) | 79.65% | EOS | 44 | Pass |
| [Q5_K_M, native audit](../benchmarks/v248-audit.csv) | 70.52% | Continue | 431 | Fail |
| [Same Q5_K_M, llama.cpp b12973](../benchmarks/v248-draws.csv) | 76.56% | Continue | 354 | Fail |

The native full-vocabulary redraws agreed with the actual shortlist sampler on 45/45 and 432/432 draws including EOS. The independent Q5 path shared 56 draws with Qraft and also added prose. It does not use Qraft's draft or rejection path. The stop probability moved down 9.14 percentage points on the native path across models. Same-weight runtimes differ by 6.05 points here, so this does not attribute the entire difference to a particular tensor or prove forward equivalence. This conditional comparison is specific to the given prompt. Do not change the seed, silently stop after a JSON block or relabel these responses as passing. The historical quality gate remains open. No release.

### Reproduction

1. Set `QRAFT_AUDIT_STEP=44` for each diagnostic. This only saves an extra FP32 score row. Rebuild [ref230.cpp](../tests/ref230.cpp) as in v241 and pass the same runtime and two shards with `results/q247-mail-a-inputs results/q247-mail-a mail results/ref248-mail 2048` between them. Reference executable SHA-256 `b1ee341bfdfc68a9fecebd62a8c14f72614a4b5111330061023201588728f1a4`. The independent run kept at least 5,688,545,280 bytes of device memory free.
2. Build spec150 with `QRAFT_REFERENCE_AUDIT=ON` in a clean Release tree. Use `build/audit248` for the v247 configuration with Q5_K_M enabled (SHA-256 `a4c21cc8bea20468f4824f336be585934b572c481e2790102275796d401594c2`), and `build/oldaudit248` for the default model (SHA-256 `beed5a7975734e76ae5699356ca45786fc6e30fece0c75e05d407e187aa1a96f`). These are diagnostic rebuilds, not the release executables.
3. Run [mail248.py](../tools/mail248.py) with `launch` under the v247 tile environment, setting `QRAFT_AUDIT_ROOT=results/q248-native`. Run `old` with the original model and `QRAFT_AUDIT_ROOT=results/q248-legacy`. Run `compare` after all three starts. Retain private full rows and histories locally. The result compares natural draws only through their shared prefix.

## v249 — Does recent demand predict which Q5 experts to retain?

Two diagnostic runs with the v247 tile executable reproduced the original outputs, verification widths, bank and KV counters. The CPU replay reproduced all 240 fixed and 160 review layer-by-reply fill counts. Each miss requests 2,301,952 bytes. No timing inference from the audits.

| Eviction score | [Fixed fills](../benchmarks/v249-fixed.csv) | [Review fills](../benchmarks/v249-cache.csv) |
| --- | ---: | ---: |
| Current .999 retention per batch | 2,334 | 24,148 |
| Prompt mix .25 instead of .001 | 2,764 | 24,034 |
| .985 per batch | 2,481 | 20,843 |
| Second recent-use score weighted 64 | 2,384 | 20,763 |
| [Multiply scores by 1/8 at both edges of an appended input](../benchmarks/v249-appends.csv) | 2,334 unchanged by construction | 20,747 |

Test the last option in the engine. It leaves initial generation and independent samples alone. On entry to a follow-up, reduce the influence of the previous answer. On exit, reduce the influence of its bulk input. Keep every resident slot and never evict an active expert. Full clearing lost useful history (22,976 fills). [Aging the initial prior too](../benchmarks/v249-boundaries.csv) only saved 41 more fills. For the selected option 3,401 fewer fills would avoid 7.83 GB of logical requests, but only 45 fewer batches need any transfer. Overlap and the time spent on each affected layer determine actual benefit.

Reproduce with v247 tile settings. Use agent15.py cache audit249-cache-a with the frozen v223 history and add --route-trace --draw-trace. For audit249-fixed-a append --audit-prefill, --audit-experts and --audit-draws to dynamic225.ARGS with results/audit249-fixed-a-{prefix.bin,routes.bin,draws.csv} respectively. Run [residency249.py](../tools/residency249.py) with cache, fixed and append separately in a fresh output tree. See the [review](../benchmarks/v249-cache-check.csv) and [fixed](../benchmarks/v249-fixed-check.csv) capture hashes. Calibration, sizes, prior precision and workload ordering are unchanged. The sweep uses observed routes as requests only. No lookahead or route trace is needed in production.

## v250 — Age eviction scores only around appended input

With Q5_K_M and the v247 tile options, QRAFT_AGE_ON_APPEND=1 scales expert eviction scores by 1/8 on the target stream at entry to and exit from appended input. It changes no slot, projection, precision or token. Default off. A clean Release build with QRAFT_DYNAMIC5M=ON passed q5m_check (8,192 Q5 and 20,914,176 Q6 comparisons). Binary hashes in [parity](../benchmarks/v250-parity.csv) and v249 forecast validated for every turn.

| [Both orders](../benchmarks/v250-starts.csv) | Off | On | Gate |
| --- | ---: | ---: | ---: |
| Mean 150K prefill s | 116.57 | 116.73 | ≤118 |
| Mean review prefill s | 152.12 | 153.26 | ≤155 |
| [Fixed pooled tok/s](../benchmarks/v250-fixed.csv) | 287.54 | 287.07 | ≥316 |
| Minimum fixed tok/s | 253.33 | 253.28 | ≥300 each, 4/12 on |
| [Review pooled tok/s](../benchmarks/v250-review.csv) | 173.40 | 175.79 | ≥190 |
| Mean follow-up tok/s including waits | 135.74 | 140.48 | ≥148 |
| Mean review wall s | 204.453 | 204.455 | No demonstrated saving |

The experiment avoided exactly 3,401 of 24,148 review fills (7.83 GB of requested data, not a physical bus measurement). All 5,308 review IDs and 2,085 fixed IDs, answer bytes, stops, widths, rollbacks, frontier and KV counters matched v247 for every start. All four review checks passed. Follow-ups took 26.848 vs 27.760 s and 26.854 vs 27.818 s. Full-session paired changes were +2.303 and −2.299 s. Prefill varied before the first changed operation. [Sampling](../benchmarks/v250-resources.csv) recorded 1,300–1,389 MHz active clocks, 58.25–58.93 kJ per review, at least 783.89 MiB free device memory at checks and 62.16 GiB available host memory (rounded). No hardware adjustment.

The [held-out audits](../benchmarks/v250-heldout.csv) independently replayed both policies on observed routes. Mail improved by 102 fills while batch regressed by 21. [Outputs](../benchmarks/v250-heldout-parity.csv) were unchanged across all eight turns, including the extra prose on mail and missed edit on batch. Both score 3/4. These instrumented runs establish traffic and parity only. Keep optional for repeated long follow-ups. No promotion.

Use [compare250.py](../tools/compare250.py) ORDER with independent fresh starts and v247 tile arguments. Set the flag to 0 for base and 1 for fade. Run the script with a label to validate immediately and without arguments for a fresh export. For [heldout250.py](../tools/heldout250.py) repeat v247 held-out launches with q250 labels, flag 1 and --route-trace. See [resources](../benchmarks/v250-heldout-resources.csv).

## v251 — Constrain one requested object without changing the mail score

At the v250 checkpoint the API on main (82cb17b) rejected tools and structured output. Its worker samples one scalar token at a time. This research branch uses a separate speculative verifier. The opt-in probe tests the same [restricted object grammar](../src/tool_grammar.h) before target sampling and commits only target draws. Matching closing tokens are accepted exactly once. A rejected proposal cannot advance grammar state. Stop before any bonus draw or trailing output, buffer the whole object, and distinguish completion from EOS. Never apply this rule to ordinary chat.

| [Mail opening](../benchmarks/v251-mail.csv) | Tokens | Rounds | Rollbacks | Mask time | First tool check |
| --- | ---: | ---: | ---: | ---: | --- |
| Unconstrained | 431 | 168 | 68 | — | Failed again |
| Constrained | 21 | 6 | 3 | 83.44 ms | Passed |
| [Constrained width one](../benchmarks/v251-scalar.csv) | 21 | 20 | 0 | 85.40 ms | Passed |

Same Q5_K_M shards, executable, 195,398-token opening, seed 16 and historical sampler. Only the requested tool name and field names are supplied. The model filled in email.message, get_payload and decode_b. The unrestricted run reproduced the original 431 token IDs and v248 answer bytes and retained the opening failure behind the original 3/4 frozen session score. Both constrained runs matched one another byte for byte. This is one opening per setting, not a rescore of the entire session. A reporting assertion initially read the verdict record instead of its passed field. Rechecking the saved output resolved it without rerunning or changing the text.

The mask scans the full vocabulary and costs about 3.97 ms per speculative-path draw, excluding the logit copy and sort. Internal first-to-last speed was 75.62 tok/s vs 61.24 at width one. The buffered object was available at 154.866 s vs 155.750 s, including 152.985 vs 153.811 s prefill. Plain output streamed at 168.51 tok/s after first token. Different output lengths and formats preclude an engine speed claim. Free VRAM at the reply boundary was 905.90 MiB and sampled available RAM stayed above 61 GiB.

Reproduce with a clean Release tree build/q5m251, QRAFT_DYNAMIC5M=ON and QRAFT_TOOL_PROBE=ON. Build spec150 and tool_grammar. Run the latter for split escapes, UTF-8, nested values, malformed input, overshoot, capped output and accepted/rejected closing tokens. With v247 tile settings and append aging off, run [mail251.py](../tools/mail251.py) with tool, plain and one separately, then no argument and compare for fresh exports. Width one retains the drafter but makes every wider schedule dominated. No proposal was verified in this control. Only the single-request diagnostic accepts QRAFT_TOOL_SHAPE. No release, server, tool execution or hidden retries.

## v253 — Independent unrestricted Q5_K_S screen

The smaller v3.5 Q5 candidate uses a Q8 token table, Q8 GDN projections, eight IQ4_XS gate/up layers, eight Q4_K and 24 Q5_K. The [layout](../benchmarks/v236-layout.csv) suggested comparable placement to M. Its [25,898,205,792-byte first shard](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q5_K_S) left 61,612,396,544 bytes free, down from 87,510,241,280. Six range timeouts recovered. The XL lookup payload is byte-identical, verified independently and reused read-only. [Hashes and both starts](../benchmarks/v253-reference.csv) pin the exact revision, payloads and driver.

* Mail passed without constraints in b12973. All 195,398 input IDs matched. The same first 44 visible IDs as v247 were followed by EOS, with conditional stop probability 82.35% vs 76.56% for b12973 on M at the identical boundary. A single draw is not a quality distribution.
* The timing bound still failed. With all 196,375 input IDs fixed to the v241 history, the response pooled a four-round trace with a different 1,072-round sample. It reported 66.121 / 1072 as 17.431 ms per round. The applicable optimistic saving is 3.874 / 4 = 0.9685 ms per traced round. This is an independent arithmetic failure. These are reference measurements, not Qraft throughput or scores for a complete S conversation.

Run [fetch253.py](../tools/fetch253.py) on the parent of the pinned revision. An initial path construction error stopped before a model run. The v248 reference then loaded the weights but Qraft's GGUF reader rejected type 23 before tokenization. The reference-only size check now allows 136 bytes per block of 256. Build [ref230.cpp](../tests/ref230.cpp) as in v241 with /DQRAFT_REFERENCE_IQ4_XS and output build/ref253.exe. With QRAFT_DYNAMIC35_ROOT pointing to the revision, use [reference253.py](../tools/reference253.py) with mail, bound, then no argument for fresh CSV output. The same independent b12973 sampler used historical top-20, top-p 0.95, seeds 16 and 18, thinking off, original EOS and 1,536 cap. The Qraft tokenizer checked all prompt boundaries. No generation constraints. Both retained at least 5,508,190,208 device bytes free.

## v254 — Native Q5_K_S compatibility and rejection screen

Built spec150 with the experimental QRAFT_DYNAMIC5S flag. The loader verifies the expected type for each layer and uses the verified XL lookup shard. The first eight gate/up pairs use the original 136-byte IQ4_XS blocks with signed six-bit scales and the IQ4 nonlinear codebook. Layers 8–15 retain Q4_K, the remainder through layer 39 use Q5_K. The first eight down projections use Q5_K and the other backbone layers use Q6_K. During verification the IQ4_XS gate waits for both raw planes. It does not enter the affine cold-gate kernel. No precision, sample, context, expert or VRAM reserve was removed.

### Evidence

The initial build exposed an incorrect staging assertion for a Q8 embedding with Q5_1 PLE. Select the record size by the lookup layout. The next build rejected a duplicate CUDA constant declaration. Move the existing codebook before both consumers. The resulting q5s_check matched 32,768 IQ4_XS values and 24,576 embedding, PLE and head values against b12973. Across 45,056 activations the separate 256-row path, joint grouped path and direct verification path agreed, including three-row tails. A clean default Release tree built spec150, passed 11/11 CTest cases and passed tool_grammar separately. Arithmetic agreement on the samples does not establish equal logits throughout long inference.

| [One fresh start per case](../benchmarks/v254-starts.csv) | Prefill s | Wall s | Result |
| --- | ---: | ---: | --- |
| [150,000 fixed](../benchmarks/v254-fixed.csv) | 132.45 | 157.02 | 244.03 tok/s pooled, minimum 209.35, 0/6 reached 300 |
| [192,574 review](../benchmarks/v254-review.csv) | 170.20 | 220.42 | 167.97 tok/s, 132.36 including waits on follow-ups, 3/4 |
| [195,398 mail](../benchmarks/v254-heldout.csv) | 177.18 | 194.95 | 4/4 |
| 194,007 batch | 175.97 | 192.60 | 3/4, same two-file edit miss as v223 |

[Resource samples](../benchmarks/v254-resources.csv) show 12 and 15 host layers, 17.50 and 16.04 GiB of device weights, and at least 817.89 MiB device headroom. Including [both independent cases](../benchmarks/v254-heldout-resources.csv), available RAM stayed above 63 GiB. The already failing fixed replies and failed review rule out promotion. Stop this screen after the four starts. There is no claim of repeatability or speedup over another model.

The native mail opening and [independent reference](../benchmarks/v254-independent.csv) match for all 44 visible IDs and EOS, without constraints. The native review opening requested more files instead of tracing expert selection and eviction. With exactly the same 192,574 input IDs the independent runtime also asked for another tool. Their first three draws agreed, followed by different requests (read files vs search). A request for more evidence can be reasonable in live use, but it fails this frozen task. The two previous answers in the native session differ from v253's forced history. Here the model divided 3.874 ms by four correctly. Both the third and last turns reached the 1,536-token cap. The handoff ended mid-path. Retain the literal scores and separate manual findings.

### Reproduction

* Build in build/q5s254 with Ninja, Release and only QRAFT_DYNAMIC5S=ON for targets spec150 and q5s_check. Use [gold233.py](../tools/gold233.py) with b12973 runtime directory, pinned revision directory, results/q254-gold.bin and --small. Pass the revision directory and golden file to q5s_check. SHA-256 for the checker is `0e611b732b2a75f465edce6b3497c3dde7a8ed38dd80c1a231319265958365a1` and for its golden file `c4588362bb8672c355e621f195ff854520a3b38d53422325bb8ad9f544213b4f`.
* Use the v233 mapped setup with QRAFT_Q8_PANEL_HEAD=1. Invoke agent15.py cache q254-cache-a with --history q223-cache-223-a, the new --candidate and v223-agent.args. Run dynamic225.py q254-fixed-a --launch with the same executable. For mail and batch use q254-CASE-a with --history hold221-CASE-full. Run [screen254.py](../tools/screen254.py), then reference253.py review followed by screen254.py reference. Input and answer text stay local. All three reference runs used b12973 for behavior only. A separate default build compiled during the last reference run.
* [gaps254.py](../tools/gaps254.py) converts [observed lengths and rates into time deficits](../benchmarks/v254-gaps.csv). For v250 with append aging, the fixed series needs 663 ms less generation time per start on average, including about 204 ms on the slowest reply. Review needs 2.257 s less generation time and follow-ups need 1.364 s less request time. These overlap. The v250 gains already count toward these figures.

### Decision and next work

No tested v3.5 Q5 meets the complete goal. Keep the original v223 preview and defaults. The best verified experimental tradeoff is M with the v247 tile, v240 panel and optionally v250 append aging. Its independent mail and reasoning failures remain disqualifying. The [v252 isolated tool adapter](https://github.com/notmike101/qraft/blob/research/v252/docs/FORCED_TOOLS.md) is a separate branch based on main. A request-driven call constraint must never alter the unrestricted comparison.

1. Screen any newer official weights on the independent mail, cache explanation and arithmetic tasks before optimizing kernels. High impact, modest screening effort, uncertain outcome. A changed checkpoint requires fresh native qualification.
2. For M, prioritize a cheaper causal verifier for narrow rounds and a stronger draft. High potential and implementation cost. Hold sampled tokens and rollback state fixed, use the v249 traces only for offline costs, and require paired full-session savings. Filtered tool output is ineligible for the unrestricted benchmark.
3. Keep append aging opt-in. Validate its mixed effect on unseen sessions before any broader deployment. Avoid further IQ4_XS speed work until unrestricted quality warrants it.

## v255 — How much can width selection save on Q5_K_M?

Two fresh v250 diagnostics with append aging reproduced all 489 fixed and 2,585 review verification rounds, 1,596 and 2,721 accepted proposals, exact fixed prompt IDs, all 20 review input files, generated IDs, output bytes, widths, bank and KV counters. The review harness logs input lengths and files, so this particular check cannot compare review prompt IDs directly. The [fixed](../benchmarks/v255-fixed-audit.csv) and [review](../benchmarks/v255-cache-audit.csv) frame digests cover 7,393 post-run anchors. Draw files matched v249 byte for byte. These diagnostic runs are excluded from timing.

[Width replay](../tools/width255.py) only sees proposal confidence, completed rounds and draws previewed from a copy of the sampler. It scores matches after picking a width. The [fixed](../benchmarks/v255-fixed.csv) and [review](../benchmarks/v255-cache.csv) tables price the same paths twice, using per-turn mean costs from the two independent unprofiled v250 starts. Scalar prices separate actual skips. For a new skip in a turn with none, subtract that start's median observed skip saving from its width-one price. These are estimates on frozen paths. A different live path can affect cache costs, numerical decisions and later proposals.

* Cutting the marginal width penalty by 30% buys 99 more accepted proposals on review but adds 462 and 465 ms. Replacing the low-yield square root by a linear probability saves an estimated 163 and 165 ms while taking 71 more rounds. The gap was 2,257 ms.
* The best mean fixed estimate saves about 70 ms against a 663 ms gap. Tightening or relaxing the stale-tail skip separately gives at most 21.1 ms mean on [fixed](../benchmarks/v255-fixed-tail.csv) and 0.6 ms on [review](../benchmarks/v255-cache-tail.csv). Removing the .75 mass ceiling while keeping the .5 draw threshold takes 523 skips versus 285 and adds 71 review rounds. Keep the live policy.

Reproduce using the v250 fade A environments. Add `--draw-trace --choice-trace` to the agent harness with label `audit255-cache-a`. Add `--audit-choices results/audit255-fixed-a-choices.bin --audit-draws results/audit255-fixed-a-draws.csv` to the fixed executable arguments with label `audit255-fixed-a`. Build `proposal_replay` in the legacy254 build directory. With the local v249 draws and both v250 starts present, run `python tools/width255.py fixed` and repeat for `cache`. The first fixed analysis rejected unobserved skip costs before writing results. Both workloads passed with the explicit pricing rule above. No production defaults or quality scores changed.

## v256 — Index the vocabulary for one requested tool call

The optional [tool probe](../tests/spec150.cu) now accepts QRAFT_TOOL_INDEX=1. It lazily builds a [piece index](../src/tool_grammar.h) on the first constrained draw and charges that work to masking. For syntax and literal fields it tests possible leading bytes once per draw. In ordinary string state, reusable fragments have a precomputed verdict. Pieces that cross the closing quote still run the parser against the current suffix. Partial UTF-8, escapes and surrogate pairs retain their own state. The index borrows immutable tokenizer pieces for a single request. Absent or 0 keeps the original scan. This does not change the separate scalar API branch.

The diagnostic mode compared valid counts and all **5,214,720** masked float entries bit for bit on the original 195,398-token Q5_K_M mail opening. All [five starts](../benchmarks/v256-mail.csv) matched v251's seed, 21 IDs, answer bytes, stop, six rounds, 15 accepted proposals, three rollbacks, widths, frontier, expert and KV counters. The opening check passed only under the requested constraint. The unrestricted result remains a failed opening and 3/4 for the session. No rescoring, extra draw or hidden retry.

| Two fresh pairs in opposite order | Full scan A / B | Index A / B |
| --- | ---: | ---: |
| Mask including setup, ms | 85.64 / 85.83 | 19.32 / 18.81 |
| First draw to buffered completion, ms | 265.53 / 265.87 | 192.70 / 192.81 |
| Internal generation, tok/s | 75.36 / 75.26 | 103.86 / 103.80 |
| Fresh prefill, s | 152.484 / 153.435 | 154.003 / 154.022 |
| Buffered completion from request start, s | 154.387 / 155.310 | 155.832 / 155.828 |
| Process wall, s | 167.185 / 168.414 | 168.936 / 168.910 |

Masking fell 77.76% on average. The index is built **after** prefill. Both index starts had slower prefill and mean wall increased 1.123 s. No cold request win demonstrated. Keep opt-in. At reply boundaries 905.90 MiB remained free, with at least 61.39 GiB available host RAM across sampled points. No listener or hardware changes.

Build Release in build/q5m256 with QRAFT_DYNAMIC5M and QRAFT_TOOL_PROBE on. Run tool_grammar, verify, selector_test and host_workers. All passed, including comparisons across every first byte, UTF-8 splits, escapes, reserved tokens and terminal rejection. Use the v251 environment, mapped lookup, Q8 head panel, both Q6 panels and no append aging. With the v247 and v251 mail fixtures present, run [mail256.py](../tools/mail256.py) once per argument in order `check scan-a index-a index-b scan-b`, then without arguments to export. The check start executes both paths and is excluded from timings. The v255 recheck also matched all 20 archived review inputs and reproduced both CSV sets.

## v257 — Can uncertain draft rankings predict the next target draw?

A direct draw from the proposal distribution assumes the draft ranks tokens like the target. Test that assumption by perturbing the top 16 selector logits with 16 fixed Gaussian error vectors and their negatives. Each perturbed ranking samples its own 95% nucleus at the same preview quantile. Pick the most frequent token, breaking ties in favor of the original higher rank. Feed that proposal to the next selector row. The [offline predictor](../tests/proposal_replay.cpp) does this for seven rows without any future label, using a copy of the MSVC sampler and an independent noise source. Keep the original leader confidence rule for planning and the original scalar skip. No target sampler or live policy change.

[All 140 per-turn results](../benchmarks/v257-votes.csv) use the v255 paths and both v250 prices. The greedy path exactly reproduced the 489 fixed and 2,585 review rounds. The first-guess counts below compare **all** archived anchors including those a given policy would never visit. Columns all_anchor_gains and all_anchor_losses repeat across scopes. Time estimates instead follow each policy's actual simulated visits. Positive time here means extra work, the opposite sign from the CSV saving columns.

| At every eligible round | Review first guesses gained / lost | Review rounds | Added review ms A / B | Added fixed ms A / B |
| --- | ---: | ---: | ---: | ---: |
| Direct sampler preview | 182 / 328 | 2,633 | 521 / 521 | 334 / 334 |
| Voting, logit standard deviation 1 | 92 / 161 | 2,610 | 258 / 258 | 194 / 195 |
| Voting, logit standard deviation 2 | 58 / 83 | 2,589 | 27 / 27 | 30 / 29 |

Even limiting changes to low-yield rounds, the best review estimate adds about 23 ms before charging for voting. Reject the change. Build proposal_replay in build/q5m256 with the v256 toolchain, then run [votes257.py](../tools/votes257.py) with v255 inputs and the original selector codebooks. Both rankings and reuse traces matched the older replay binary byte for byte. Repeating both vote traces and recomputing the 140 exported rows gave identical results.

### Qualification decision

The pinned [Unsloth revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda) offers XL, M and S in the Dynamic Q5 family. The revision was unchanged when rechecked December 30. XL and S failed the frozen review. M passed it and met both mean prefill gates, but the [unrestricted mail boundary](../benchmarks/v248-boundary.csv) also continued in the independent runtime. A verifier preserving those exact IDs cannot repair that behavior. The [timing shortfalls](../benchmarks/v254-gaps.csv) also persist. Retain the existing release, v223 preview and opt-in M configuration. A new model revision would need separate independent quality checks before promotion. The highest-value engine work remaining is reducing target verification cost, especially routed products at wide widths and the combined expert fill and projection path at narrow widths. Use fresh profiles with the v250 residency policy before committing to a kernel redesign.

## v258 — Fixed opening and final review reply under Nsight Systems

Allow --profile-reply to select a later session reply inside --runs. Capture only the selected verification loop after the real preceding requests, without changing prompt handling or computation. [Driver](../tools/profile258.py) uses v250 fade A arguments and the same Q5_K_M panels, tile, mapped lookup and append aging. Build spec150 in build/q5m258 with QRAFT_DYNAMIC5M on. Set QRAFT_DYNAMIC35_ROOT to the v236 model directory, run `python tools/profile258.py fixed capture`, repeat with report and do the same for cache. Run `python tools/budget258.py profile` and repeat with forecast using the v249 expert recordings. Keep trace databases local.

| [Grouped GPU times](../benchmarks/v258-groups.csv) | [150K first reply](../benchmarks/v258-fixed.csv) | [192,574 last follow-up](../benchmarks/v258-cache.csv) |
| --- | ---: | ---: |
| Verification rounds | 76 | 790 |
| Activity span / busy union, ms | 1,428 / 1,278 | 10,238 / 9,127 |
| All copyPlanes + coldGate alone, ms | 287.54 | 1,494.46 |
| KV fills alone, ms | 20.29 | 195.77 |
| Resident tiledGate + panelDown alone, ms | 242.11 | 1,317.30 |
| Q6 verification panels and scalar alone, ms | 78.61 | 700.02 |

The [fixed span](../benchmarks/v258-fixed-span.csv) includes 80,225 GPU events and the [review span](../benchmarks/v258-cache-span.csv) 796,186. The earlier 283 ms fixed estimate counted only the two largest rows. The table includes all grids and streams. Alone time excludes other recorded GPU activity, does not subtract dependencies or CPU overlap and cannot be interpreted as removable latency. coldGate computes products and transfers down weights. The profiled runs matched generated IDs, output text prefix after newline normalization, stop, speculation and KV counters. The profiler left 8,101 versus 8,108 fixed expert slots and 7,469 versus 7,484 review slots. Fixed misses rose from 938 to 944 and last-turn misses including appended input from 6,709 to 6,812. No speed claim from these traces.

[Offline replay](../benchmarks/v258-forecast.csv) starts from the original calibration and prompt histogram and accounts for all active experts across the v250 review. Keeping the same 96,000 page slots but paging 192,000 immutable tokens instead of 150,000 would require another 688,128,000 host bytes for the eight layers and free the same device bytes for caching experts. Predicted capacity rises from 7,484 to 7,783 slots, cutting expert misses from 20,747 to 16,192 and requested expert bytes by 10.485 GB. This excludes the extra page traffic and initial transfer. Test live and retain only with exact state checks and repeatable request savings. Probe only, no release.

## v259 — Page more immutable KV rows to retain more experts

The Q5_K_M benchmark now accepts QRAFT_KV_WINDOW_TOKENS at 150000 (default), 160000, 176000 or 192000. This is a placement limit, **not a context limit**. With --window-kv the engine pages up to that many tokens from the initial prompt, rounded down to a complete four-token page. The existing two fully resident attention layers stay resident. The other eight retain exactly 96,000 GPU pages in total with full FP16 backing. Partial pages, later inputs, generated tokens and rollback space stay on device. The original query vectors still rank pages. Prompt indices, selection and precision are unchanged. This option has no effect on fixed 150K requests.

### Results

[Four fresh starts](../benchmarks/v259-starts.csv) in control, candidate, candidate, control order. Same binary, Q5_K_M shards, v250 append aging, 192,574-token opening, seed sequence, thinking off, historical sampling and input history. [All turns](../benchmarks/v259-review.csv) reached the same final occupancy of 199,987 and passed all four review checks per start.

| Review | 150K paging A / B | 192K paging A / B |
| --- | ---: | ---: |
| Fresh prefill, s | 148.499 / 153.301 | 152.098 / 152.642 |
| Review generation, tok/s | 176.49 / 175.71 | 177.89 / 177.98 |
| Follow-ups including waits, tok/s | 141.06 / 140.52 | 143.27 / 143.13 |
| Three follow-up requests, s | 26.741 / 26.842 | 26.328 / 26.354 |
| Process wall, s | 199.296 / 204.117 | 202.719 / 203.499 |

Pooled review generation rose 176.10 → 177.94 tok/s (+1.04%). Mean follow-up rate rose 140.79 → 143.20 (+1.71%). Median warm TTFT fell 72.7 and 64.1 ms in the two pairs. Generation saved 237 and 385 ms. Mean cold TTFT rose 152.509 → 154.192 s. Paging setup took 527–528 versus 414 ms. Whole-session changes were +3.423 and −0.618 s. The faster control also had the highest sampled active clock (1,391 versus 1,351–1,356 MHz). No repeatable cold or whole-session improvement. Keep optional. Neither a stable release nor a prerelease qualifies.

The [measured counts](../benchmarks/v259-resources.csv) reproduced the forecast in both orders. Adding 656.25 MiB of host backing increased slots from 7,484 to 7,783, removing 4,555 of 20,747 expert fills. Requested expert payload fell 47.759 → 37.273 GB, while KV demand rose 4.934 → 10.397 GB. Combined demand fell 5.022 GB (9.53%). This excludes the additional 688 MB initial KV copy and other transfers. [Device-wide NVML samples](../benchmarks/v259-link.csv) are sparse and cover the full process. Estimated RX moved in opposite directions, so they do not establish a physical PCIe reduction. Review starts used 57.92–58.37 kJ of sampled GPU energy. Minimum free VRAM at checks was 905.90 MiB for review and 783.90 MiB for fixed. Sampled host availability stayed above 61 GiB.

[Parity](../benchmarks/v259-parity.csv) covered all 5,308 review IDs, answer bytes, widths, stops, 803 rollbacks, cache boundaries and committed frontiers. Different transfer counts are intentional. Check the new expert fills against offline predictions and require identical KV counts between independent starts within each arm. This checks behavior and recorded state counters, not a dump of every internal tensor. The first long run finished successfully but the reporting script assumed a 150K backing allocation. Replaced that assertion by bounds and exact byte accounting for the logged immutable window, rechecked old runs, then processed the same saved start. No timing was discarded.

One [fixed regression check](../benchmarks/v259-fixed.csv) retained the 150K layout, 2,085 IDs, six stops and unchanged transfer counts. Fresh prefill took 116.146 s, pooled generation reached 285.38 tok/s and the slowest reply reached 254.40. One start cannot establish the 12-reply gate. Independent [mail and batch rechecks](../benchmarks/v259-independent.csv) preserved [all 810 IDs and answer bytes](../benchmarks/v259-independent-parity.csv), with [unchanged resource floors](../benchmarks/v259-independent-resources.csv). Both scores remain 3/4, including the unrestricted mail continuation and missed batch edit. These are repeated fixtures, not newly unseen tasks. The default compile overlapped part of the independent audit, which is excluded from timing comparisons.

### Reproduction and next decision

Build Release with QRAFT_DYNAMIC5M enabled in build/q5m259. Run q5m_check with the pinned v236 directory and reference (8,192 Q5 and 20,914,176 Q6 matches). The native verification, host worker, selector and extended [page tests](../benchmarks/v259-fifo.csv) passed, including 18 suffix relocation cases through 262,144 capacity and 2,949,120 full page comparisons to CPU results. A separate clean build with the flag off produced qwen and spec150 and passed [all 11 regressions](../benchmarks/v259-tests.csv). The existing unused staging warning in cold_gate.cuh remains.

Repeat the v250 fade commands with the new executable and [compare259.py](../tools/compare259.py) ORDER. Set QRAFT_KV_WINDOW_TOKENS to 150000 for base and 192000 for long. Use the original q223-cache-223-a history and v223-agent.args. Run the checker with each label and then without arguments. Run long259-mail-a and long259-batch-a with the corresponding hold221-CASE-full histories and no trace or tool constraint. Use [heldout259.py](../tools/heldout259.py) with the archived v250 route captures and v247 outputs. No future route enters inference.

Next, measure logical page reuse per attention layer before changing capacity again. Recovering the extra 5.46 GB of page requests without surrendering the new expert slots could improve follow-ups. That opportunity alone cannot close the fixed or review gaps. Keep the v250 flags as the comparison point and preserve the v223 release.

## v260 — Which KV pages are worth retaining?

Two fresh [fixed](../benchmarks/v260-fixed-150000-audit.csv) and [review](../benchmarks/v260-cache-192000-audit.csv) diagnostics reproduced v259's generated IDs, answer bytes, stops, widths, rollback counts, attention and expert misses. The version 2 trace includes physical cache sizes, logical pages before slot remapping, initial ordering and actual batch widths including appends. No trace feeds generation. The original uniform fixed format remains available. The 32 MiB recording buffer leaves at least 751.89 MiB at checks. Exclude both diagnostics from speed comparisons.

[Replay](../tools/pages260.py) protects every page in use by this batch. A hit can also protect an older page for a specified number of subsequent batches. New loads get no protection until reused. Scan the usual FIFO candidate range and relax only the extra protection if this range has too few victims. The slot and page counts stay fixed. In the GPU-oriented variant the fallback condition uses an upper bound on required fills that counts duplicate misses separately. Actual fills still coalesce duplicate requests.

| Requested pages | [Fixed](../benchmarks/v260-fixed-150000.csv) | [Review](../benchmarks/v260-cache-192000.csv) |
| --- | ---: | ---: |
| Actual FIFO, reproduced per turn and layer | 56,723 | 1,269,164 |
| Already requested in this session | 16,716 | 1,006,446 |
| Protect hits for 32 batches | 50,940 | 1,076,380 |
| Protect hits for 64 batches | 47,035 | 1,050,062 |
| Protect hits for 128 batches | 44,328 | 1,071,681 |
| Full LRU by batch, ties by slot | 42,967 | 1,018,454 |
| 64 batches with conservative fallback | 47,035 | 1,051,314 |

The review's layer 6 had the most misses (209,520), while layer 2 had the fewest (57,002). The [fixed](../benchmarks/v260-fixed-150000-bound.csv) and [review](../benchmarks/v260-cache-192000-bound.csv) conservative forecasts save 79.36 MB and 1.785 GB of requested pages respectively. Test this simpler version before considering a full recency sort. These estimates do not account for bookkeeping time or establish a physical bus reduction. Diagnostic only, no release.

Build spec150 in build/q5m260 with the v259 options. Repeat v259 long A as trace260-cache-192000 with --route-trace --page-trace and trace260-fixed-150000 with --audit-experts and --audit-pages pointing to results/LABEL-routes.bin and results/LABEL-pages.bin. Run `python tools/pages260.py cache 192000 export` then replace export with bound. Repeat both commands with fixed 150000. The fixed prompt still pages only 150,000 tokens.

## v261 — Protect recently reused prompt pages

QRAFT_KV_PROTECT_HITS=1 in the Q5_K_M benchmark grants 64 batches of protection to a resident page on a hit. A load alone gets no protection. One timestamp per potential slot plus one counter per paged layer uses 640,032 bytes of extra device storage. The resolver always protects every hit in the current batch. If too few victims remain in the scan range for the conservative miss bound, it drops only the additional age protection for that batch. Duplicate misses still fill once. The default is off. This changes victim selection only. No earlier position, selected expert, precision, sampler draw or speculative state is omitted.

### Matched independent starts

[Eight fresh starts](../benchmarks/v261-starts.csv) use the same executable, v259 long flags and frozen v223 histories and sampling. Hit then FIFO, FIFO then hit for review. Reverse those orders for fixed. The live counters reproduced all v260 turn forecasts for each arm. The [output checks](../benchmarks/v261-parity.csv) matched all v259 IDs, answer bytes, stops, proposal and rollback counts, widths, expert traffic and cache frontiers. The four-turn review grew from 192,574 to 199,987 occupied tokens and passed all four checks every time.

| Measured result | FIFO A / B | Protected A / B |
| --- | ---: | ---: |
| [Review generation](../benchmarks/v261-review.csv), tok/s | 178.02 / 177.95 | 179.19 / 178.81 |
| Follow-ups including waits, tok/s | 143.35 / 143.27 | 144.39 / 144.06 |
| Three follow-ups, s | 26.313 / 26.328 | 26.124 / 26.183 |
| Review prefill, s | 152.733 / 153.103 | 150.232 / 153.217 |
| Review wall, s | 203.641 / 204.119 | 201.660 / 203.690 |
| [Fixed generation](../benchmarks/v261-fixed.csv), tok/s | 287.12 / 288.20 | 287.96 / 287.83 |
| Fixed prefill, s | 116.258 / 115.828 | 115.926 / 115.449 |
| Fixed wall, s | 139.044 / 138.944 | 138.870 / 138.597 |

Review generation pooled 177.99 → **179.00 tok/s** (+0.57%). Generation time fell 194 ms and 143 ms. Mean follow-up throughput rose 143.31 → **144.22 tok/s** (+0.64%). Mean cold TTFT fell 154.710 → 153.518 s. Mean median warm TTFT fell 2.006 → 1.989 s. The rule first runs after prefill, so it cannot explain the large prefill swing in A. The two candidate active clock means were 1,373 and 1,350 MHz versus 1,352 and 1,351 in controls. Both review walls improved, with only two pairs and substantial unrelated variation. Fixed generation moved in opposite directions, pooling 287.66 → 287.89 tok/s. Each arm passed only 4/12 unrounded reply gates. The protected minimum was 254.62 tok/s.

[Resource counters](../benchmarks/v261-resources.csv) show 1,269,164 → 1,051,314 requested review pages (−17.16%, 1.785 GB saved) and 56,723 → 47,035 fixed (79.36 MB saved). Review expert requests stayed at 16,192 fills. [Whole-process NVML samples](../benchmarks/v261-link.csv) moved in opposite directions and cannot establish actual bus savings. Both protected reviews used about 58 kJ of sampled GPU energy. Minimum free VRAM at checks was 783.89 MiB on fixed and 905.89 MiB on review. Sampled host availability exceeded 61 GiB for all eight timing starts.

### Independent validation and decision

[Two additional diagnostic runs](../benchmarks/v261-independent.csv) checked the original 195,398-token mail and 194,007-token batch histories. CPU replay matched each layer and turn of the new policy and reproduced all previous per-turn FIFO totals from the same logical page sequences. [Page loads](../benchmarks/v261-independent-pages.csv) fell 203,031 → 162,045 for mail and 100,281 → 86,016 for batch. All 810 output IDs and answer bytes matched. Both still score 3/4, including the unrestricted mail continuation and missed batch edit. These are rechecks, excluded from speed comparisons. The separate default compile overlapped part of the diagnostic work.

Use the v259 build procedure in build/q5m261. The [GPU page test](../benchmarks/v261-fifo.csv) checked 5,898,240 full pages, directory mapping, fallback behavior and hit timestamps against CPU simulation. All four targeted tests and all [11 fresh default-build tests](../benchmarks/v261-tests.csv) passed. The existing unused staging warning remains. Run [compare261.py](../tools/compare261.py) ORDER with QRAFT_KV_WINDOW_TOKENS=192000, v250 fade settings and QRAFT_KV_PROTECT_HITS set to 0 for base and 1 for hit. Check each label immediately, then export without arguments. For mail and batch use the hit environment, --route-trace --page-trace, hold221-CASE-full and trace261-CASE-192000 labels. Run [heldout261.py](../tools/heldout261.py).

Keep this as an opt-in review improvement only. No release or preview while the Q5 quality and generation gates remain open. The remaining mean generation gaps are 1.715 s on review and 0.642 s on fixed. Prioritize the v258 routed gate and down products next. Even eliminating all the isolated fixed opening KV fill time in that trace would recover only about 20 ms.

## v262 — Specialize narrow Q6_K down projections

Width two accounted for 12,880 of 22,440 batched down products on the [last review turn](../benchmarks/v258-cache.csv), with 242.4 ms of exclusive time. Width three added 102.6 ms. Each token selects eight distinct experts, so a width-two leader can own at most two routed outputs. Could eliminating unreachable paths and raising occupancy reduce the cost? The [CUDA probe](../tests/narrow_down.cu) uses the original panel dispatch as control, removes triples and quads for two positions, and uses the existing three-route specialization for three positions. Four register budgets per width. No change to live dispatch.

Two processes ran the v236 Q5_K_M weights with seeded FP32 inputs. [Thirty-two distinct generation rounds](../benchmarks/v262-panels.csv) sampled four disjoint strata per case, width and process across both v260 histories. Each used all 40 layers and the real ordered top-eight selections. The probe verified every peer against the actual IDs, including 1,385 three-way leaders. It compared all routed and shared outputs including poisoned spare space against the original kernel before timing. Every candidate matched bit for bit. Minimum sampled free VRAM was 14,322 MiB. This isolates resident down products, with no expert transfers, gate work or sampling.

Each of [480 events](../benchmarks/v262-events.csv) covers three 160-launch graph replays. After two warm-ups the order alternated over twelve passes. Each cell below gives the median percentage change across [eight comparisons](../benchmarks/v262-orders.csv) of six-event medians, split by seed, workload and order. Negative is faster. Counts are comparisons won.

| Width | 96 registers | 80 registers | 72 registers | 64 registers |
| --- | ---: | ---: | ---: | ---: |
| 2 | −0.064% (6/8) | +1.915% (0/8) | +1.188% (0/8) | +7.793% (0/8) |
| 3 | −0.627% (8/8) | +1.800% (1/8) | +6.044% (0/8) | +29.069% (0/8) |

[Nsight Compute](../benchmarks/v262-compute.csv) sampled layer 23 on the first review panel of each width. At width two the 80-register arm raised achieved occupancy from 36.46% to 44.66% while long-scoreboard stalls rose from 27.60% to 32.48%. At width three the same changes were 37.23% → 43.89% and 26.13% → 35.44%. The [compiled stack](../benchmarks/v262-resource.csv) grew to 120 bytes for the 64-register width-three arm. At 96 registers the width-three specialization eliminated a 24-byte stack and executed 8,786,432 warp instructions versus 8,814,592. Individual profiled timings do not replace paired events.

**Decision.** Reject the lower register budgets. Keep the width-three specialization as a probe. Multiplying its fractions by v258 exclusive time suggests 0.06–1.77 ms saved on the last review reply and 0.006–0.039 ms on the fixed opening. This estimate assumes no changes in overlap. It is too small to justify full starts alone. This probe establishes no application gain and qualifies for neither a release nor a preview. Next investigate reducing the number of expensive target rounds or overlapping cold expert work. Keep v261 opt-in.

### Reproduce

Use the v261 build environment with QRAFT_DYNAMIC5M=ON in build/q5m262. Build target narrow_down. The v260 private route files and identity logs are prerequisites. With fresh destinations run python tools/narrow262.py extract. For seeds 262 and 263 separately, check idle GPU and at least 64 GiB available RAM, then run build/q5m262/narrow_down.exe MODEL_ROOT results/panels262-SEED.bin SEED with stdout redirected to results/narrow262-SEED.csv. Run python tools/narrow262.py report. Both seeds are synthetic activation seeds for this probe only.

Use the same executable and seed 262 with one trailing argument (1 then 2) under ncu.bat --profile-from-start off --kernel-name-base function --kernel-name panelDown --launch-count 4 --metrics METRICS --export FILE. Use the seven counter names from v262-compute.csv after its first three columns, joined with commas. Export each report with --import FILE.ncu-rep --page raw --csv --print-units base to results/ncu262-five.csv and results/ncu262-raw.csv respectively. The initial export used an unsupported --units flag, corrected on the saved report. Redirect cuobjdump --dump-resource-usage on the probe to results/v262-resource.txt, then run python tools/narrow262.py profile. Existing unused-variable compiler warnings remain.

## v263 — Overlap resident down products with cold expert transfers

The v261 verifier waits for gate/up and down weights from every missing expert before launching any down products. Resident activations and down weights are already independent of these misses. Can they advance while the second stream finishes its work?

Set QRAFT_OVERLAP_COLD_DOWN=1 on a QRAFT_DYNAMIC5M build with --cold-separate and --panel-down. This setting is off by default. [The engine](../src/engine.cuh) reuses the existing fork after route selection. On the main stream, both tiledGate and panelDown use the filtered resident leader table. All shared work stays on that stream. On the second stream, [coldDownQ6](../src/cold_down.cuh) follows the existing uploads and coldGate. It reads the same one or two leaders per missing expert, including the duplicated third index for a three-way group. It scatters to disjoint routed slots with the original signed Q6_K FP32 operation and reduction order. Join before the weighted sum and reuse of the directory or activation storage. All eight routed experts still execute. No new persistent allocation, precision, sampler, speculation, prompt, scalar or eviction changes.

### Predicted opportunity

[The v258 timelines](../benchmarks/v263-timeline.csv) contain 32.05 ms on fixed reply zero and 107.87 ms on review reply three where existing down work could fit into a late cold branch. Per layer take the smaller of the original panel duration and the positive cold lag. This optimistic estimate assumes unchanged scheduling and zero cost for the missing-expert down kernel.

[The two-stream graph test](../tests/cold_gate.cu) uses synthetic scores and packed weights. Mode 0 runs all gates after gate/up copies, mode 1 uses the separate cold gate and joins before down, mode 2 joins after down. The [78 checks](../benchmarks/v263-guards.csv) cover widths 2, 3, 4, 6 and 8 with 0, 1, 2, 4 and 8 misses, plus 64 misses at width eight. All outputs, guards and three planes in each new slot matched. [Six graph replays per event](../benchmarks/v263-events.csv), eight passes in alternating order. The [median](../benchmarks/v263-probe.csv) extra cost on hits ranged from 1.2 to 2.2 µs. With a single miss the saving ranged from 13.0 to 48.6 µs. Some larger miss counts regressed. The synthetic gate layout and thermal conditions differ from a live run.

[Repricing the measured route distribution](../benchmarks/v263-weighted.csv) yielded 49.5 ms potential fixed savings across all six replies, 99.5 ms for review generation and 164.6 ms on appended review inputs. This uses v249 demand, the v261 capacity and heat rules, reproduces every turn's miss count and linearly interpolates median differences with a cap at eight misses. The width-two review estimate alone was a 30.9 ms loss. No recorded demand enters inference.

### Matched requests

[Eight fresh processes](../benchmarks/v263-starts.csv) used the same executable with v261 protected settings. Run split then base, base then split on fixed and reverse those orders for review. Each fixed start had one fresh evaluation and five prefix hits. All [parity checks](../benchmarks/v263-parity.csv) matched v261 on request settings, output IDs and bytes, stops, widths, rejections, bank and page counts and cache boundaries. All four [review](../benchmarks/v263-review.csv) checks passed on every start through 199,987 occupied tokens. The [fixed replies](../benchmarks/v263-fixed.csv) kept the historical seeds and sampling.

| Measurement | Control A / B | Overlap A / B |
| --- | ---: | ---: |
| 150K prefill, s | 113.130 / 114.099 | 112.328 / 114.820 |
| Fixed generation, tok/s | 288.72 / 288.15 | 291.66 / 290.37 |
| Fixed process, s | 136.524 / 136.874 | 135.253 / 137.551 |
| 192,574 prefill, s | 150.803 / 152.832 | 152.268 / 152.182 |
| Review generation, tok/s | 178.98 / 178.90 | 179.87 / 180.04 |
| Follow-ups including waits, tok/s | 144.11 / 144.22 | 145.66 / 145.85 |
| Three follow-ups, s | 26.174 / 26.154 | 25.896 / 25.862 |
| Review process, s | 201.309 / 203.947 | 202.945 / 203.033 |

Pooled fixed generation rose 288.43 → **291.01 tok/s** (+0.89%), saving 72 and 55 ms. Six of twelve replies reached 300, up from five. The minimum rose 253.96 → 258.70. Review rose 178.94 → **179.95 tok/s** (+0.57%), saving 147 and 187 ms. Mean follow-ups improved 144.17 → **145.75 tok/s** (+1.10%), saving 278 and 292 ms with waits. Median warm review TTFT fell 33 and 40 ms. Mean cold TTFT was 115.11 → 115.07 s fixed and 153.59 → 153.99 s review. The setting operates after prefill. Wall times changed direction on both workloads. Mean review process time **increased 0.36 s**. There is no repeatable cold or whole-process gain.

[Resource samples](../benchmarks/v263-resources.csv) showed at least 783.89 MiB free at the device checks and over 61 GiB available RAM. Active clock means span 1,330–1,366 MHz. Mean sampled GPU energy was 38.22 → 38.19 kJ fixed and 57.97 → 57.94 kJ review. [Device-wide PCIe samples](../benchmarks/v263-link.csv) cover entire processes. Requested traffic was identical in both arms. This change targets concurrent execution.

### Nsight Systems

Two separate profiles cover fixed reply zero, with the same output digest and 8,101 slots in both. The profiler reduced capacity from 8,108 slots, adding six misses (944 instead of 938). These two starts are excluded from application timing.

| [Paired expert intervals](../benchmarks/v263-fixed-forks.csv) | Control | Overlap |
| --- | ---: | ---: |
| Batched layer calls | 2,880 | 2,880 |
| Resident down concurrent with gate/up copy, ms | 0 | 34.18 |
| Added cold down kernel, summed ms | 0 | 7.57 |
| Sum from first branch start to last dependency finish, ms | 593.82 | 566.33 |
| GPU busy union, ms | 1,288.14 | 1,262.79 |
| Complete profiled GPU span, ms | 1,438.51 | 1,421.18 |

The [control](../benchmarks/v263-fixed-base.csv) and [candidate](../benchmarks/v263-fixed-split.csv) ledgers separate total from exclusive duration. The 34.18 ms intersection measures overlapping kernel activity, not necessarily useful transfer in every cycle. The **27.48 ms** reduction across the expert regions includes 18.20 ms at width eight and 6.74 ms at width six. The [control span](../benchmarks/v263-fixed-base-span.csv) and [candidate span](../benchmarks/v263-fixed-split-span.csv) differ by 17.33 ms across the entire first reply. One paired trace supports the mechanism only.

### Independent checks and decision

[Mail and batch](../benchmarks/v263-heldout.csv) reproduced all [810 output IDs and answer bytes](../benchmarks/v263-heldout-parity.csv) and the v261 protected counter traces. Both unrestricted scores remain 3/4. Mail continued after the request and batch missed the two-file edit. The [diagnostic starts](../benchmarks/v263-heldout-resources.csv) overlapped CPU compilation of a separate default tree and are excluded from the speed comparison. The four targeted tests and [11 clean default tests](../benchmarks/v263-tests.csv) passed. The existing unused coldGate staging warning remains.

Keep this switch opt-in on Q5_K_M. Both orders improved generation and warm follow-ups with identical results. Neither stable nor preview qualifies. The remaining mean deficits are **0.565 s** across the six fixed generations, **1.558 s** on review generation and **0.393 s** across the follow-up requests. The review and follow-up deficits overlap. An engine preserving the same token IDs cannot fix the unrestricted model behavior. Keep v223. Next measure whether more reuse across adjacent eight-position groups can reduce known-input waits, and prioritize changes to the number or cost of target passes for the larger generation gap.

### Reproduction

1. Use the pinned v236 Q5_K_M model root and shared XL PLE with the existing VS 2022, SM86 and CUDA 13.3 toolchain. Configure Ninja Release with -DQRAFT_DYNAMIC5M=ON. Use build/q5m263 for spec150, verify, host_workers, selector_test and kvfifo, and build/cold263 for cold_gate. Run cold_gate.exe --project with stdout to results/v263-panel.csv and stderr to results/v263-words.log. Use fresh destinations. Run [overlap263.py](../tools/overlap263.py) with v258 SQLite captures and [weight263.py](../tools/weight263.py) with v249 and v261 local inputs.
2. Set QRAFT_DYNAMIC35_ROOT to the model root, QRAFT_PLE_MODE=mapped, QRAFT_KV_WINDOW_TOKENS=192000, QRAFT_Q8_PANEL_HEAD=1, QRAFT_Q6_PANEL=1, QRAFT_Q6_PROMPT=1, QRAFT_AGE_ON_APPEND=1 and QRAFT_KV_PROTECT_HITS=1. Set QRAFT_OVERLAP_COLD_DOWN=0 for base and 1 for split. No timing runs overlap other work. Check for an idle GPU, at least 23,000 MiB of free VRAM and at least 64 GiB of available RAM before starting. Keep the in-run 640 MiB and 16 GiB guards.
3. Follow ORDER from [compare263.py](../tools/compare263.py). For fixed use python tools/dynamic225.py LABEL --launch build/q5m263/spec150.exe. For review use python tools/agent15.py cache LABEL --candidate build/q5m263/spec150.exe --history q223-cache-223-a with the arguments in benchmarks/v223-agent.args. Run compare263.py LABEL immediately after each and then with no label once to export. For the two independent sessions use agent15.py CASE q263-CASE-a with --history hold221-CASE-full, the same binary, candidate settings and agent arguments. Run [heldout263.py](../tools/heldout263.py).
4. On the recorded binary use python tools/profile258.py fixed capture base then report in place of capture, repeat for split, then python tools/trace263.py fixed. Keep diagnostic runs separate. Public CSV files contain measurements and digests. Private histories, binaries and full captures stay local.

## v264 — Reuse across known inputs

The three appended tool inputs used about 5.65 s in v263 A. To reach 148 tok/s across the three follow-ups we need about 393 ms more savings on average, including generation. Two hypotheses were tested offline on the v249 Q5_K_M review route stream with v263 capacity and heat settings. No observed route feeds a live decision. No new hardware timings here.

### Widening known groups

[Coalesce](../tools/known264.py) adjacent groups of eight positions for expert lookup only. Keep the last logit-producing group and the entire verification path unchanged. Apply heat updates in original order, protect the union of active experts and allow each four-way leader one read of each of the three packed matrices. The width-eight replay matched the v263 miss and call totals per turn, width and phase. An initial check separated the final eight-position tail on turn three but compared it to an input total that included the tail. Combining the two for validation resolved the discrepancy.

| [Maximum grouped positions](../benchmarks/v264-groups.csv) | Four-way leaders on 2,088 bulk rows | Logical weight GB | Bulk misses | Layer calls needing fills | Most simultaneous experts on one layer |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 389,275 | 896.09 | 5,287 | 3,671 | 58 |
| 16 | 325,182 | 748.55 | 5,215 | 2,850 | 93 |
| 32 | 274,950 | 632.92 | 5,081 | 1,976 | 127 |
| 64 | 241,463 | 555.84 | 4,894 | 1,311 | 155 |

Width 16 removes 16.5% of leader reads but only 72 bulk misses. At width 32, 263.17 GB fewer logical reads could matter. Physical DRAM savings, lost overlap when fills cluster, state serialization, attention work and register pressure are unknown. Even width 16 exceeds the current 64-bit route mask and miss list. Wider groups remain a research candidate, not a drop-in change. This replay assumes the same activations and routes. The observed maximum of 155 is not a safety guarantee for future inputs.

### Recalling earlier tool inputs

[Score transition replay](../tools/phases264.py) holds capacities, initially resident experts, model and demand fixed. It reproduced the control per layer against the existing simulator, with the same 16,192 observed fills. For perspective only, evicting based on the furthest next use with future knowledge takes 7,022 fills. The [separate allocation screen](../benchmarks/v264-capacity.csv) kept heat fixed and varied allocation by depth or opening histogram. The best total was 16,048 fills.

[All 45 score variants](../benchmarks/v264-phases.csv) include entry and exit decay, prior input or response scores, initial prompt frequency, credit for new misses, repeated-hit weighting and decay within phases. The input candidate retains a separate snapshot of 40 × 256 FP32 scores after each appended input. Enter the next input with 1/16 of current heat plus 1/4 of the previous snapshot, initially zero. Exit with the usual 1/8 scaling after saving the unscaled scores. No per-token change. It gave the fewest misses among the cases with no increase in any individual input or answer. The 0.995 response-decay alternative with the lowest total (15,651) increased opening misses and turn-two generation misses.

| [Demand](../benchmarks/v264-layers.csv) | v263 | Input snapshot |
| --- | ---: | ---: |
| Opening answer | 3,764 | 3,764 |
| Appended inputs | 5,365 | 5,060 |
| All generation including opening | 10,827 | 10,777 |
| Total fills | 16,192 | 15,837 |
| Layer calls with misses | 12,820 | 12,624 |

The change would avoid 817,192,960 requested bytes. This is only about 126 ms at the historical 6.48 GB/s incremental service rate before accounting for overlap. The screen used the development review and is subject to selection bias. Advance only the boundary change to live tests, with independent mail and batch rechecks and all eight required experts protected. No release or preview.

Reproduce in fresh destinations with the private v249 calibration and route artifacts, the v263 logs and v263 weighted CSV. Run python tools/known264.py, then python tools/phases264.py screen and python tools/phases264.py capacity with assertions enabled.

## v265 — recall expert scores from the previous appended input

**Close the campaign without promotion.** Keep v223 as the source preview and v57 as stable. The Q5_K_M development review remains below 190/148 tok/s. No fixed or independent held-out run started for v265. Prior frozen results and thresholds stand.

The v264 forecast predicted fewer expert transfers if the next input recalled the last input's experts. In the v263 Q5_K_M overlap profile, set `QRAFT_RECALL_INPUT_HEAT=1` with `QRAFT_AGE_ON_APPEND=1`. At entry, combine 1/16 of live scores with 1/4 of the previous input scores (initially zero). At exit, snapshot 40,960 bytes before the usual 1/8 decay. The switch defaults off. Routing, all experts, precision, context, rollback, 640 MiB device and 16 GiB host guards stay intact.

| Independent start in order | 192,574 prefill s | Review tok/s | Follow-ups with waits tok/s | Process s |
| --- | ---: | ---: | ---: | ---: |
| Recall A | 150.126 | 180.587 | 146.712 | 199.850 |
| Control A | 151.457 | 180.220 | 146.008 | 201.679 |
| Control B | 152.147 | 180.054 | 145.927 | 202.509 |
| Recall B | 152.452 | 179.973 | 146.208 | 203.350 |

Both pairs reproduced the forecast exactly, from 16,192 to 15,837 fills (817,192,960 fewer requested weight bytes). Follow-ups gained 0.704 and 0.281 tok/s. Full-process differences changed sign (−1.828 and +0.841 s). Prefill occurs before recall. Do not attribute that variability to the policy. Each run passed 4/4 checks with 5,308 matching output IDs, matching bytes, stops and state counters, and 803 rollbacks. Sampled free memory stayed at or above 905.89 MiB device and 61.20 GiB host.

Build Release spec150 with QRAFT_DYNAMIC5M enabled. Use the v263 overlap settings with the four cache labels above in [compare265.py](../tools/compare265.py) and launch each with tools/dynamic225.py. With local v263 reference logs and fresh export destinations, run `python tools/compare265.py`. See [starts and hashes](../benchmarks/v265-starts.csv), [turns](../benchmarks/v265-review.csv), [input timings](../benchmarks/v265-input.csv), [parity](../benchmarks/v265-parity.csv), [clocks, energy and memory](../benchmarks/v265-resources.csv) and [sampled device-wide link traffic](../benchmarks/v265-link.csv). The latter cannot isolate expert reads.

### Qualification gap from the archived v265 review

The [four-turn timings](../benchmarks/v265-review.csv) give two overlapping time budgets for each recall start. With 5,308 visible tokens across four replies, 190 tok/s permits 5,304 / 190 = 27.915789 s summed from first to last visible token in each reply. For the three follow-ups, 148 tok/s permits 3,772 / 148 = 25.486486 s summed from request start to last visible token, including first-token waits.

| Recall start | Review generation s | Over budget s | Follow-up requests s | Over budget s |
| --- | ---: | ---: | ---: | ---: |
| A | 29.370926 | 1.455137 | 25.710180 | 0.223694 |
| B | 29.471140 | 1.555350 | 25.798879 | 0.312393 |

Recompute the first time by summing `last_ms - ttft_ms` across turns 0–3 and the second by summing `last_ms` across turns 1–3, then divide each sum by 1,000. The two deficits share follow-up generation time and must not be added. Even eliminating all follow-up waits would leave the review generation deficit unchanged. Both starts miss both gates despite passing prefill and task checks. This accounting uses the existing results only.
