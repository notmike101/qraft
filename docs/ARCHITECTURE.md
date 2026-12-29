# Anatomy of a request

[Overview](../README.md) · [Benchmark protocol](../benchmarks/README.md) · [Performance](PERFORMANCE.md)

Qraft specializes in the text backbone of Qwen4-35B-A3B. The deployment constraint is a discrete GPU with less local memory than the size of the checkpoint. The engine changes placement between prompt processing and token generation because they reuse different data.

```mermaid
flowchart TD
    A[UTF-8 user text] --> B[Chat template and byte-level BPE]
    B --> C[Chunked prompt evaluation]
    W[Memory-mapped GGUF shards] --> C
    C --> D[Prompt checkpoint and expert placement]
    D --> E[Pending input]
    E --> F[DFlash2 proposals]
    F --> G[Target verification]
    E --> G
    H[Pinned expert weights and KV pages] --> I[Device cache]
    I --> G
    G --> J[Full-vocabulary target sampling]
    J --> K[Emit accepted prefix and target correction]
    K --> L[Retain committed state]
    L --> E
```

The direct edge from pending input to target evaluation covers scalar generation. The draft branch is specific to the speculative executable. Both paths execute on the same GPU.

## 1. Load and tokenize

[model.h](../src/model.h) maps the two GGUF v3 shards read-only and checks split metadata, tensor shapes, storage types and bounds. The first file contains the backbone and prediction tensors. The second holds the large `per_layer_token_embd.weight` table. The engine fetches sparse rows for the model’s bigram and trigram features instead of allocating that entire file on the GPU. Use trusted files matching the [recorded layout](../benchmarks/README.md#model-files).

[tokenizer.h](../src/tokenizer.h) implements the byte-level tokenizer and the CLI chat template. [main.cu](../src/main.cu) owns the ordinary single-turn CLI. A user file supplies message text and the engine adds the template. The fixed benchmark creates a separate, deterministic source-code fixture with a known retrieval key.

## 2. Evaluate the backbone

[engine.cuh](../src/engine.cuh) orchestrates forty backbone blocks, each with four gated residual streams. Ten groups of four combine three recurrent Gated DeltaNet blocks with a Qwen Sparse Attention block. The extra native prediction block has a separate [MTP path](../src/mtp.cuh). The v32 measurement uses an external DFlash2 proposer.

| Component | Implementation | What must survive across turns |
|---|---|---|
| Gated residual paths | [Mixer](../src/mixer.cuh) | Four streams and their projection order |
| Recurrent and convolution layers | [Decode](../src/decode.cuh) | Recurrent state and convolution history |
| Sparse attention | [QSA](../src/qsa.cuh), [page filtering](../src/page_filter.cuh) | Compressed keys, values, selection order and partial block boundaries |
| Routed experts | [Residency](../src/residency.cuh), [grouped projections](../src/grouped.cuh) | All selected routes and their normalized weights |
| Prefix reuse | [Checkpoint](../src/checkpoint.h), [KV directory](../src/kvfifo.cuh) | Valid position, token history, cached prefix state and logits |

Sparse attention selects up to 512 blocks of four positions each. This budget is distinct from the number of occupied tokens. The model can retain a long prompt while consulting a sparse subset at each layer.

With `--score-panel`, the [index kernel](../src/index_panel.cuh) reuses pooled keys across queries and distributes the reductions across lanes during prefill and multi-position verification. Each query keeps its own causal limit. The [scoring study](INDEX_PANEL.md) includes byte comparisons, L2 counters and launch geometry.

### Experimental pairing in prefill

With `--pair-routes`, [grouped expert dispatch](../src/engine.cuh) stages router-selected activations in the completed attention partial buffer on the compute stream. Gate and up share that layout. Consecutive regular tiles for the same expert can [reuse a weight block](../src/route_pair.cuh) across up to 16 positions. Scatter still uses the original token and rank. The shared expert, down projection, recurrent steps, sampling and decode policy follow the existing paths. [Profiling and replay checks](PAIRED_ROUTES.md) cover 240- and 256-position input batches.

With `--route-window` the [two-chunk path](EXPERT_WINDOWS.md) also keeps selected inputs live across two consecutive 256-position attention or DeltaNet updates in layers 2–39. The router and feed-forward block then see 512 positions, including the shared expert. The two residuals and their injection coefficients stay separate. This uses a different graph key from the single-chunk path. After attention finishes, its partial buffer provides a 46 MiB gate panel and the rest of the combined expert workspace. Single chunks still handle layers 0–1, any odd last chunk and the final prompt tail. Neither switch changes decoding.

### Experimental recurrent updates

[Parallel prompt taps](PARALLEL_TAPS.md#v105-integration) add `--prompt-taps` to the grouped delta configuration for complete 256-position prefill batches. The engine snapshots the three history rows, then uses `prepareJournal` with the immutable projection as input. Each thread reads four causal taps. The last position publishes the new history. The grouped recurrence reads the prepared rows in order, and the gate reads the original projection. Both the snapshot and the prepared rows borrow idle attention storage within this step. No speculative journal is active on this path.

[Row aging with separate cold gates](EXPERT_INTERSECTIONS.md#v128-row-aging-with-separate-cold-gates) is available in the standalone verifier. With `--row-aging --cold-separate`, each batched lookup multiplies the old heat by 0.999 to the power of the number of positions, then credits each active expert once. The two- and four-slot lookup variants keep the same cold route lists, slot locks, upload streams and peer descriptors. The entire current batch remains protected through use. The option defaults off. Diagnostic `-RouteTrace` in the agent harness records logical IDs before slot remapping.

The [four-component experiment](VALUE_QUADS.md) adds `--quad-values` to `--pair-values` in the standalone verifier. Four two-warp teams each own one of four independent splits. Each lane accumulates a pair of values and a second pair 128 components away. The partial layout and downstream combine are unchanged. One block handles the short tail and each dense block calls the original split code four times. The verification graph keeps its original attention path.

The [paired attention experiment](VALUE_PAIRS.md#v131-production-path) keeps the same 33 splits and output offsets. It gives two groups of 128 threads one split each, reads adjacent values with one load and shares the softmax weights across two independent FP32 accumulators. It checks each query position on the GPU so that a captured graph can cross the dense boundary. The short tail and all verification rounds use the original arithmetic. The verifier enables this only with `--pair-values` during fresh long-context fast attention. It excludes `--eight-heads`.

The [v162 comparison](TEN_CHUNKS.md#v162-matched-requests) tests the ten-chunk schedule with streaming verification enabled on both sides. The two flags affect different phases. `--ten-chunks` changes the grouping of routed prompt tokens and sweep boundaries. `--stream-narrow` changes the cache policy for specific weight loads during target evaluation. The review trace retains the same 48 H2D copies, total transfer bytes and verification widths across both schedules.

The [streaming verification option](NARROW_INPUTS.md#v161-integration) specializes packed Q8 code loads in scalar Gated DeltaNet input and two-position Gated DeltaNet and sparse attention inputs. It leaves scale loads and FP32 reduction order intact. The [dedicated kernels](../src/stream_narrow.cuh) use the existing input pointers and recurrent journal destinations. Enabling `--stream-narrow` requires narrow Q8, packed mix and finished panels. Only the separate capture target records activations and results. No sampling or scheduling decisions read those files.

The [eight- and ten-chunk kernels](../src/window_products.inl) share a source body with distinct route-list capacities. Adding `--ten-chunks` to the v147 verifier enables [v154](TEN_CHUNKS.md#v154-integration). The host planner partitions full sweeps into groups of ten and eight with a single-chunk remainder where possible. Both staging and residual placement use the input-plane count returned by the same planner. The [engine](../src/engine.cuh) keeps token records in the last 6 MiB of a 90 MiB reservation. The ten-chunk path reuses the attention buffer for logits and then the gate panel on one stream. Down activations stay below the live mixer coefficients. The CUDA graph key includes window width and layer. Ordinary decode and smaller windows retain their original kernels.

[v149](SIGNED_PROMPT.md#v149-signed-q8-on-eight-chunks) applies the existing signed second-byte conversion to the large Q8 projections while keeping the v147 expert windows and attention path. Both options are in the same binary. The [v150 offline analysis](AGENT_ROUNDS.md#v150-what-can-width-selection-save) reads completed traces and has no dispatch path into the engine.

[v148](COMPACT_ATTENTION.md#v148-compact-attention-with-eight-chunk-routing) uses the same executable as v147. Bounded value accumulation and compact selection complete before the expert window reuses attention storage. Route and draw parity held with the two flags enabled. They remain opt-in after the reverse-order review regression.

[v143](COMBINED_PREFILL.md) combines the v142 and v137 switches in the v142 executable. Both configurations use the original six-chunk router. [v144](DRAFT_ALTERNATES.md) replays alternate proposals offline with no runtime branching. The [eight-chunk probe](EIGHT_CHUNKS.md) tests 2,048 positions per expert dispatch, with the same 32-route gate and 16-route down product. It uses an isolated test arena. The opt-in [v147 integration](EIGHT_CHUNKS.md#v147-integration) keeps attention and recurrence in ordered 256-token chunks. It waits for the last attention combine on the same stream before borrowing partials and adjacent scores. The larger window reserves 64 MiB for residuals and FFN inputs. It holds the activation separately in the expired normalization region. After routed down reads that region, shared projection and weighted output can reuse it. Token records and mixer coefficients stay live through injection and feature capture. Graphs have separate keys for each layer and width. [Matched requests](EIGHT_CHUNKS.md#matched-requests) support using eight as the next development control. Keep six for the smaller comparison. The extra graph shape cost 46 MiB in minimum observed headroom.

The [four-stage signed projection](SIGNED_PROMPT.md#v179-integrating-four-folded-stages) uses `--parity-prompt` in `spec150` with `--zip-q8`. It combines the signed second-byte conversion with the [folded pack](../src/folded_prompt.cuh). Each lane writes two adjacent columns after separate reductions for even and odd output rows. The [implementation](../src/parity_prompt.cuh) borrows the usual activation workspace and keeps the FP32 reduction tree. Only the three large packed Q8 shapes at 240 and 256 positions use it. It is mutually exclusive with `--signed-prompt` and `--q8-pairs`. Keep it experimental because the paired runs missed the fixed generation thresholds.

The [v142 Q8 path](SIGNED_PROMPT.md#v142-integration) uses `--signed-prompt` in `spec150`. It requires `--zip-q8` with `--q8-pairs` off. For single-plane packed prompt projections at 240 and 256 positions, [signed_prompt.cuh](../src/signed_prompt.cuh) sign-extends the second of four packed bytes with `prmt.b32`. The three eligible shapes keep the same activation scratch, rounded FP32 products and reduction order. Other shapes and verification keep their existing dispatch.

The [v137 experiment](COMPACT_ATTENTION.md#v137-integration) has two independent switches. `--bounded-values` needs `--pair-values` and excludes `--quad-values`. It requests two 256-thread blocks per SM for the four-component kernel. `--prompt-filter` needs fresh `--score-panel` processing with up to 65,536 keys and excludes `--prefill-select`. For full 256-position batches the selector uses a shared table and the first 1 KiB of the split buffer for overflow counts. The next kernel reads those counts on the same stream and handles overflow from the original FP32 scores. Ties keep earlier IDs. Partial batches, decode and verification retain the existing selector.

The experimental [v121 gate](TRIPLE_GATE.md#v121-integration) combines three regular eight-route tiles belonging to the same expert. It leaves full groups of four tiles and the down schedule intact. `--triple-gate` requires `--quad-gate` and excludes `--fold-q6`. It defaults off. The [shared expert CPU split](SHARED_CPU.md) lives entirely in the strip tests. The engine retains GPU execution of the shared gate and up products.

The [v117 option](INJECTED_MIXER.md#v117-integration-and-trace) adds `--inject-mixer` to the folded mixer. During grouped prefill, `layerInput` passes the attention output to `packedMixer` for the FFN only. Each block reads four positions of one branch, writes the updated FP32 residual and packs its normalized values. The next product overwrites the original gains on the same stream. The route scratch, post-MoE update and incremental path are unchanged.

[The folded mixer](FOLDED_MIXER.md#v114-engine-integration) adds `--fold-mixer` to packed normalization. The down projection activates and packs the first 256 columns as it writes the low record. The up projection computes the four sigmoid gains in shared memory and applies them to the normalized inputs in branch order. The result goes straight to the regular input buffer. The option applies only to the packed prompt shapes. It is independent of general Q8 folding and Q6_K store folding.

[Folded Q6_K expert stores](ROUTE_FOLD.md#v112-engine-integration) are opt-in with `--fold-q6` on the quad gate and compact down path. For a full 1,536-position prefill window, the down tensor type determines the layout for both kernels. Q6_K uses a lane-dependent permutation of the gate output and consumes it in the first three XOR reduction steps. The paired layout reuses the same buffer on the same stream. Q5_K down, short chunks, generation and rollback use the original layout. Keep `--q6-blocks` off for this experiment.

[Packed recurrent inputs](LANE_DELTA.md#v108-integration) add `--lane-delta` to that path. The producer places four components for each lane together in the prepared query and key rows. The reader loads two `float4` groups per lane for each vector and unrolls the sequential loop over eight positions. Both FP32 partial sums retain the same terms in the same order. Only this pair sees the new layout. The output gate, later layers, short chunks, speculative journal and state restore all use the original representation.

[`--group-delta`](RECURRENT_PREFILL.md) lets a 16-lane group update two adjacent Gated DeltaNet state rows in a head. [The kernel](../src/delta_group.cuh) shares queries, keys and gate parameters between the rows and performs the original XOR-16 addition locally. Both rows retain separate FP32 state. Prompt batches of 256 and 240 are eligible. The branch excludes speculative journals and decode, including the known tool tokens. Replaying a graph always uses the configuration selected at startup.

[`--eight-heads`](EIGHT_HEADS.md) is an optional extension of `--fast-attn` for the verifier. [One block per group of eight query heads](../src/eight_heads.cuh) processes each complete sparse split of 64 positions. It shares KV reads, keeps each head's reduction separate and writes the existing 258-float partial record. The dense prefix and final one to three positions use the [general path](../src/attention_tile.cuh). The switch applies before graph capture and leaves page selection and the final combine operation unchanged.

[`--host-overlap`](HOST_OVERLAP.md) assigns every expert address in the original order. It then packs resident planes first and allows PCIe transfers to drain while CPU workers pack the host-only layers. Each transferred range is immutable after packing. During prefill the first bank copy can run beside CPU input gathering. The compute stream always waits for both transfers. [HostBudget](../src/host_budget.h) controls minimum available memory. The layer planner can move whole layers to host backing when the device reserve increases. Every selected expert still executes. The ordinary CLI keeps its original order and limits.

[`--four-chunks`](FOUR_CHUNKS.md) extends `--route-window` in the experimental verifier. Four 256-position state updates run in order before one 1,024-position FFN dispatch at each eligible layer. The router still records eight ranks for every row. Expert staging, down activations and outputs reuse the idle attention partial buffer at different times. The planner subtracts 24 MiB of local storage for the extra input and residual planes before reserving future KV space. Incomplete groups and the first two layers use the original single-chunk path. The switch is fixed before graph capture.

[`--retire-prefill`](PREFILL_GRAPHS.md) is a verifier experiment for fresh requests using CUDA graphs. At the end of the synchronized prompt, before creating the speculative journal, it releases the compiled target graphs and clears their keys. The model, recurrent state, KV tensors, prefix checkpoint and draft runtime keep their existing lifetimes. The v72 pilot measured its independent effect at 150K. Both v74 controls use it at 150K and on the four-turn review.

[`--fused-panel`](FUSED_PANEL.md) requires `--four-chunks` and normally applies to the 1,024-position expert products. One warp indexes adjacent regular tiles by width. Gate and up share the projection warp, perform independent FP32 reductions and feed the original SiLU directly into the four-position layout for down. The output starts at 80 MiB of the borrowed buffer, past the live 78 MiB input. The shared expert reclaims its temporary buffers after down. The 256-position path, partial windows, router and verification dispatch stay separate.

[`--compact-down`](COMPACT_DOWN.md) lets the six-chunk expert down projection reuse the gate's list of paired and single tiles. Pairs read the four consecutive activation vectors produced by the gate. Singles read two. The separate one-to-four route tail keeps its original offset. Each warp writes the original rank destinations before the weighted sum. The schedule lives in the same attention loan until down finishes. No additional cache or staging allocation is required.

[`--quad-gate`](QUAD_ROUTES.md) groups four adjacent regular tiles of the same expert for gate and up. The compact list retains the two original pair indices. The warp produces two ordinary activation panels, so compact down still reads and scatters pairs. Residual pairs, singles and tails remain separate. This is an opt-in extension to compact down.

[`--q6-blocks`](FORMAT_DOWN.md) changes the minimum blocks per SM requested for the main Q6_K pair projection from three to four. It leaves Q5_K, tails and the route order alone.

[`--pack-norm`](PACKED_NORM.md) keeps the 8,192-column normalized residual in four-position groups until the final weighted sum. It uses the existing normalized buffer. The narrower activation kernel produces both the ordinary 260-column record (including the four untouched injection values) and a packed panel in idle routed scratch. The two Q8 projections keep the original products and reductions. Only fresh, packed, 240- or 256-position residual mixers with matching Q8 shapes take this path. Folding must be disabled. Decode, post-injection, final output and other shapes keep their original dispatch.

[`--lean-reserve`](QUAD_ROUTES.md#v85-memory-placement) budgets the draft vocabulary IDs and logit workspace by row count. It puts the fixed branch checkpoint in pinned host memory and omits it on continuously advancing agent sessions. The live state, verification journal, graph inputs and rollback remain on the device. The expert planner still reserves the original space and both free-memory guards apply.

[`--six-chunks`](SIX_CHUNKS.md) extends `--fused-panel` to 1,536 positions. The [regular projections](../src/fusion_window.cuh) finish reading their 102 MiB panel before the final short tiles reuse the same storage. Down and the shared expert then reuse dead regions in order on the compute stream. Four extra residuals and all six feed-forward inputs reserve 44 MiB of staging. Each chunk still advances recurrent and attention state in order, with single dispatch for incomplete groups. The planner uses 88 permanent slots and distinct graph keys.

[`--drain-sweep`](SWEEP_LIFETIMES.md) requires six-chunk mode. The final stage copies a window's residuals to scratch before executing any late attention layer. This allows the [planner](../src/prefill_chunks.h) to reserve a shorter gap before residuals in unused cache rows. It also moves three 8 MiB planes in the parked draft allocation from residual storage to input records. This changes the sweep lengths without changing the ordered KV frontier or device allocation. The draft feature region remains live.

[`--q8-pairs`](PAIRED_LOADS.md) requires `--zip-q8`. For the two projections with 2,048 inputs and 12,288 or 8,192 outputs, [one warp](../src/paired_prompt.cuh) loads the codes and scales from two successive sets of 128 features before consuming them. The GPU representation of the weights stays identical. The experimental path applies to fresh chunks of 256 and 240 positions. The 4,096-input product, shared FFN, residuals and decode stay on their respective existing paths. Select the switch before capturing any prompt graph.

## 3. Move from prefill to decode

The v32 fixed experiment processes prompt chunks of 256 positions and groups work into layer sweeps. [CPU packers](../src/host_pack.h) arrange quantized weights for the GPU. Temporary allocations can be borrowed during prefill and returned before the draft runs. [Relocation](../src/relocate.cuh) then changes the placement of the experts and prompt pages.

With `--future-kv`, [the sweep planner](../src/prefill_chunks.h) borrows cache space from attention layers that will run at the end of the sweep. The engine drains the earliest residuals first, before the corresponding future KV positions can be written. Each new sweep starts beyond the occupied prefix and recalculates its safe capacity. The final partial chunk runs through the ordinary path.

The recorded 150K run started with 18,476,358,848 bytes of device weights and 21,390,950,400 bytes of pinned weights. These values describe allocations at a phase boundary, not the total amount of unique model data. The prompt KV backing used 2,457,600,000 pinned bytes. The expert cache contained 8,824 slots in that run. Capacity depends on available memory and context.

Each layer ranks 256 experts and chooses the top eight. A shared expert contributes separately. Cache protection influences which weights remain available. A missed expert still runs. When a transfer is necessary, the engine can load down-projection weights while the GPU works on gate and up projections.

During verification, `--route-panel` lets neighboring positions reuse [FP32 router weights](../src/route_panel.cuh). With six or eight positions, each warp computes two scores for the same row. The top-eight selection still sees all 256 scores per position. The shared gate has its own score. With `--panel-down`, the [down projection](../src/panel_down.cuh) reuses each shared expert weight across two or four positions and keeps routed outputs in their original slots. Both changes apply after prompt evaluation. See the [kernel measurements](EXPERT_PANELS.md).

With [concurrent fills](COLD_GATES.md), the router records which experts were absent before assigning cache slots. The main stream runs the shared expert and resident gates while a second stream handles the missing weights and gates. Each stream owns different output slots. A CUDA event joins the two before the down projection reads the complete route table. The default path still copies the gate and up weights before starting the gate products.

## 4. Verify a proposed continuation

The [speculative harness](../tests/spec150.cu) captures mixed attention inputs at five target layers, 20, 24, 28, 32 and 36. [DFlash2](../src/dflash.cuh) proposes a continuation. [The width policy](../src/verify_policy.h) chooses how many positions to verify in one target pass. Width eight means one pending input plus seven proposals. At width one the target advances without requiring an accepted draft.

Only the target sampler consumes the live random draws. A proposal can be emitted when it matches the target draw. At the first disagreement, the sampler emits its own token, invalidates the rejected suffix and restores the state for committed inputs. Keeping a recurrent checkpoint matters because resetting the attention position alone cannot restore convolution and DeltaNet history.

The [direct journal option](DIRECT_JOURNAL.md) sends each multi-position DeltaNet projection to its final place in the rollback buffer. This makes the causal convolution inputs immutable. The verifier prepares the normalized inputs for each position in parallel and publishes history only from the final position. During partial replay it uses the committed prefix length as the grid height. The recurrence still visits tokens in order.

The [rotating state option](STATE_BANKS.md) keeps the committed DeltaNet matrix intact while a batch writes into the existing rollback buffer. A successful commit swaps their roles. After a partial rejection, replay reads the original matrix and replaces the tentative result. Scalar verification always updates the committed matrix in place. The engine keeps copying the smaller recurrent tails and publishes the full committed state before reusing the rollback buffer for other work.

[Draft matrix tiles](../src/draft_mma.cuh) use BF16 Tensor Core operations. [Draft attention](../src/draft_window.cuh) uses TF32-rounded operands with FP32 accumulation and normalization in v32. That can change the proposals. The target still uses its own full vocabulary and original weight formats. The [recorded parity checks](PERFORMANCE.md#correctness-checks) cover specific prompts and seeds.

With `--tile-head`, [the verifier](../src/engine.cuh) sends batches of two or more positions through the [tiled output projection](../src/tile_head.cuh). A warp shares each activation load across four or eight vocabulary rows and preserves the FP32 multiply and reduction order. Scalar generation retains the original signed head. The [v40 measurements](TILED_HEAD.md) cover both the fixed prefix and a four-turn session.

With `--ple-rows`, layer 1 uses the [batched PLE kernel](../src/ple_rows.cuh) for two through eight verification positions. It reuses the original BF16 key and value weights across positions while preserving lane order and FP32 reductions. The [projection study](PLE_ROWS.md) compares isolated matrix timings with the speed of the full verifier.

With `--row-q8` the verifier also uses the [Q8 row kernel](../src/split_output.cuh) at selected widths in DeltaNet and sparse attention. It reuses the activation vectors across rows in the existing packed layout. [Shape selection and hardware measurements](Q8_ROWS.md) cover both input and output projections.

### Tool-result ingestion and projection diagnostics

[`consumeKnown`](../src/engine.cuh) processes committed tool input using the existing width-eight decode graph. It publishes state, captures the graph without a speculative journal or vocabulary head, then restores the journal for ordinary verification. The final target block still computes logits. The [follow-up study](AGENT_ROUNDS.md) separates this stage from first-token sampling and verification.

The [Q8 diagnostic](PROJECTION_ISSUE.md) selects five real windows for private tensor capture. Only the `capture_q8` target enables this path. The normal verifier uses its existing graph dispatch. The [shared input test](SHARED_GATE.md) substitutes a block-local activation reader only in the standalone 32-route grid. The production gate still uses direct reads.

## Reference work

[Nowayz/strix-qwen4](https://github.com/Nowayz/strix-qwen4/tree/f5ecb14eaa5c9ca3b74118a5a9402acdb7a08ecd) informed the investigation of draft feature selection, recurrent prefix restore and expert reuse. Its HIP kernels and AMD performance figures are separate from these measurements. See the [Strix reference notice](../refs/LICENSE).

The [follow-up Strix review](OPTIMIZATION_ROADMAP.md#what-transfers-from-strix) at `96959d6` examines grouped experts, compact weights, native MTP, prefix snapshots and the differences between shared RAM and a discrete GPU.

The [independent numerical oracle](../tests/oracle.py) uses Python and NumPy. The [external comparison script](../tools/reference.ps1) targets a separate local llama.cpp installation. Neither is a dependency of the CUDA inference loop.
