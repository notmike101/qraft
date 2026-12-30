# Repository Guidelines

## Project overview

Qraft is a standalone C++17/CUDA text inference engine for the two-shard Qwen4-35B-A3B `UD-Q4_K_XL` checkpoint. The development target is one RTX 3090 (SM 86) on Windows with WDDM. Keep loading, tokenization, model execution, and sampling in the native engine. Other runtimes serve as independent references.

## Architecture and data flow

| Area | Where to start |
| --- | --- |
| Ordinary text CLI | `src/main.cu` builds as `qwen.exe`. `src/model.h` validates and maps the GGUF shards read-only. `src/tokenizer.h` handles byte-level BPE and the chat template. |
| Target execution | `src/engine.cuh` gathers n-gram rows from host memory, runs chunked prefill, and dispatches decode with optional CUDA graphs. The 40 backbone blocks repeat three Gated DeltaNet blocks and one Qwen Sparse Attention block. See `src/decode.cuh` and `src/qsa.cuh`. |
| Long-context state | `src/relocate.cuh` changes placement after prefill. `src/residency.cuh` manages experts backed by pinned host memory. `src/kvfifo.cuh` and `src/checkpoint.h` manage cache state and prefix restoration. |
| Speculative verifier | `tests/spec150.cu` builds as `spec150.exe`. `src/dflash.cuh` proposes tokens, `src/verify_policy.h` chooses the batch width, and the target checks the continuation. |
| Evidence | `tools/` contains launchers and analysis scripts. `benchmarks/` contains replay options, measurements, and fingerprints. `docs/ARCHITECTURE.md` and `docs/PERFORMANCE.md` explain the engine and prior experiments. |

## Development commands

From the repo root in an x64 VS 2022 Developer PowerShell, use MSVC, the Windows SDK, CUDA Toolkit 13.3, CMake 3.24+, and Ninja.

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target qwen verify host_workers selector_test
ctest --test-dir build -R '^(verify|host_workers|selector_test)$' --output-on-failure
```

`verify`, `host_workers` and `selector_test` run without a GPU or model files. CMake still needs the CUDA toolkit to configure. For model-free CUDA checks, build `probe sparse router kvfifo` and run CTest with `-R '^(probe|sparse|router|kvfifo)$'`. `reader` and `fast` use local weights. Build experiment targets such as `spec150`, `blockcost`, and `inject_tile` explicitly. `run.ps1 build` uses the original workstation's toolchain path and runs all registered tests.

With the [model files](benchmarks/README.md#model-files) in place, smoke-test a real completion.

```powershell
.\build\qwen.exe --ctx 4096 --chunk 64 --graph --reuse --tokens 64 --prompt "Write a Python function to merge closed intervals."
```

`qwen.exe` accepts `--root` for an alternate model location. `spec150.exe` expects the documented paths and the matching DFlash2 checkpoint. Use PowerShell 7.4+ for byte-preserving benchmark redirection and leave Python assertions enabled.

## Code conventions

- Follow `.clang-format` and surrounding code. The configuration uses four spaces, attached braces, a 112-column limit, and preserved include order. Use `CHECK(...)` for CUDA calls and `require(...)` for invariants.
- Keep graph-captured buffers alive for replay. Layout or dispatch changes after capture need a separate graph key or recapture. `HostWorkers` handles disjoint CPU packing ranges. The caller owns CUDA streams and the token frontier.
- Cache policy controls residency. Execute all eight selected routed experts and the shared expert for each position, including on a cache miss.
- A verification batch includes the pending token plus zero or more proposals. Preserve full-vocabulary target sampling and its RNG draw order. After rejection, restore recurrent and convolution state and the logical KV frontier before the next target step. Preserve FP32 accumulation order on paths that claim bitwise parity.

## Testing and benchmark evidence

- Use the [benchmark guide](benchmarks/README.md) for reproductions and `tools/agent15.py` for multi-turn coding cases. Historical audit scripts may need local archives. Check prerequisites before starting, use a unique label, and run one GPU workload at a time. The long-run harness checks for at least 23,000 MiB of free VRAM.
- For the fixed 150K qualification, keep the prompt, full target sampling, seeds 16–21, and 512 reserved output positions identical. Run two independent unprofiled processes, each with one fresh evaluation and five prefix hits. Check token IDs, rendered bytes, and EOS before comparing rates. Keep the v4-slim fallback. The doubling gate in `tests/specgate150.py` requires 305.351 pooled tok/s and 300 tok/s in every stream.
- Track fresh prefill and TTFT separately from visible generation. Pool generation by dividing total first-to-last token intervals by total streaming seconds. Record PCIe link state under load and GPU memory headroom. Use Nsight Systems for timelines and Nsight Compute for kernel counters. Report profiler captures, saved-prefix experiments, and qualification runs separately.
- Preserve checked-in calibration fixtures. Keep model weights, executable archives, binary traces, and raw session data local. Update the README, experiment notes, and curated benchmark records when reporting new performance results.

For the [fresh prefill and agent campaign](docs/PERFORMANCE_GOAL.md), run `python tools/goal_budget.py` to reproduce the v57 budgets. Use frozen history inputs for matched measurements. Establish v57 controls for the three near-capacity cases and reserve those histories for independent validation. Keep first-token waits in the follow-up metric and report the full process wall time.

For the v223 preview, run `python tools/decision221.py --join` and `python tools/join223.py` on the public records. Use the [lab protocol](docs/JOINED_DRAFT.md#method-and-evidence) for new measurements. The historical v221 and v222 misses remain part of the evidence. Keep joins and tail reuse opt-in. Never infer a benefit from a single flag using a comparison in which several flags changed.

## Comparing CUDA changes

- For a change that affects certain verification widths, keep the other widths in the timing report. Compare the same prompts and seeds in both execution orders and check round counts, accepted proposals, rollback counts, expert fills and KV requests. If the schedule changes by design, explain it and still check the final outputs.
- Separate the logical weight bytes a kernel reads from the bytes requested on a cache miss and sampled PCIe traffic. A resident expert can reuse weights without reducing host transfers. For a worked example, run `python tools/check38.py published` with NumPy from the repo root. It reads the checked-in samples without a GPU.
- When using a trace with a smaller draft vocabulary to fit profiler buffers, record both the draft and target row counts. Use the full benchmark configuration for unprofiled results. After testing, check that the benchmark and profiler processes you launched have stopped.

When benchmarking a new packed-weight conversion, compare live gate outputs before timing. Check the instruction mix in the executable used for generation as well as the isolated test build. CUDA 13.3 generated extra register moves for one spelling of a byte permutation. The [wide-gate study](docs/SHIFT_GATE.md) includes both outcomes. Run `python tools/check39.py` to reproduce the arithmetic checks and timing summaries from the published tables.

For vocabulary projections, compare every row at all six verifier widths. The [tiled output study](docs/TILED_HEAD.md) uses deterministic activations for screening and the actual 150K checkpoint for integrated tests. Use `python tools/check40.py` for the offline timing check. Use `python tools/check40.py blocks` only with the local profile and rollback logs.

For Q8 projection work, check the input and output matrices separately. Keep activation packing in the timing and run both DeltaNet and attention shapes. The [v41 study](docs/Q8_ROWS.md) covers the width-specific dispatch. Run `python tools/check41.py` for the published measurements.

For sparse attention changes, compare the entire score buffer, including masked slots, at the 512-block threshold and the upper context boundary. Test an odd verification width and a partial prompt chunk. [Index scoring](docs/INDEX_PANEL.md) documents the CUDA test and profiler commands. Use `python tools/check42.py` to inspect the published timings.

For expert kernels, time Q5_K and Q6_K layers separately at each affected width. Include the shared expert output in byte comparisons and check all 257 FP32 router scores before selection. For independent switches, run both single changes and the combination in opposite orders with the same binary. [Router and down projections](docs/EXPERT_PANELS.md) explains the tests. Run `python tools/check43.py` for the offline screen.

For concurrent expert fills, exercise both empty and full miss sets. Compare the gate outputs and all three weight planes, including repeated routes that need a second group. In traces measure the interval from lookup to down projection as well as overlap. Separate profiler output names from block test logs. The [transfer study](docs/COLD_GATES.md) shows why more concurrent work can still take longer.

When a warp split adds activation reads, check global load sectors, instructions, barrier stalls and DRAM traffic together. A higher L1 hit rate can accompany more work. The [paired warp replay](docs/PAIRED_WARPS.md) includes a model-free audit of the recorded timings.

When changing the DFlash2 proposal vocabulary, record its size and selection rule, the full target vocabulary, table memory, expert capacity and rounds. Build source rankings from independent inputs. Compare arrays of generated IDs, rendered bytes and stop conditions even when the verification schedule changes. See [proposal vocabulary tests](docs/SOURCE_RANKS.md).

Before changing recurrent state ownership, test both starting buffers and all rejection lengths. Check that checkpoint save and journal reuse see the committed state. For temporary KV storage, prove that every residual is consumed before its address can receive a live KV write. See [state and storage tests](docs/STATE_BANKS.md).

For dense BF16 projections, preserve each lane’s FP32 accumulation and reduction order. Time the scalar case and odd batch widths separately. Check the actual full-vocabulary outputs after testing individual matrices. The [PLE benchmark](docs/PLE_ROWS.md) includes both levels of testing.

For residual gates, compare both attention and FFN matrices with poisoned output buffers. Test odd widths and both state banks. In an adaptive profile, match each layer to its actual verification width and use interval unions for overlapping kernels. Keep kernel durations separate from the measured payload. See [residual gate timings](docs/MIX_ROWS.md).

For speculative width changes, compare the full target outputs, input, stops and arguments independently of the number of proposals. Collect width histograms per reply. Keep offline estimates separate from live decisions and check both against the recorded schedule. Never feed match counts or future token IDs to the serving policy. See [verification costs](docs/VERIFY_COSTS.md).

For changes to draft scoring, compare the individual candidate scores as well as final IDs. `--check-selector --check-list` checks both CPU and target results. Time the same binary without those checks. When moving a stream wait, include both phases on either side in the timing comparison. Confirm which buffers and streams the next round can touch before rollback ends. Use both `blockcost.exe --mix-rows-rollback` and `blockcost.exe --queue-replay-rollback` to check state before and after an immediate divergent continuation. See the [ordering test](docs/QUEUED_REPLAY.md#stress-test-for-the-stream-dependency).

When changing the DeltaNet journal, keep raw inputs available through partial replay. Check both zero and full commits and every intermediate length with `--direct-journal-rollback` and `--queued-journal-rollback`. In Nsight Systems, measure from the end of the input projection to the start of the recurrence. This includes copies and launch gaps. Report PCIe traffic separately from device copies. See [direct journal writes](docs/DIRECT_JOURNAL.md).

For graph setup changes, measure request start to last visible token as well as first-token latency and generation. Compare first visits and repeated shapes. Use a graph-level Nsight Systems trace to check host capture and instantiation against the GPU page moves. A callback timer can include stream waits. See [graph setup](docs/GRAPH_SETUP.md).

For expert activation layouts, measure the gate with packing included and with inputs prepared ahead of time. Check the compiled loads and Nsight Compute global load sectors alongside DRAM bytes. When specializing for fewer positions, replay scalar, paired and three-position inputs and verify the shared expert too. The number of positions limits how often a single expert can appear in a batch.

For expert down projections, include all 18,432 outputs per position and layer in the byte comparison. Pair the same launch and weight format for Nsight Compute. A single profiled layer may move in the opposite direction from the unprofiled schedule. See the [down input tests](docs/DOWN_INPUTS.md).

For concurrent expert fills, measure lookup start to down projection start per layer. Compute overlap from the actual copy and cold gate intervals, excluding idle gaps between them. Repeat in reverse order when a single dispatch gap changes the result. See the [integrated trace comparison](docs/SHORT_GATES.md#integrated-cuda-graphs).

For a change to the KV page budget, preserve the entire suffix and every selected prompt page. Compare the exact eviction cursor and full pages at each capacity. Verify the [budget replay](docs/PAGE_BUDGET.md#page-audit-and-allocation) against the uniform layout first. A weight loaded at startup may be evicted before its first request. Distinguish that event from a miss on an expert already used during generation.

Before changing default layer capacities, check the per-turn KV bytes on a separate long conversation. A layout tuned on the fixed 150K prompt [increased transfers on all four turns](docs/PAGE_BUDGET.md#four-turn-agent-session) of the cache review. For a timeline comparison, verify the capacity in every compiled kernel and record the interval from directory lookup to the attention read.

When sharing weights between positions, track the number of independent warps per matrix as well as work per warp. Measure global load sectors and DRAM bytes separately. The [Q8 residual projection test](docs/BRANCH_PAIRS.md) shows how halving the warp count can outweigh instruction savings.

For a full warm capture, use [the reply profiler](docs/WARM_REPLY.md) and count every target graph through EOS. Match the actual width sequence and verify the prelude, captured text and binary identity. Node tracing changes graph submission time and can reduce expert slots. Reconstruct the measured capacity before estimating transfers. Keep new verifier switches above the long option chain to stay within MSVC's nesting limit.

When changing the proposal table, keep the ranking independent of generated answers. Compare target IDs and bytes even if the draft schedules differ. Measure actual expert slots separately for restored and fresh starts. A [larger table](docs/DRAFT_COVERAGE.md) reduced restored capacity while leaving fresh capacity unchanged.

For a price search, validate the predictions against observed batch counts in both orders. Use the [batch cost replay](docs/BATCH_COSTS.md) to check the sum of verified positions and accepted proposals. Report the worst individual reply alongside the pooled rate. Separate estimates from restored and fresh measurements.

When an offline width forecast and a live histogram diverge, collect a new `--audit-draws` log under the candidate policy. Compare both confidence sequences at the positions the candidate actually visited. Check feature hashes and sample mass separately. A changed width can move all later decisions even with [identical output](docs/BATCH_COSTS.md#why-the-estimate-missed-a-round).

When a producer writes packed activations, check both layouts with the `packed_producers` CUDA target. Preserve the raw residual for taps, routing, indexing and side-stream experts. Count packing calls across a complete reply and compare the time spent in producers and their consumers together. Use the same executable for both switch settings.

Use `python tools/check57.py` from the repository root to audit the first build that passed both streaming targets. Preserve the [v4-slim reference](benchmarks/v4-args.json) and [v57 measurements](docs/PACKED_ACTIVATIONS.md#two-fresh-starts). Report the narrowest per-reply margin in milliseconds, even when the pooled rate passes. Keep 64-interval windows and multi-turn session results separate from the whole-reply threshold.

For [fresh prefill experiments](docs/PREFILL_SWEEPS.md), run `python tools/opening58.py`, `python tools/projections58.py`, `python tools/trials58.py` and `python tools/routed58.py` to check the published measurements. Time the same executable with the switch off and on. Check both 256 and 240 positions, the 260-row tail and the 260-value input stride. Keep Nsight graph traces separate from qualification runs and report overlap when attributing copy time.

For the draw-aware width policy, run `draw_policy` on the target C++ standard library before timing. Check both one-item and multi-item probability lists. Use a private copy of the RNG for width selection and verify the target stream remains unchanged. Count completed rounds and committed positions separately per turn. A capped reply needs no EOS sampling step. Run `python tools/forecast59.py` for the saved offline comparison and `python tools/trials59.py` for the [actual paired trials](docs/DRAW_AWARE.md).

Run `python tools/session59.py` and `python tools/narrow59.py` for the [four-turn trace and narrow Q8 tests](docs/DRAW_AWARE.md#where-the-four-turns-spend-time). Keep the cumulative tool input timer separate from the GPU range. Count each turn once when using the repeated spans in `v59-known.csv`. Separate overlapping gate and copy work from elapsed time.

For the [four-position prompt projections](docs/FOUR_POSITIONS.md), include input staging in timing and check both 256 and 240 positions. Keep the routed buffer free until the product completes on the compute stream. Run `python tools/zip60.py`, `python tools/trials60.py`, `python tools/session60.py` and `python tools/bounds60.py` for the saved evidence. Pass `-HistoryLabel agent57-cache-packed` to the single-case agent harness for the frozen review. Route traces and retrospective matches are for offline evaluation only.

For [routed down projections](docs/ROUTED_DOWN.md), include activation and both tile lists in the comparison. Test Q5_K and signed Q6_K independently on 240 and 256 positions. Check all scattered floats against raw weights and verify the register and load-sector costs with Nsight Compute. Keep expert retention identical across kernel comparisons. Run `python tools/down61.py`, `python tools/trials61.py` and `python tools/session61.py` for the published data.

For [draft coverage and skip decisions](docs/DRAFT_SKIPS.md), use `python tools/replay62.py`, `python tools/trials62.py` and `python tools/session62.py`. Use `python tools/affine62.py` to check both routed gate lists in the separate prefill experiment. Keep `--audit-choices` data private and separate from timed runs. Replay width and acceptance on the actual live anchors. A `-2` draw record means a target-only step with one committed row. Check the feature hash, target mass and ordered publication of that row before trusting a skip. Compare both switch settings with the same binary in both orders.

For [grouped prompt and single-position Q8 projections](docs/Q8_TILES.md), run `python tools/tiles63.py`, `python tools/trials63.py` and `python tools/session63.py`. Test the 260-float residual pitch and the shared expert scratch lifetime. Check width one and two independently. Distinguish overlapping kernels from exclusive time in the full trace. Keep failed starts and headroom checks in the record. Windows can reuse a process ID, so verify start and end times too.

For [paired expert routes](docs/PAIRED_ROUTES.md), run `python tools/route64.py`, `python tools/pairs64.py`, `python tools/trials64.py` and `python tools/session64.py`. Keep private route traces out of inference. Only pair adjacent long tiles for the same expert within a prompt batch. Keep short routes separate. Include input staging in both timings and operation counts. The attention partial buffer must be free on the compute stream through both gate and up projections. Check both weight types and preserve the original down path unless the independent test also improves.

Use the [prioritized roadmap](docs/OPTIMIZATION_ROADMAP.md) when choosing follow-ups. Check the larger expert group with `python tools/window64.py` and GPU target `route_window`. Use `python tools/dialect64.py` to check published compiler comparisons. The pytest incident is held out from tuning. Keep its original source hashes, regenerate replies and feedback, and check the published runs with `python tools/incident64.py`. Run standalones only and preserve the qualified defaults.

For [two-chunk expert dispatch](docs/EXPERT_WINDOWS.md), run `python tools/trials65.py`, `python tools/session65.py` and `python tools/yield65.py`. Keep both recurrent updates in order, preserve the 256-token tail path and use separate CUDA graph keys. Validate the gate and down panels with `route_window` and `window_down`. Compare the full ranked routes and draft audit on a diagnostic run. Inspect the minimum free memory after graph capture. Use `python tools/shared65.py`, `python tools/delta65.py` and `python tools/lookup65.py` for the isolated projection, recurrent and history experiments. Future answers may only score already chosen proposals. Never use profiler or replay times as live generation rates.

For [grouped recurrence](docs/RECURRENT_PREFILL.md), run `python tools/trials66.py`, `python tools/session66.py` and `python tools/heads66.py`. Keep `--group-delta` confined to 256- and 240-position prompt updates without a speculative journal. Test every output and the carried state across chunks with `delta_group`. Confirm that verification still uses the existing banks. The `full_heads` experiment measures complete attention splits only. Check early positions and partial splits for any engine change.

For [eight-head sparse attention](docs/EIGHT_HEADS.md), run `python tools/edges67.py`, `python tools/session67.py` and `python tools/trials67.py`. Use `edge_attention` for the production splits and combine modes. Include the dense transition, incomplete last block, a three-position verification batch and 262,144 positions. Check the selected blocks and page fills independently of the attention output values. Compare sustained runs after checking the actual register footprint and occupancy. Preserve the four-head control.

For [host scheduling](docs/HOST_OVERLAP.md), compare the same worker count and minimum memory settings in both arms. The loader probe `host_stage` checks the entire backing store and reads all resident expert planes back after timing. Run `python tools/stage68.py`, `python tools/session68.py` and `python tools/trials68.py` for the public records. The `host_budget` CPU test verifies floors and every possible layer split. Preserve at least 640 MiB free on device and 16 GiB of available physical RAM beyond host storage requirements.

For [clock and idle analysis](docs/DEVICE_CLOCKS.md), set `QRAFT_CLOCK_LOG=1` only for the measurement process. Separate NVIDIA's performance state, idle flag, clock limits and counter differences. Check `python tools/clocks68.py`, `python tools/gaps68.py` and `python tools/resume68.py`. Tool-delay probes are independent diagnostics. Keep both the full wall time and the time from the actual input signal to first token. Never use a busy loop or a driver change to hide an idle delay in a benchmark.

For [four-chunk expert windows](docs/FOUR_CHUNKS.md), keep the attention and recurrent updates ordered within every group. Check the sweep budget, final partial groups, all ranks and integer IDs. The offline gate and down probes are `warp_gate`, `super_window` and `large_down`. Run `python tools/window69.py`, `python tools/session69.py`, `python tools/trials69.py`, `python tools/thermal69.py` and `python tools/calibration69.py` for the published comparisons. Offline replay estimates do not qualify a new draft policy.

Keep [the wheel mirror investigation](benchmarks/README.md#wheel-mirror-incident) out of tuning. Freeze the source files before the first reply. Regenerate each of the five tool results from the preceding reply, then check all six answers with `python tools/mirror70.py`. Use `python tests/wheels_case_test.py` for the tool adapter and `python tools/reference70.py` to check the separate v57 outputs. Never run generated code to grade proposed edits.

For the [v71 fused panel](docs/FUSED_PANEL.md), keep a four-chunk control on the same binary. Use `fusion_window` to check the three list boundaries and every active panel and down value. Test the compact and activation changes alone and together. Include the cost of the extra Q4_K tail staging. Check both permanent and swept weight addresses. Run `python tools/fusion71.py` and `python tools/span71.py` for the probes. Keep wider Q8 position spans in tests.

Use `draft_mma --engine-shapes` for [stock Tensor Core profiling](docs/TENSOR_RATE.md). Separate live draft ranges from diagnostic proposal replay. Run `python tools/tensor71.py` for the offline checks. For changes to [graph lifetime](docs/PREFILL_GRAPHS.md), synchronize after prompt evaluation and checkpoint copies. Keep destruction time inside prefill. Compare immediate free bytes with the lowest reply-boundary reading. Run `python tools/retire72.py` for the fixed pilot. Preserve all failed guard checks and repeat from an empty state with a fresh label.

For the [six-chunk probe](benchmarks/README.md#v73-delayed-expert-tails), compare equal 3,072-position strips, including list construction, tail staging and down. Check every ranked output and both orders. Use `python tools/window72.py` for capacity and `python tools/strip73.py` for recorded measurements. A probe alone cannot establish a full-review improvement.

For [six-chunk integration](docs/SIX_CHUNKS.md), use the same binary with fused four-chunk and six-chunk windows. Keep graph retirement on in both arms. Verify the delayed input lifetime and the 425,472-byte scratch remainder. Include single chunks when comparing stage times. Run `python tools/session74.py`, `python tools/account74.py`, `python tools/narrow74.py`, `python tools/isa74.py`, `python tools/counters74.py` and `python tools/trials74.py`. The v75 `prompt_grid` probe uses the three large Q8 shapes at both prompt lengths. Use `python tools/grid75.py` to check all nine variants against their control.

For the [v76 sweep lifetime test](docs/SWEEP_LIFETIMES.md), use the six-chunk binary for both arms. Read each residual before writing its KV rows and preserve ascending window order on the compute stream. The native `verify` test must pass for every split. Check `python tools/sweep76.py`, `python tools/session76.py`, `python tools/overlap76.py`, `python tools/isa76.py` and `python tools/trials76.py`. Run `python tools/mtp76.py` to audit the [serial proposal budget](docs/MTP_BUDGET.md). Its assumptions apply only to the offline screen. Preserve the same graph retirement, host and device floors, and target sampling. Report explicit transfer time outside kernel intervals separately from full wall time.

For the [paired-load experiments](docs/PAIRED_LOADS.md) use the standalone `pair_words` and `joint_window` targets. Run `python tools/basalt70.py` to check the timings and original instruction fingerprints. Use the same executable with `-Q8Pairs` off and on, keep `-ZipQ8` enabled and hold all other options fixed. Leave probe-only repacking and joint output layouts out of production dispatch.

For [folded Q8](docs/FOLDED_Q8.md), keep the v76 settings in both arms of the same binary. Only toggle `--fold-q8` for prefill. Check the original kernel fingerprints as well as the four probe kernels. Two compiled controls changed scheduling between v76 and v78. Include packing in comparisons, check the 260-float input stride and count all eight expert IDs per token per layer.

For [compact routed down](docs/COMPACT_DOWN.md), leave folding off and toggle only `--compact-down` with the v76 six-chunk schedule. Compare all eight ranked outputs, including maximal pair, single and short lists. Keep the gate schedule and activation panel alive through the final down grid. Check `tools/compact81.py`, `tools/isa82.py`, `tools/reuse82.py`, `tools/session82.py` and `tools/trials82.py`. The follow-up study below tests the estimated coverage.

For the [32-route gate](docs/QUAD_ROUTES.md), compare `--quad-gate` on and off with `--compact-down --lean-reserve` in both arms and folding disabled. The memory setting changes fixed checkpoint traffic. Check all six transfers and zero agent checkpoint copies. Test `tools/quad83.py`, both `isa` and `trials` scripts for v84 and v85, `tools/session85.py` and `tools/control85.py`. Retain guard failures separately. Require bitwise agreement through ranked scatter, the original ordered route and draw digests and each visible ID. The two sub-300 fixed replies prevent promotion.

For [v86–87](docs/FORMAT_DOWN.md) and [v88–89](docs/PACKED_NORM.md), use [separate paired runs](benchmarks/README.md#v86-through-v89-down-projections-and-residual-mixing) on the v85 settings. Change only `--q6-blocks` or only `--pack-norm`. Keep folding disabled. Check route and draw digests, every reply, guarded memory and both launch orders. `tools/session89.py` separates the five- and seven-kernel mixers from other Q8 products using the demangled signatures. Its mixer timeline overlaps the main timeline, so do not add them.

For [Q8 replay](docs/PROJECTION_ISSUE.md), use the [v90 instructions](benchmarks/README.md#v90-and-v91-projection-replay-and-shared-gate-inputs). `capture_q8` is a diagnostic. Its samples include model weights and private user state and must stay under ignored results. Match demangled specializations as well as grids. Compare compiled hashes, route and draw bytes, output IDs and fences. For [shared gate experiments](docs/SHARED_GATE.md), test the entire strip under both orders and both gate formats. Check `tools/issue90.py`, `tools/stage91.py`, `tools/known91.py` and `tools/isa91.py`. Separate the known-input graph and its transfer kernels from speculative verification. Do not infer higher throughput from width frequencies alone.

For a restart, use the [current objective and next test](docs/PERFORMANCE_GOAL.md#resume-here). Run `python tools/goal_budget.py` to compare the last accepted reference with the paired development control. Keep this calculation and the checkpoint together when advancing the control. Diagnostics alone do not change it.

For the [v92 gate study](docs/BALANCED_GATE.md), check `python tools/critical92.py` and `python tools/order92.py`. The optional `balanced_gate` target requires NVML. Preserve all 12 passes per case, the relative-order splits and clock endpoints. Use the [exposure table](benchmarks/v92-exposure.csv) to distinguish the two 32-route gate grids from the rest of the panel. It subdivides the existing v89 trace. Do not add its durations to v89.

For [sparse query locality](docs/QUERY_LOCALITY.md), follow the [v93–96 reproduction](benchmarks/README.md#v93-through-v96-sparse-attention). Keep selections private. Check `python tools/selection93.py`, `python tools/tiles94.py` and `python tools/isa95.py`. Keep the split index unsigned in the normal path. The signed control is retained only to reproduce the initial probe. Compare complete attention and combine time before considering any change to the prefill grid.

For [v97–99](docs/INDEX_REUSE.md), check `python tools/index98.py`, `python tools/reuse97.py`, `python tools/isa99.py`, `python tools/session99.py`, `python tools/trials99.py` and `python tools/request_pairs.py`. The [eight paired starts](benchmarks/README.md#v97-through-v99-projection-and-index-reuse) are complete. Use fresh labels and paths for new work. Hash inputs before launch, record CUDA modules from the live PID and profile separately. Keep `--quad-index` opt-in. Preserve v89 settings as the control.

For [v100 and v101](docs/WEIGHT_AND_GRID.md), check `python tools/reuse97.py`, `python tools/padding101.py` and `python tools/stride101.py`. Include conversion time and scratch for expanded weights. Keep grid dimensions independent of list capacity. Require full coverage of every list entry, exact ranked scatter, guards, synthetic skew and both timing orders.

For [v102–103](docs/QUERY_JOIN.md), run `python tools/join102.py`, `python tools/isa103.py`, `python tools/session103.py`, `python tools/joint103.py`, `python tools/trials103.py` and `python tools/request_pairs.py 103`. Use the [versioned launcher](benchmarks/README.md#v103-parallel-prefill-selection) with fresh labels for new comparisons. Keep the selector stream independent from next-layer transfers. Check the score-to-attention interval, including contention. Leave `--prefill-select` opt-in.

Check [the combined v143 runs](benchmarks/README.md#v143-combined-prefill) with `python tools/session143.py`, `python tools/joint143.py`, `python tools/phase142.py 143`, `python tools/trials143.py`, `python tools/request_pairs.py 143`, `python tools/variation142.py 143` and `python tools/goal_budget.py --latest`. Keep the seed 17 misses from both arms. Only the original v142 binary is valid for that export. Check [v144](docs/DRAFT_ALTERNATES.md) with `python tests/side144_case.py` and `python tools/side144.py`. Keep private proposal files local.

For v218 keep the original 128-thread `--lane-delta` reader available. Only add `--lane-delta-64` with `--lane-delta`, `--prompt-taps` and `--group-delta`. Check the untouched v147 flags, all five recurrence kernel fingerprints and both projections and routed windows before pricing the combined path. Use `tools/trials209.ps1 -Combined` for the order.

For [v214 and v215](docs/NARROW_DECISIONS.md), keep proposal audits private and apply measured times only after scheduling. For [v216 and v217](docs/LANE_DELTA.md#v216-recurrent-block-sizes), compare complete steps including preparation and the gate, verify both state boundaries and keep both orders. Check all four studies with the commands in [benchmarks](benchmarks/README.md#v214-and-v215-verification-reads-and-draft-value).

For [v210 through v213](docs/PREFILL_HEAT.md), charge deliberately added idle time separately and report full process latency. Use `python tools/heat210.py` for the four identical reviews. For weight conversion or thread block changes, compare executed instructions, L2 sectors and issue activity alongside balanced, unprofiled timing. Verify all nine Q8 panels and both original kernel fingerprints before interpreting results.

[v208 and v209](docs/PAIRED_STAGE.md) add opt-in `--paired-experts down|both` to `spec150` and the agent harness. Use only with ordinary `--eight-chunks`. Verify both staged activations and ranked outputs, then run the saved instruction, route and sampling checks in the [benchmark guide](benchmarks/README.md#v209-paired-experts-in-the-full-engine). Require independent fresh starts in opposite orders before drawing request-level conclusions.

See [v206 and v207](docs/Q6_PAIRS.md) for eight-chunk Q6_K down work. Compare the complete routed strip, including list construction, gate, tails and ranked scatter. Verify against the original eight-chunk kernel fingerprints and keep the paired scale experiment separate from qualified defaults.

Use [v202 through v205](docs/Q8_LOOP.md) for large Q8 loop comparisons. Verify the nine v90 operands and both production kernel fingerprints. Keep the replay targets out of normal builds. Treat Nsight stall samples and trace-weighted estimates as diagnostics. Require unprofiled paired requests before claiming faster prefill.

[v201 live phase aging](docs/LIVE_PHASE.md) uses the [three-arm review protocol](benchmarks/README.md#v201-live-phase-aging). Keep `--phase-aging` opt-in, use it with `--row-aging`, and switch score histories around the entire known input on the target stream. Validate `python tools/isa201.py`, `python tools/live201.py` and `python tests/live_phase.py`. Never include the three route and draw diagnostics in clean timing comparisons.

Check the [v199 and v200 GPU lookup replay](benchmarks/README.md#v199-and-v200-gpu-lookup-replay) with `python tools/lookup199.py`. Keep both phase replay macros test-only. Include explicit input and verification dispatch, scalar groups, rejected proposals and the original control fingerprints in any live test. Never pass synthetic router scores or the private fixture to inference.

For [v197 and v198](benchmarks/README.md#v197-gate-input-replay-and-v198-expert-retention) run `python tools/gate197.py`, `python tools/phase198.py` and `python tests/expert_phase.py`. Compare the ordinary benchmark with `python tools/base197.py path/to/spec150.exe`. Keep the gate permutation confined to the strip replay. Distinguish full tool-input phases from the 261 complete known batches and keep verification width one in full miss totals. Treat replay bytes separately from measured PCIe traffic.

Check [v194–197](benchmarks/README.md#v194-and-v195-routed-down-addressing) with `python tools/exposure194.py`, `python tools/address195.py`, `python tools/joins196.py`, `python tests/down_timeline.py` and `python tools/fold_gate197.py`. Preserve all 19 control fingerprints and include record preparation in comparisons. Keep both addressing variants test-only. Treat the cold branch delay as an observed completion difference, never as measured PCIe time.

The eight v192 requests are complete. Preserve the reverse review loss and all 12 fixed rates per arm. Check `python tools/trials192.py`, `python tools/request_pairs.py 192` and `python tools/drift193.py` offline. The 43 changed symbols refer to the rejected build. Do not attribute timings to it. Keep `--reuse-prefill` experimental and use fresh labels.

For [v192](benchmarks/README.md#v192-combined-prefill), build both CUDA translation units with the CMake target. Verify `python tools/isa192.py`, `python tools/session192.py` and `python tools/impact192.py`. Check the complete graph launch difference in each sweep. Identify the Q6 fallback by the full mangled name, since many active specializations share its short name. Treat row counts as logical positions when the layer-zero graph restores duplicate rows.

Check [v189–191](benchmarks/README.md#v189-through-v191-prefill-experiments) with `python tools/graph189.py`, `shared190.py`, `wall190.py`, `rows191.py` and `wall191.py` in the same directory. Enqueue pageable host input copies on the nonblocking graph stream and synchronize before releasing the host buffer. Compare all FP32 output bytes with `memcmp`. Include all-unique inputs and last-word differences when testing duplicate detection.

Check [v187–188](benchmarks/README.md#v187-and-v188-residual-mixer-conversion) with `python tools/byte187.py`, `python tools/byte187.py 188` and `python tools/wall187.py`. Compare each logical folded activation after undoing any layout change. Retain exact checks on the full 260-column record and mixed output. The adjacent-pair result includes the conversion saving. Test injected inputs and actual graph replay before promotion.

The [v183–186 routed gate tests](benchmarks/README.md#v183-through-v186-routed-gate-reuse) use `python tools/tiles183.py`, `python tools/linked184.py`, `python tools/order184.py`, `python tools/coverage186.py` and `python tests/gate_panels.py`. For new gate schedules, compare activations on the same route list, then compare every ranked output against an independent list. Include selection, weight expansion, misses and tails in the timer. Keep host checks outside timing and avoid constructing a diagnostic string on every successful value.

For [v180–182](benchmarks/README.md#v180-and-v181-verification-and-gate-order), run `python tools/profile180.py`, `python tools/stripe181.py` and `python tools/powers182.py`. Attribute earlier graph work by launch correlation ID. Subtract overlapping publication and rollback before adding their durations. Use the isolated `striped_gate` profiler with the 640 MiB guard. Never profile the gate replay with full-model backup.

All [eight v179 starts](docs/SIGNED_PROMPT.md#v179-paired-requests) are complete. Run `python tools/trials179.py`, `python tools/request_pairs.py 179`, `python tools/sweep121.py 179`, `python tools/variation142.py 179`, `python tools/verification161.py 179` and `python tools/floors179.py` offline. Preserve the three fixed floor misses and the reverse review prefill regression. Keep v147 as control. Never reuse a completed label.

The [v179 parity projection](benchmarks/README.md#v179-four-stage-signed-q8-prefill) uses `--parity-prompt` with v147, separately from `--signed-prompt`, `--q8-pairs` and streaming verification. Verify with `python tools/isa179.py`, `python tools/session179.py` and `python tools/packs179.py`. Use the full signature and preceding same-stream pack to identify large products. A grid alone conflates two reduction sizes.

Run `python tools/early176.py`, `python tools/reuse97.py` and `python tools/trace177.py` for [v176–178](benchmarks/README.md#v176-through-v178-mixer-and-q8-replays). Keep mixer reads after the barrier. Compare the four-stage signed projection with both v147 and the signed-only arm. Include packing and check the original and folded outputs at 240 and 256 positions.

Check [v173 and v174](benchmarks/README.md#v173-and-v174-q6_k-products) with `python tools/strip173.py`, `python tools/strip173.py 174`, `python tools/price174.py` and `python tools/steady174.py`. Keep preparation inside the budget for any bounded cache. The split projection grids regressed even before setup. Run `python tools/placement163.py 175` for [wider mixer tiles](benchmarks/README.md#v175-mixer-tile-size). Preserve the original down tile and compare complete mixers.

Run `python tools/capture170.py`, `python tools/gates170.py`, `python tools/reuse97.py` and `python tools/six172.py` for the [v170–172 evidence](benchmarks/README.md#v170-expert-load-policies). Keep the gate replay records private because they include weights. Keep ordinary expert loads and the original four-row Q8 layout. Retain compact Q6_K weights. Keep research-only results out of releases.

For [v169](benchmarks/README.md#v169-signed-prefill-with-streaming-verification) use `python tools/session169.py`, `python tools/projections149.py`, `python tools/trials169.py` and `python tools/interaction162.py 169`. Both arms retain streaming verification. The reverse pairs regressed. Keep the signed combination opt-in.

For [wide Q8 load experiments](benchmarks/README.md#v165-through-v167-wide-q8-replay), use `python tools/cache165.py` to verify both production fingerprints and the repeated unroll result. Use `python tools/graphs168.py` to check graph order and exposure. Preserve the private v90 samples and profile databases locally.

For [residual block placement](benchmarks/README.md#v163-residual-mixer-placement), check both `python tools/placement163.py` and `python tools/placement163.py 164`. Keep the panel, output and fence checks in the standalone probes. Both use the original mixer as their control.

For [v162](benchmarks/README.md#v162-ten-chunks-with-streaming-verification), both arms use the v161 executable with streaming on. Audit `python tools/session162.py` and `python tools/route162.py`, then check the paired requests with `python tools/trials162.py`, `python tools/verification161.py 162` and `python tools/interaction162.py`. Keep full-window and remainder counts separate. Compare the same number of positions when sweep sizes differ.

For [narrow Q8 input tests](benchmarks/README.md#v158-through-v161-narrow-inputs-and-sharing), run `python tools/probe158.py`, `python tools/stream160.py`, `python tools/session161.py`, `python tools/trials161.py` and `python tools/verification161.py` offline. Keep `--stream-narrow` opt-in. The v161 integrated build contains both eight- and ten-chunk paths. Compare with unchanged candidate flags on both sides when isolating a prefill change. The v158 private tensors use backbone layer numbers. Keep the GDN and QSA index conversions in the test-only capture. Check all four projection fingerprints against v147 before interpreting replay data.

The [v154 ten-chunk comparison](benchmarks/README.md#v154-ten-chunk-integration) is complete. The opt-in path requires `--eight-chunks` and `--ten-chunks`. Keep v147 as the development control. Check `python tools/goal_budget.py --restart` for the current experiment, both orders and unrounded gate decisions. Validate v154 with `tools/isa154.py`, `tools/session154.py`, `tools/route154.py` and `tools/trials154.py`. Preserve the 16-route Q6_K down path and the same planner decision for staging and residual addressing. Only the host tests cover the near-capacity 19-plane fallback. The [v155–157 replays](benchmarks/README.md#v155-through-v157-offline-experiments) do not change runtime settings.

The [v149 comparison](benchmarks/README.md#v149-signed-q8-on-eight-chunk-windows) is complete. Keep signed conversion off on the v147 development path. Run `python tools/projections149.py` and `python tools/frontier150.py` offline. The latter uses hindsight for cost analysis only. Preserve the separation between frozen outputs and live scheduling. Update the [restart checkpoint](docs/PERFORMANCE_GOAL.md#resume-here) with the latest trials link whenever `latest_series()` changes. Check both launch orders with `python tests/goal_restart.py`.

The [v148 comparison](benchmarks/README.md#v148-compact-attention-on-eight-chunk-windows) is complete. Check it with `python tools/interaction148.py`, `python tools/trials148.py` and `python tools/variation142.py 148`. Keep the reverse review regression. Never reuse completed labels. The v148 switch pair is experimental and remains off for v147 comparisons.

Print the current objective with `python tools/goal_budget.py --restart`. The [live checkpoint](docs/PERFORMANCE_GOAL.md#resume-here) takes precedence over older suggestions. Use [v147 reproduction](benchmarks/README.md#v147-mixed-expert-windows) to check the integrated trace and all eight completed starts. Use v147 for the next prefill comparison. Keep v131 as the six-chunk fallback. The only experimental flag for that comparison is `--eight-chunks` on the v131 command line. Preserve every label and the 640 MiB floor. Use fresh labels for any new combinations. Keep row aging separate.

For [v145–146](benchmarks/README.md#v145-and-v146-larger-expert-windows) run `python tools/window145.py` and `python tools/strip146.py`. The optional `eight_window` target checks equal 6,144-position strips. Retain six chunks for production. The v147 verifier borrows the score buffer and normalization workspace only for the larger opt-in path. Recheck activation reuse, records, residual loans, shared projections, tails and ranked scatter after any layout change. Preserve the 640 MiB guard.

For [v140–142](benchmarks/README.md#v140-through-v142-signed-q8-projections), run `python tools/mix140.py`, `python tools/isa142.py`, `python tools/session142.py`, `python tools/phase142.py`, `python tools/trials142.py`, `python tools/sweep121.py 142`, `python tools/request_pairs.py 142` and `python tools/variation142.py`. Separate the Q8 products using input width as well as grid. Compare `--signed-prompt` against v131 settings in the same executable. Preserve both execution orders and the complete process timings. Use [the restart guide](docs/PERFORMANCE_GOAL.md#resume-here) for the next measurements.

Check the [v137 trial](benchmarks/README.md#v134-through-v137-compact-attention) with `python tools/trials137.py`, `python tools/sweep121.py 137` and `python tools/request_pairs.py 137`. Keep `--bounded-values --prompt-filter` together only for that experiment. Preserve the reversed review process loss and retain v131 for the next control. For the original unbounded `--quad-values` kernel use commit `858c13d`. Its instruction hash changed in the register probe.

Use [v131](benchmarks/README.md#v130-and-v131-paired-attention-values) as the earlier six-chunk control. Run `python tools/session131.py`, `python tools/sweep121.py 131` and `python tools/request_pairs.py 131` offline. `--pair-values` needs fresh 33-split fast attention and excludes `--eight-heads`. Keep `--row-aging` separate until its interaction is measured. The [v128 tests](docs/EXPERT_INTERSECTIONS.md#matched-reviews) covered review only.

Resume at [the current objective](docs/PERFORMANCE_GOAL.md#resume-here). Run `python tools/goal_budget.py` for remaining gaps. [v121](docs/TRIPLE_GATE.md#v121-paired-requests) failed to improve prefill in both orders. Leave `--triple-gate` off. It requires `--quad-gate` and excludes `--fold-q6`. [v122 and v123](benchmarks/README.md#v122-and-v123-shared-expert-overlap) are test-only. Graph replay exposed the CPU return transfers.

Use paired values on top of [v117 settings](benchmarks/README.md#v116-and-v117-post-attention-mixer) for new prefill comparisons. Keep both controls. `--inject-mixer` requires `--fold-mixer`. Keep v105 as the earlier development comparison. Both arms passed fixed in v121 but each missed once in v117. Run `python tools/width117.py` for narrow verification costs.

[v114 mixer integration](docs/FOLDED_MIXER.md#v114-paired-requests) is complete. Use [the v114 reproduction guide](benchmarks/README.md#v114-mixer-integration) and [restart point](docs/PERFORMANCE_GOAL.md#resume-here). `--fold-mixer` requires `--pack-norm`. The two new kernels are in `src/folded_mixer.cuh`. Keep v105 as the control and v114 as a prefill candidate. One fixed reply missed 300 tok/s. Run `python tools/reuse115.py` for the rejected offline draft reuse study. Never feed recorded decisions to live inference.

[v112 Q6_K stores](docs/ROUTE_FOLD.md#v112-paired-requests) are fully tested on the fixed and review development tasks. See [reproduction](benchmarks/README.md#v112-folded-q6-windows) and [restart point](docs/PERFORMANCE_GOAL.md#resume-here). Keep `--fold-q6` off. Use `python tools/request_pairs.py 112` and `python tools/sweep112.py` offline. Do not repeat the v109–111 screens. Exclude v110 timings. Preserve the original control store expression and verify all GPU instruction hashes before timing.

The [v106–108 packed reader](docs/LANE_DELTA.md) replays, profile and [eight starts](benchmarks/README.md#v108-packed-recurrent-inputs) are complete. Run `python tools/lane106.py`, `python tools/unroll107.py`, `python tools/isa108.py`, `python tools/session108.py`, `python tools/trials108.py`, `python tools/request_pairs.py 108` and `python tools/sweep108.py` offline. Leave `--lane-delta` off in the v105 control.

For [v104–105](docs/PARALLEL_TAPS.md), use `python tools/taps104.py`, `python tools/isa105.py`, `python tools/session105.py`, `python tools/trials105.py` and `python tools/request_pairs.py 105`. The [eight starts](benchmarks/README.md#v105-parallel-prompt-taps) are complete. Use v89 settings plus `--prompt-taps` as the new development control. Keep both sparse scheduling switches off. Preserve the unmodified raw projection and the history snapshot until the fused reader finishes. Reclaim attention scratch only after the grouped state update. Keep short inputs, journals and decode on their existing paths.

## Research version tags

- Give every numbered experiment an immutable annotated `research/vN` tag when its evidence is committed. Include successful, failed, inconclusive and probe-only experiments. Use the actual version number, for example `research/v217`.
- Prefer the exact version-specific source commit. If several experiments share a commit, tag each version and identify the grouped evidence checkpoint in each annotation. For historical evidence record which files or results survive and whether an exact source snapshot is missing. Never imply that a grouped checkpoint reproduces an individual binary.
- Check local and remote tags before creating one. Never reuse, replace, move or force-push a tag. Use the GitHub bot and verify the tagger name and email. After pushing, compare the remote annotated tag object ID and peeled commit ID with the local tag object and intended commit.
- Research tags are independent of release qualification. Preserve existing releases and their tags. Apply the criteria below before publishing any stable release or prerelease.

## GitHub releases

- Publish a release for every stable, measurable improvement that users can reproduce, even a small one. Group the implementation and its validation into one milestone. Keep probe numbers, documentation-only changes, isolated kernel wins and inconclusive results in the research history.
- At each benchmark decision, record whether the change qualifies for a stable release, a prerelease or neither. State the evidence and remaining limitation in the experiment report. Revisit deferred improvements when their missing checks pass.
- For performance changes, compare matched end-to-end requests from independent starts in both orders. Report the control, workloads, variability, task checks, context, precision, memory guard and any regressions. Check the unrounded fixed minimum and pooled rate. Keep evidence for failures. Claim only the workloads the measurements support.
- Reserve stable releases and GitHub’s Latest designation for qualified builds. Use a clearly labeled prerelease for a repeatable opt-in improvement that passes its workload checks while broader qualification is outstanding. Keep the last qualified release linked and available for rollback.
- Tag the exact tested revision containing the source and results. Use `v0.<milestone>.0` for this research series and `-preview.N` for prereleases. Never move a published tag. Check existing tags and releases first. Use the GitHub bot wrapper and verify the remote commit, release notes and status after publishing.
- Write concise notes covering what changed, how to enable it, measured gains and limitations. Link to the versioned build guide, raw comparisons and technical report. Keep private traces, model files and prompts out of release assets. Keep experiment history in the docs and the main README focused on usage and qualified results.

## Repository operations

- In a checkout with `.codegraph/`, use CodeGraph first when locating or tracing code. Skip it in unindexed checkouts.
- On the owner's workstation, use the configured GitHub bot wrappers for repository reads and contributions. Personal mode requires explicit approval for the specific operation.
