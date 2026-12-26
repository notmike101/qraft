# Pairing routed expert projections during fresh prefill

[Qualification goals](PERFORMANCE_GOAL.md) · [Optimization roadmap](OPTIMIZATION_ROADMAP.md) · [Reproduction](../benchmarks/README.md#v64-paired-expert-routes) · [v63](Q8_TILES.md)

**Pairing expert tiles cut mean cold prefill by 3.32 seconds at 150K and 5.30 seconds at 192,574 tokens.** The whole session got shorter in each pair. The change helps during prompt evaluation. Streaming remained around 192 tok/s on the four-turn review and three fixed replies missed 300 tok/s. Keep `--pair-routes` experimental, v57 qualified and v4-slim available.

## What the user would see

These are eight [independent starts](../benchmarks/v64-attempts.csv) on one RTX 3090. Control and candidate used the [same native executable](https://github.com/notmike101/qraft/commit/242e2b5933b9dfd2d90ce8c2fefc14b010bab35f) with v63 settings. Only the candidate enabled `--pair-routes`. Each process evaluated the entire opening from empty state. No profiler ran during timed trials.

| Metric | v57 reference | Control | Paired routes | Goal |
| --- | ---: | ---: | ---: | ---: |
| Fresh 150,000 tokens | 155.853 s | 145.227 s | 141.905 s | ≤100 s |
| Fresh 192,574 tokens | 209.550 s | 194.459 s | 189.158 s | ≤135 s |
| Four-turn review | 186.734 | 192.021 | 192.077 | ≥300 tok/s |
| Follow-ups including first-token waits | 143.763 | 148.487 | 148.594 | ≥200 tok/s |
| Fixed replies pooled | 316.322 | 313.648 | 312.668 | ≥316 tok/s |
| Slowest fixed reply | 300.95 | 295.286 | 293.898 | ≥300 tok/s |

The paired prefill gains were **2.29%** and **2.73%**. The respective **8.95%** and **9.73%** reductions against v57 include earlier changes. With two pairs per workload, the individual observations matter. The review gained 7.50 s on the first pair and 3.11 s in reverse order. Its streaming rate shifted by +0.15 and −0.04 tok/s. Both fixed pairs streamed slightly slower with pairing. The switch does no work during verification.

| Review in run order | Prefill s | Cold TTFT s | Process s | Pooled tok/s | Slowest turn | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired A | 186.346 | 187.783 | 228.420 | 192.509 | 181.588 | 148.985 |
| Control A | 193.844 | 195.277 | 235.745 | 192.362 | 181.144 | 149.027 |
| Control B | 195.075 | 196.507 | 237.120 | 191.682 | 181.230 | 147.951 |
| Paired B | 191.969 | 193.399 | 233.969 | 191.646 | 181.262 | 148.204 |

The [request records](../benchmarks/v64-trials.csv) separate model loading, total setup, tokenization, prefill, first and last visible token and process lifetime. Timers overlap. TTFT starts at request processing after setup. Process time includes setup, tool waits and exit. Streaming uses total first-to-last intervals divided by total streaming time. Follow-ups use all 2,979 visible tokens over [three complete requests](../benchmarks/v64-waits.csv), including first-token waits.

The candidate averaged 6.056 s loading the model within 7.601 s of setup and 98.6 ms tokenizing. Mean TTFT dropped from 195.892 to 190.591 s and mean process time from 236.432 to 231.195 s. That works out to 19.77 and 19.30 visible tok/s over the entire candidate processes. All runs grew from 192,574 to 199,194 occupied tokens. Each produced 4,515 visible tokens.

| Review turn | Visible | Stop | Paired mean TTFT s | Control tok/s | Paired tok/s | Accepted / proposed |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1,536 | Cap | 190.591 | 181.187 | 181.425 | 669 / 1,009 |
| 2 | 612 | EOS | 1.536 | 194.978 | 195.524 | 283 / 394 |
| 3 | 1,185 | EOS | 1.753 | 204.961 | 204.084 | 589 / 798 |
| 4 | 1,182 | EOS | 1.734 | 193.294 | 193.665 | 544 / 811 |

The eight candidate turns streamed at 181.26–204.80 tok/s, median 194.54. The slowest 64-interval window reached 121.55 tok/s. Turn medians for token gaps were 6.19–6.52 ms and 95th percentiles were 13.72–14.63 ms.

| Fixed in run order | Prefill s | Cold TTFT s | Process s | Pooled tok/s | Slowest reply | Below 300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control A | 145.206 | 146.522 | 166.294 | 313.159 | 299.266 | 1 |
| Paired A | 141.747 | 143.072 | 162.931 | 311.550 | 293.898 | 1 |
| Paired B | 142.062 | 143.380 | 163.091 | 313.794 | 298.345 | 2 |
| Control B | 145.248 | 146.563 | 166.355 | 314.139 | 295.286 | 1 |

Each process generated six replies at 150K with seeds 16–21 and a 512-token cap. All reached EOS. Candidate model loading averaged 6.189 s within 9.114 s of setup and tokenization took 24.1 ms. Fresh TTFT fell from 146.543 to 143.226 s. Five warm starts per process took 0.32–0.38 ms to the first visible token. Mean process time fell from 166.325 to 163.011 s. The twelve replies ranged from 293.90 to 372.13 tok/s, median 309.14. The slowest window reached 217.12 tok/s.

The [validator](../tools/trials64.py) checked the inputs, tool feedback, model, draft, binary, runtime, options, target token IDs, rendered bytes, EOS, task checks, schedules, rollback counts and expert and KV transfers against v63. Both arms passed all four review cue checks. There were zero target fallbacks. The [limitations of the fixed exercise](PACKED_ACTIVATIONS.md#correctness-and-scope) remain. Exact parity on these prompts does not establish general task quality.

## Independent pytest incident

The kernel choice and native executable were frozen before introducing this [debugging exercise](../tools/pytest_case.py). It uses 28 files from pytest 9.1.1 and pluggy 1.6.0 in six read groups. The [file hashes](../benchmarks/v64-incident-files.csv) had zero matches among 241 distinct hashes in prior non-pytest local history manifests. That checks separation from those histories only. The opening contains 194,313 tokens and the last turn ends at 195,937. Each start performs a new tokenization and evaluation. Only the opening files were reused. The harness regenerated all replies and feedback.

| Process in order | Prefill s | First TTFT s | Full process s | Pooled tok/s |
| --- | ---: | ---: | ---: | ---: |
| Control A | 192.938 | 194.368 | 213.627 | 217.414 |
| Paired A | 190.349 | 191.775 | 210.839 | 216.573 |
| Paired B | 190.194 | 191.629 | 210.561 | 216.503 |
| Control B | 194.776 | 196.220 | 215.287 | 217.152 |

The [independent results](../benchmarks/v64-incident.csv) show a **3.59 s reduction** in mean cold prefill and **3.76 s saved** per process. Streaming slipped from 217.28 to 216.54 tok/s and follow-ups including waits from 178.22 to 177.82. The paired runs averaged 6.174 s to load weights within 7.727 s of setup, 140.2 ms for tokenization, 191.702 s for cold TTFT and 210.700 s in full. Follow-up TTFTs were 748–749, 179 and about 270 ms. The two short tool turns contain only 30 and 32 visible tokens, so rates on those turns carry less information than the longer handoff.

All four sessions generated 1,188 visible tokens with four EOS stops and 718 of 989 proposals accepted over 470 rounds. There were 74 skips, 147 rollbacks and no target fallbacks. The schedule, IDs, bytes, expert and KV misses, task results and tool feedback matched. Each process requested 7.499 GB for experts and 1.287 GB for KV. Peak sampled GPU memory was 23,230 MiB with 772 MiB minimum free at reply boundaries.

The model found the hook and producer, submitted two file edits that passed the restricted predicate evaluator and supplied all four regression rows correctly. The evaluator operates only on the allowed expression syntax. It never runs arbitrary model-generated Python. The fourth check verifies that a handoff mentions the expected symbols and files. On manual inspection the handoff claimed one code path recorded a teardown failure and used a heading suggesting the job went red. In the supplied adapter, teardown was ignored and the job incorrectly appeared green. **That explanation is imperfect despite all automated checks passing.** Keep this evaluation separate from the 74-file review and from width or kernel selection.

## What changes inside the engine

At each mixture-of-experts layer, Qraft sends each position to eight routed experts plus the shared expert. The [previous grouping code](../src/grouped.cuh) puts up to eight visits to the same expert in a tile. The gate and up projections use the same activations, but they had been looking them up separately. Even a very busy expert paid the weight decoding cost once per tile and per projection.

The [new path](../src/route_pair.cuh) does three things.

1. It stages four activations at a time in the order the current layer's router selected. Both the gate and up projections reuse that layout. Attention has already finished using its partial output buffer on this stream, so the stage borrows up to 30 MiB there. It adds no resident allocation.
2. It lets a warp process four output rows for up to 16 positions. Two regular tiles can use one copy of a weight block when they belong to the same expert. The original scheduler assigns each expert a contiguous region of the tile list. Starting at offsets divisible by 16, the kernel combines two tiles when at least 13 visits remain. A leftover group of five to eight visits uses a separate kernel. Groups of one to four still use their own short list.
3. Each result goes to its original token and route rank. Padding lanes never write. The reduction tree, FP32 addition order, residual state, router and expert weights remain unchanged.

The [engine dispatch](../src/engine.cuh) checks the packed layout, weight types, dimensions, available scratch space and a batch size of 240 or 256. This switch only runs during prefill. The Q4_K path stages the long list and keeps its usual short kernel. Q5_K stages both lists. The entire down projection retains the existing [v61 implementation](ROUTED_DOWN.md). Decode and cache admission are unchanged by this switch.

### Which experts got paired?

A separate four-turn replay recorded eight expert IDs per layer and prompt position using `--audit-prefill`. All 192,574 positions had eight distinct expert IDs in each of the 40 layers. The diagnostic reproduced target IDs, bytes, stops and traffic counters. It took place outside the timed trials. The raw log stays local. The engine never reads it.

The four full sweeps processed 751 chunks of 256 positions. The last 318 positions ran in two partial batches. The [aggregate routing counts](../benchmarks/v64-routing.csv) for full chunks contained 61,521,920 assignments. The scheduler reserved 71,015,036 positions across 7,075,003 regular and 3,603,753 short tiles. We could combine 4,910,670 regular tiles into 2,455,335 pairs, or **69.41% of regular tiles**. Exactly 2,164,333 regular tiles remained single. The number of activation slots stayed the same.

Counting each tile's logical request for packed gate and up weights once gives 13.731 TB before pairing and 10.590 TB after pairing. The calculation uses 589,824 bytes per Q4_K plane and 720,896 per Q5_K plane for one expert. These are logical reads across all layers and full chunks. Caching, activation traffic and hardware transactions affect measured DRAM reads. Host transfers use a separate path.

## Isolated CUDA results

The [test executable](../tests/route_pairs.cu) uses the actual expert assignments for layers 0 and 25 at offsets 0, 68,864, 132,352, 176,128 and 192,000. It also tests 240 positions starting at 149,760 from the same 74-file input. The route IDs and model tensors are real. The FP32 activations are generated from fixed seeds. Each alternative must reproduce the raw GGUF projection bits before timing. A separate check assigns all positions to the same eight experts. Output guards and the scratch guard catch overruns.

Each CUDA event covers four calls. Each call includes staging if used, the gate and the up projection on both lists, or activation and both down lists in the separate down test. Routing is held fixed. After one warm-up, eight passes alternate the order. Within each of four seeds, six snapshots and two orders, we take the median time for each arm. The [summary](../benchmarks/v64-summary.csv) reports the median percentage change across these 48 pairs and the worst pair. The [gate/up](../benchmarks/v64-pairs.csv) and [down](../benchmarks/v64-down.csv) tables include all 16,512 observations.

| Product and implementation | Arm | Median time saved | Worst pair | Wins out of 48 |
| --- | ---: | ---: | ---: | ---: |
| Q4_K gate/up, stage long tiles without pairing | 8 | 6.27% | −3.79% | 47 |
| Q4_K gate/up, pair without staging | 23 | −0.16% | −7.94% | 21 |
| Q4_K gate/up, stage and pair | 17 | **10.49%** | 3.69% | 48 |
| Q5_K gate/up, stage long tiles without pairing | 8 | 8.00% | 4.76% | 48 |
| Q5_K gate/up, pair without staging | 23 | −0.77% | −4.12% | 7 |
| Q5_K gate/up, stage both lists and pair | 26 | **13.07%** | 10.76% | 48 |
| Q5_K down, best paired alternative | 9 | −9.45% | −11.21% | 0 |
| Q6_K down, best paired alternative | 11 | −6.34% | −7.95% | 0 |

The fastest Q5_K median, arm 15, saved 13.36% but lost 22.20% in its worst pair. We selected arm 26 for consistency. No down variant won a pair, so the [down variants](../tests/down_arms.cuh) remain isolated tests. The comparisons on traced positions alone covered 2,888,826,880 candidate gate/up output floats and 2,390,753,280 candidate down outputs.

### Compiler and Nsight Compute

The [compiled instruction check](../benchmarks/v64-assembly.csv) uses `cuobjdump` to extract the 16-position kernels from both the test and native executables. The normalized instruction sequences matched across the two builds. Both selected kernels used 168 registers per thread. The Q4_K version unrolls two iterations and has an eight-byte stack frame with one static local load and one static local store. The Q5_K version unrolls one iteration with no stack frame. Static instruction counts describe the compiled loop body. Nsight Compute measures actual execution.

| Full gate/up operation at offset 132,352 | Control | Selected |
| --- | ---: | ---: |
| Q4_K warp instructions | 442.12 M | 382.81 M |
| Q4_K DRAM read | 333.50 MB | 361.05 MB |
| Q4_K local load sectors | 0 | 74,752 |
| Q5_K warp instructions | 478.74 M | 401.23 M |
| Q5_K DRAM read | 385.29 MB | 423.09 MB |
| Q5_K local load sectors | 0 | 0 |

The [Nsight Compute captures](../benchmarks/v64-compute.csv) include the staging launch. Both selected paths executed fewer instructions even as total DRAM reads increased. Pairing without staging produced 3.66 million Q4_K and 7.02 million Q5_K local load sectors. The staged kernels avoided most or all of this cost. We retained CUDA C++ for this experiment. A compiler comparison could use these identical routes, output checks and instruction counters.


## What delayed the review

A separate four-turn Nsight Systems capture used the same executable with draw logging. The [audit](../benchmarks/v64-audit.csv) found zero changes to the recorded target masses, feature hashes, draft confidences, matches or schedule relative to v63. The [sweeps](../benchmarks/v64-sweeps.csv) cover 192,256 positions. The [unprofiled progress log](../benchmarks/v64-chunks.csv) includes the final 318 as well.

| First position | Full chunks | v63 sweep s | v64 sweep s | v63 gate/up s | v64 gate/up with staging s | v64 H2D outside kernels s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 269 | 66.906 | 64.662 | 15.051 | 13.138 | 0.341 |
| 68,864 | 248 | 63.869 | 62.244 | 14.108 | 12.391 | 0.117 |
| 132,352 | 171 | 45.156 | 44.280 | 9.809 | 8.701 | 0.111 |
| 176,128 | 63 | 16.801 | 16.566 | 3.598 | 3.204 | 0.101 |

These are two diagnostic captures. The v63 capture comes from the [previous study](Q8_TILES.md). Total swept wall time fell from 192.732 to 187.752 s. The [routed operations](../benchmarks/v64-experts.csv) used 37.434 summed seconds for gate/up, including 0.760 s of staging, down from 42.567 s. The down projection held close to 25.27 s. The [largest remaining group](../benchmarks/v64-shapes.csv) is `zippedPrompt` at 73.258 s, plus 1.826 s to prepare the grouped inputs. Attention tiles and DeltaNet state updates took another 12.76 and 11.44 s respectively.

The v64 sweep intervals contained 185.692 s with at least one kernel active, 0.670 s of host-to-device copies outside kernels, 0.444 s of other copies alone and 0.946 s with neither. Summed kernel time was 185.737 s. Host gathering took 0.371 s and can overlap those intervals. The 29.636 GB of explicit host-to-device copies occupied 4.607 s, of which 3.936 s overlapped kernels. Another 183.052 GB moved on device. Hiding only the exposed copies cannot save the 54.16 seconds still needed on this opening. Concurrent traffic might also slow running kernels. These interval counts do not measure that contention.

[Hardware samples](../benchmarks/v64-hardware.csv) show PCIe 3.0 ×8 under load. The candidate review showed 100% median GPU activity in each prefill with median SM clocks of 1,365 and 1,335 MHz. CPU samples showed about 0.085 core during prefill. The first reply used about one core and reached median device RX of 1,068,505 and 912,500 KiB/s, versus 17,919 and 17,626 KiB/s in prefill. Sampling can miss bursts. The review requested 18.774 GB in 8,972 expert misses and 3.649 GB in 445,474 KV misses during generation. These are payload counts. No speculative expert fetch was introduced, so the change issued zero extra prefetch requests.

Peak sampled device use was 23,316 MiB on fixed and 23,194 MiB on the review. The minima at reply boundaries were 686 and 808 MiB respectively. Both exceed the 640 MiB guard. Candidate WDDM dedicated use reached 22,915 MiB, shared allocations reached 23,592 MiB, peak working set was 49,964 MiB and the lowest available system memory was 68,407 MiB. Peak sampled temperature was 79.12 °C. Mapped host allocations contribute to the shared counter.

### Why generation is still slower on real code

| Per process | Fixed six replies | Four-turn review |
| --- | ---: | ---: |
| Visible intervals | 2,125 | 4,511 |
| Verification rounds | 507 | 2,429 |
| Intervals per round | 4.19 | 1.86 |
| Draft tokens accepted / proposed | 1,624 / 1,944 | 2,085 / 3,012 |
| Rollbacks | 160 | 615 |
| Draft passes skipped | 0 | 504 |
| Mean summed draft time | 0.747 s | 2.723 s |
| Mean summed verification time | 5.994 s | 20.608 s |

The [current schedule](../benchmarks/v64-rounds.csv) offers 1.24 proposals per review round versus 3.83 on fixed. It accepts 69.2% versus 83.5%. Narrower rounds take less time, but the reduction in useful work per round is larger. In the review the target by itself exceeds the 15.037 s streaming budget by 5.571 s. Mean sampling, rollback and publication took 73.6, 12.2 and 68.4 ms respectively. Keeping the observed 2.88 s outside verification and the same number of rounds would require **5.00 ms of target work per round** versus 8.48 ms now.

In the [traced rounds](../benchmarks/v64-targets.csv), widths one and two accounted for 944 and 889 rounds. Across them the union of kernel activity was 13.195 s. The largest [exclusive contributions](../benchmarks/v64-verification.csv) here were joint projections at 0.978 s, narrow input at 0.922 s, tiled gates at 0.871 s, single gates at 0.718 s and team down at 0.713 s. An additional 0.739 s had more than one kernel active. None of the new prefill kernels ran during those rounds. Profiler overhead affects the recorded durations.

## Does a larger expert batch help?

The [route counts](../benchmarks/v64-windows.csv) predict that grouping two consecutive 256-position chunks within each sweep would reduce logical gate/up reads from 10.590 to 8.052 TB and the number of occupied or padding slots from 71,015,036 to 66,652,164. One expert can receive at most one visit per token. For 512 positions the existing per-expert array fits exactly. Long and short tiles together use at most (4,096 + 256 × 7) / 8 = 736 of 768 entries. Four and eight chunks exceed the supported bounds for some routing patterns.

The [512-position CUDA test](../tests/route_window.cu) compares two consecutive calls against one larger call with identical positions, per-token routes, input activations and model weights. It includes rebuilding the routing lists, staging inputs, and both projections. It excludes scoring the router, down projection, attention, recurrent state and the rest of the request. Every tested result matched the raw packed model calculation, including one case routing all 512 positions to the same eight experts and another with uniform routing.

The [1,920 event samples](../benchmarks/v64-window.csv) cover two seeds, layers 0, 7, 16, 23, 24, 25, 32 and 39 and five 512-token windows starting at 0, 68,864, 132,352, 176,128 and 191,744. A warm-up precedes twelve alternating passes. Each event covers six repetitions. [Paired results](../benchmarks/v64-window-summary.csv) use the median time per seed, layer, start and order.

| Gate and up | Two × 256 | One × 512 | Median saving | Worst saving | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 2,215 µs | 1,866 µs | 15.73% | 12.15% | 80/80 |
| Q5_K | 2,388 µs | 2,010 µs | 15.98% | 13.08% | 80/80 |

[Nsight Compute](../benchmarks/v64-window-compute.csv) recorded 737.6 → 500.2 MB of DRAM reads on Q4_K and 832.8 → 562.7 MB on Q5_K. Warp instructions fell from 772.8 to 639.0 million and from 803.2 to 672.5 million. Q4_K local load sectors **rose** from 147,456 to 195,584. The larger gate panel requires 46 MiB versus 30 MiB. A proportional saving on the 37.43 s gate/up group would be around six seconds before integration costs. This is an estimate only. **All timed v64 requests above used the 256-position path.** A larger expert group must maintain the exact attention and recurrent sequence, reuse existing scratch, and pass fresh process comparisons of its own.

## Would C++20 or LLVM IR help?

The [compiler probe](../tests/dialect64.cu) compiled the same production specializations with CUDA 13.3.73, `sm_86`, line information and [the two NVCC standard flags](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#std-c-03-c-11-c-14-c-17-c-20-c-23-std). Both device modules were byte-identical. For the paired Q4_K and Q5_K gate kernels and 2,048-, 4,096- and 8,192-input Q8 products, the [normalized instructions, register counts and stack](../benchmarks/v64-dialect.csv) matched the native v64 binary in both builds. There was no device-code reason to change the language standard. This probe does not measure host-only rewrites using new C++ features.

NVIDIA's [NVVM specification](https://docs.nvidia.com/cuda/archive/13.3.0/nvvm-ir-spec/index.html) describes how the CUDA frontend can emit LLVM-based NVVM IR for compilation to PTX. The local `nvvmLLVMVersion` query returned LLVM 7 for `compute_86`. We wrote the 2,048-feature four-position layout [directly in NVVM IR](../tests/zip_positions.ll), verified and compiled it through [libNVVM](../tools/nvvm64.py), assembled for SM 86 and compared with both CUDA C++ modules. This isolates the operation that rearranges activations. It does not replace the matrix multiplication.

The [driver harness](../tests/layouts.cpp) checked every output word against a CPU permutation, including guard space and random FP32 bit patterns. Each graph contained 128 launches rotating through 16 buffers. Four separate processes ran six warm-up passes and 30 measured passes per shape, alternating all six orders of three implementations. The [720 samples](../benchmarks/v64-layouts.csv) are GPU event times divided by the launch count.

| Positions | C++17 median range | C++20 change in time saved | Direct IR change in time saved |
| ---: | ---: | ---: | ---: |
| 240 | 5.352–5.444 µs | +0.01% to +0.28% | −0.07% to +0.30% |
| 256 | 5.607–5.715 µs | −0.08% to +0.21% | +0.27% to +0.80% |

[All three versions](../benchmarks/v64-layouts-code.csv) use 14 registers per thread, four global loads, one global store, 32 static instructions and no stack. Direct IR changed the instruction sequence. Even 0.8% of **all** 1.826 s of layout work would save only 15 ms. The tested shape covers a subset. No full-request gain is claimed. Keep C++17, and revisit code generation for an expensive inner loop where a specific change can remove work or spills.
