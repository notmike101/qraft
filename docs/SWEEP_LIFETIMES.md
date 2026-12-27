# Shorter lifetimes for prefill scratch in the KV cache

[Six-chunk measurements](SIX_CHUNKS.md) · [Planner](../src/prefill_chunks.h) · [Allocation and stream order](../src/engine.cuh) · [Capacity cases](../benchmarks/v76-capacity.csv)

## Hypothesis

The first [six-chunk implementation](SIX_CHUNKS.md) still loads the same expert banks four times in the 192,574-token review. A full sweep consumes about 7.30 GB of host-to-device weight transfers. Most of the copies overlap computation. The last sweep has only 70 chunks and about 96 ms of explicit copies outside kernel execution. Reducing the sweep count alone is unlikely to save seconds. Moving the boundaries could also eliminate most of the individual expert dispatches at the ends of sweeps.

## What can safely overlap

A chunk contains 256 positions. A residual plane holds 8,192 FP32 values per position, taking 8 MiB. An attention layer's KV row is 1,024 halves. A residual spans 4,096 KV rows, equivalent to 16 chunks. During prefill the early layers can temporarily store residuals in rows of later attention layers. Those layers have yet to produce the KV entries for the same part of the prompt.

The original planner leaves a gap as long as all borrowed residuals before the first plane. That is safe even if every residual must survive until the end of the last stage. In Qraft the last stage reads the planes in order. Its device copies place every residual of a window in scratch **before** the first layer in that window writes KV. The copies and graph launches are ordered on one stream. Attention and recurrence still run in the original token order. No earlier layer can write into these cache layers.

Let `L` be the number of late attention layers, from one through ten. Assign plane `j = qL + r` to late layer `r`, with zero-based indices. Place each stripe of up to `L` planes after a gap of `min(borrowed, L)` chunks. Its row offset, measured in chunks, is `gap + 16q`. With at least one full stripe this is at least `j+1`, since `r < L ≤ 10`. For fewer than `L` total planes, the gap alone is at least `j+1`. Consecutive planes in the same layer start 16 chunks apart. The planner also requires the last plane to end within the allocated context. It never uses a committed KV row. A change to out-of-order processing or to the final stage's stream dependencies would require a new proof.

The second change reserves 22 planes at the beginning of the parked draft arena for input records, up from 19. Each record is 2,308 bytes. That raises the input limit from 269 to 312 chunks and reduces permanent residual slots from 88 to 85. It reserves no new device storage. Maximum pinned staging on the host grows from 151.575 to 175.805 MiB. The draft feature region stays live, with the same shadow copy and restore inside request timing. The same RAM and VRAM floors apply.

## Choosing the boundaries

[The independent Python calculation](../tools/sweep76.py) uses only the available cache rows, model split, allocation sizes and number of prompt chunks. Selection uses no routes, future replies or measured token frequencies. The screen covers 19–25 reserved input planes and both lifetime policies. The 22-plane reservation produces the minimum possible leftover count on both opening lengths and reaches three sweeps on both. The other combinations below separate the two changes.

| Input planes | KV gap | 150K sweep lengths | Review sweep lengths | Review leftovers in layers 2–39 |
| ---: | --- | --- | --- | ---: |
| 19 | All borrowed | 269, 192, 124 | 269, 242, 170, 70 | 494 |
| 22 | All borrowed | 277, 187, 121 | 312, 225, 157, 57 | 266 |
| 19 | One stripe | 269, 240, 76 | 269, 269, 193, 20 | 494 |
| 22 | One stripe | 312, 213, 60 | 312, 288, 151 | 38 |

The 751 complete review chunks require the same 30,040 layer-chunk computations. The new plan runs 4,750 six-chunk expert groups and 1,540 singles, including 1,502 calls in layers 0–1. The original plan needed 4,674 groups and 1,996 singles. The last 318 positions still follow the normal tail path. At 150K the 585 complete chunks use 3,686 groups and 1,284 singles, followed by 240 positions. Each review sweep needs 15 weight transfers, including the last two that restore both banks. Three sweeps need 21,894,266,880 bytes, down from 29,192,355,840. The 150K plan still transfers 17,515,413,504 bytes.

## What the GPU actually did

[Disassembly checks](../benchmarks/v76-instructions.csv) found exactly the same machine code in all 480 CUDA entry points, totaling 457,440 static instructions per build. The experiment changes the schedule, memory lifetimes and amount of traffic. It calls the same GPU code.

The [host planner change](https://github.com/notmike101/qraft/commit/2ba4d4e9646fe85b2589b4651c5734259ccc078f) is selectable with `--drain-sweep` in a fresh six-chunk run. The native `verify` test checks all 40 choices of the final stage's starting layer, three permanent slot counts and each possible number of remaining chunks through 1,024. It checks bounds, ordered reuse, layer ownership and a disjoint region for every borrowed plane. The loader, graph retirement and host memory floors remain in effect.

[The new Nsight Systems run](../benchmarks/v76-sweeps.csv) confirmed three sweeps and 45 swept weight transfers, down from 60 in [the v74 trace](../benchmarks/v74-sweeps.csv). The four-turn replay matched [every route and all draw bytes](../benchmarks/v76-checks.csv), target IDs, output bytes, rollback counts and expert and KV counters. The 2,429 verification ranges retain their widths and graph node counts.

| Review sweep ranges | v74 | v76 |
| --- | ---: | ---: |
| Explicit host-to-device copies, including inputs | 29.636 GB | 22.338 GB |
| Device-to-device copies | 183.052 GB | 183.052 GB |
| Host-to-device copy time | 4.599 s | 3.463 s |
| Of which overlapped kernels | 3.874 s | 2.457 s |
| Of which ran with no kernels active | 0.725 s | 1.005 s |
| Exclusive grouped and individual routed stages | 47.683 s | 47.641 s |
| Exclusive Q8 projections | 71.507 s | 71.851 s |
| Union of kernel intervals | 161.930 s | 162.378 s |
| Elapsed sweep time | 163.475 s | 164.265 s |

Fewer host-to-device bytes saved 1.137 s of summed copy time, yet the [profiled sweep spans](../benchmarks/v76-timeline.csv) grew by 0.790 s. [Per-copy accounting](../benchmarks/v76-overlap.csv) intersects copies with the kernel timeline and then locates the host API calls active during uncovered intervals. It reproduces the complete exposed time independently for each sweep.

The first sweep accounts for the inversion. The first bank and input transfer took 99 and 103 ms uncovered in the two traces. During the remaining 14 bank transfers, uncovered copy time grew from 312 to 683 ms. Of that time, 162 and 533 ms respectively coincided with the host in `cudaStreamBeginCapture`. Later sweeps had only 14–15 ms of uncovered time across these same 14 transfers. The before-and-after traces came from separate starts. Overlap with an API call does not prove that changing that call would recover the interval. The trace also includes CUDA graph node instrumentation. Only independently timed starts can show whether removing a sweep reduces request latency.
