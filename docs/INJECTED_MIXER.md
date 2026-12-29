# Combining the attention update with the FFN mixer

Qraft updates four residual branches after attention. The feed-forward mixer immediately reads all four back for normalization. Can we keep the updated values in registers for that reduction, still write the full FP32 residual and preserve [v114](FOLDED_MIXER.md)'s two Q8 products?

## v116 scope and cost

[Trace matching](../tools/inject_cost.py) identifies 30,040 eligible updates in the [v114 review](../benchmarks/v116-windows.csv). There are two injections per block. The one after MoE has a different producer and consumer. Adjacency alone would include updates across block boundaries. The matcher checks the producer, alternation, stream and both following products.

The eligible injection and normalization occupied 0.784 and 0.577 exclusive GPU seconds. The down and up products added 4.375 and 4.067 s. The complete intervals spanned 9.809 s. Between injection and normalization there were only 6.9 microseconds of positive gaps in total. Small apparent overlaps in the trace contributed 1.14 ms. Eliminating dispatch gaps alone offers little. The opportunity is to remove a read of the residual and duplicate work.

## v116 probe

[The probe](../tests/inject_mixer.cu) uses FFN weights from layers 0, 13, 26 and 39 with synthetic activations, including zero and small values. Each 256-thread block processes four positions. Each thread updates eight columns per branch in normalization order. All four gains come from the final columns of the previous low projection. The probe poisons the other 256 columns. The same stream finishes reading the gains before the down product replaces them.

All three variants matched the control bitwise on the residual, normalized values, 260 low outputs, packed 256-column panel and final 2,048 outputs. That covers 4,850,688 floats at 256 positions and 4,547,520 at 240 per comparison. Buffer fences remained intact. Compute Sanitizer memcheck reported zero errors on the v116 and v117 probe builds.

[CUDA event samples](../benchmarks/v116-mixer.csv) include both products. Each timed group uses eight separate residual and gain inputs restored before the event, cycling through four sets of weights. Four independent processes alternated forward and reverse order for 20 measured passes per shape. Each number below is the median change across [eight comparisons](../benchmarks/v116-summary.csv) of ten-pass medians. All eight favored the combined kernel in each cell.

| Branches per block | 256 positions | 240 positions | Registers/thread | Achieved occupancy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | −4.158% | −3.652% | 48 | 51.63% |
| 2 | −3.967% | −3.240% | 80 | 26.31% |
| 4 | −1.903% | −1.126% | 168 | 16.55% |

[Nsight Compute](../benchmarks/v116-compute.csv) at 256 positions measured 23.968 + 19.744 µs for the original front end and 32.832 µs with one branch per block. The full sequence took 275.232 versus 262.560 µs. DRAM reads fell from 53.90 to 45.35 MB while writes rose from 13.63 to 16.39 MB. The wider blocks shared more input loads, but occupancy fell and the full sequences took 262.784 and 267.904 µs. None recorded local loads. Take only the one-branch version into the engine. Applying the 256-position event result to the joined intervals suggests approximately 0.41 s on review.

## v117 integration and trace

Use `--inject-mixer` on top of v114 with `--fold-mixer` and packed normalization enabled. The option defaults off. [Engine dispatch](../src/engine.cuh) checks the two Q8 shapes and restricts the new path to grouped, non-deferred post-attention updates. Decode, post-MoE injection, final mixing and unmatched shapes keep the ordinary path. [The combined kernel](../src/folded_mixer.cuh) uses existing storage with the same lifetime for each of the six chunks. [Instruction checks](../tools/isa117.py) matched all 507 prior kernels, the new kernel against the one-branch probe, and all seven probe kernels across builds.

[Nsight Systems](../benchmarks/v117-windows.csv) recorded 30,040 fewer launches, unchanged copy sizes and counts, and unchanged [draw and schedule checks](../benchmarks/v117-audit.csv) over 4,515 visible tokens. The joined intervals shortened by **0.397 s**. The table partitions trace time by exclusive kernel intervals, including time that overlaps a copy. Positive differences indicate savings.

| Start token | Update and normalization saved | Full FFN mixer saved including products | Whole sweep saved |
| ---: | ---: | ---: | ---: |
| 0 | 139.38 ms | 175.90 ms | 743.89 ms |
| 79,872 | 129.65 ms | 143.75 ms | 352.99 ms |
| 153,600 | 68.16 ms | 76.06 ms | 216.59 ms |
| Total | 337.20 ms | 395.72 ms | 1,313.47 ms |

The [full partition](../tools/sweep117.py) also shows 445 ms saved in other Q8 products and 255 ms in routed operations despite unchanged code there. The two captures were taken at different times. Attributing 1.31 s to this patch would overstate the evidence. Only paired unprofiled starts can test repeatability. H2D outside kernels totaled 1.007 s in [the new sweeps](../benchmarks/v117-sweeps.csv).
