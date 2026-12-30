# Dynamic 3.5 on Qraft

**Qualification update.** [v230–234](DYNAMIC35_GOAL.md) adds the independent sampler audit and real Q5 runs. Q5 fits both contexts on the tested system but misses the performance and correctness gates. Keep v223 as the rollback.

## v224 • Directory probe

Start from [v223](https://github.com/notmike101/qraft/commit/a0dfad1fababf678843efca06f7ddfbdf46d40c0) on the research branch. Preserve [its two GGUF shards and draft](../benchmarks/v58-artifacts.csv). The [new model revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda) is a different target, even where block types match. Compare throughput, work and task correctness separately. Exact replay between two storage modes of the same target is required.

| Unsloth variant | GiB on disk | Type changes vs v223 | Loader implications |
|---|---:|---:|---|
| UD-IQ4_XS | 29.836 | 231 | IQ4_XS experts and changed attention |
| UD-Q4_K_XL | 34.102 | 2 | Q8_0 input and output. Same IQ4_NL lookup shard digest |
| UD-Q5_K_XL | 40.232 | 100 | Q5_1 lookup, Q6_K gates, new auxiliary matrices |
| UD-Q6_K_XL | 48.626 | 116 | Q8_0 lookup, Q6_K routed gates throughout |
| UD-Q8_K_XL | 59.057 | 552 | BF16 projections, Q8_0 experts and one singleton dimension change |

The system had 184.33 GiB free on the KIOXIA NVMe at selection. File size alone cannot determine fit on a 24 GiB 3090. Qraft maps the lookup shard, pins expert backing, then divides GPU memory among resident banks, KV, state, draft, staging, graphs and workspace. Measure with the 640 MiB device and 16 GiB host floors intact. Q4 is the first compatibility candidate. Higher formats require additional kernels or explicit placement work before a quality ranking is possible.

Run `python tools/layout224.py export` with requests installed, the original model in its standard location and an empty results cache to reproduce [the manifest](../benchmarks/v224-layout.csv). The script reads 16 MiB per remote shard. SHA256 values for complete files come from the pinned LFS index. Only the directory digests are calculated here. `python tools/fetch224.py UD-Q4_K_XL C:/models/Qraft-v35` separately verifies full payloads under the revision ID. The downloader refuses conflicting files and leaves a 40 GiB disk margin per shard. No release for a directory probe.

## External engine feasibility

Reviewed [Alexey Fateev's llm.asm](https://github.com/alesha-pro/llm.asm/tree/796c74be457307b3bc5319939b5fa923eb0ff760), its [custom MITNC-1.0 terms](https://github.com/alesha-pro/llm.asm/blob/796c74be457307b3bc5319939b5fa923eb0ff760/LICENSE), the boot path and [SM86 Linux path](https://github.com/alesha-pro/llm.asm/tree/796c74be457307b3bc5319939b5fa923eb0ff760/00-engine/kernels/sm86/qwen35-moe). Research by inspection only. No upstream code, fixtures or binaries incorporated. The UEFI path takes control of the machine and GPU. Loading PLE through block I/O at startup does not establish per-token SSD service. The Linux host requires native NVIDIA device nodes absent in this Windows environment. Neither is an appropriate executable comparison here.

For a future native comparison use a separately authorized isolated Linux 3090 host already running a supported driver. Audit source and build tools before running unprivileged. Verify the same supported GGUF digests and tokenizer, then freeze prompt IDs, caps, sampling and stop rules. Begin with greedy, MTP and other speculative paths disabled on both, 512 input / 64 generated, then increase occupied length to the common supported limit with output space reserved. Record load, cold and warm TTFT, actual input count, total generated IDs including EOS, visible IDs, elapsed time and task checks separately. No direct speed ratio until those conditions match. Do not boot the bare-metal image. Test general ideas independently in Qraft, starting with batched lookup reads versus its existing memory mapping.

## v225 • Dynamic 3.5 fixed and agent probe

Build just the research executable on Windows with the v223 toolchain.

```powershell
cmake -S . -B build/dynamic225 -G Ninja -DCMAKE_BUILD_TYPE=Release -DQRAFT_DYNAMIC35=ON
cmake --build build/dynamic225 --parallel 2 --target spec150
$env:QRAFT_DYNAMIC35_ROOT = 'C:\models\Qraft-v35\e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda'
python tools/dynamic225.py q225-fixed-a --launch build/dynamic225/spec150.exe
$first = (Get-ChildItem "$env:QRAFT_DYNAMIC35_ROOT/UD-Q4_K_XL/*00001-of*.gguf").FullName
python tests/answers150.py --gguf $first q225-fixed-a
$opts = Get-Content benchmarks/v223-agent.args
python tools/agent15.py cache q225-cache-a --candidate build/dynamic225/spec150.exe --history q223-cache-223-a @opts
```

Use unique labels, a local copy of the original history and the v223 DFlash2, selector and ranking artifacts. The old feature cache is incompatible. Use fresh prompts exclusively. This switch only targets spec150. The standard build, native MTP and serving configuration remain separate. Keep the dedicated BF16 draft projection. The target reads original Q8_0 embeddings through mapped pinned host memory. Its 248,320-row output uses packed signed bytes and FP16 scales in two planes. Four bounded stripes compact forward into the value plane and defer scale writes until all source stripes have been consumed.

[Planning replay](../benchmarks/v225-residency.csv) uses initial device free bytes and reservations from the first v223 fixed and cache starts, before padding. Run `python tools/residency225.py` after the directory probe. It reproduces the 10 and 13 host layers of the old model. The new Q4 requires 11 and 14, within limits of 12 and 15. Q5 would require 13 and 16, Q6 16 and 18, Q8 24 and 25. Even ignoring their new formats, the larger variants exceed at least one placement limit under these constraints. Different layer limits or a new scheduler could change that conclusion. This screen applies to the five dynamic variants studied.


Both Q4 shards matched their full SHA256 digests in the v224 manifest. The lookup file is a separately verified copy. CUDA 13.3 / MSVC 19.44.35228.0. The first build exposed a staging record assertion and a legacy MTP write. Updated the size check and rejected incompatible MTP. No inference ran with that build. The successful executable SHA256 starts with `81400987`. The new layout stages 1,168 instead of 2,308 bytes per token and looks up the 2,176-byte embedding on demand. This changes the sweep schedule and PCIe access pattern.

[Fixed trial](../benchmarks/v225-fixed.csv) on one independent start, 150,000 tokens fresh and five repeated replies. Load 9.523 s, prefill 115.165 s, first visible 116.562 s from request, process wall 137.350 s. Six EOS stops, 307.595 visible tok/s pooled, 4.203 visible intervals per round, 783.898 MiB minimum free. Historical v223 starts averaged 116.728 s and 317.766 tok/s. The fixed inputs matched. New weights changed outputs. All six recovered the key and passed 100 independent integer cases per function plus the fractional probe. Five passed their own five assertions. Seed 19 generated an incorrect expected value that joined intervals across a gap, although the function was correct. The executable ran while a short host-only compiler invocation occurred during prefill. This is exploratory evidence.

[Four-turn review](../benchmarks/v225-review.csv) with the frozen 74-file opening. The first request evaluated 192,574 tokens in 151.632 s, with 7.830 s load and 153.120 s request TTFT. The run ended at 198,875 occupied tokens, 909.898 MiB free, 4,196 visible tokens, 184.536 tok/s pooled, 150.851 tok/s follow-ups including waits and 194.102 s wall. Only two of four cue checks passed. The opening stopped at 32 visible tokens with a request to read another file, and the final handoff missed rollback. The middle two passed. The two historical v223 controls passed all four with 4,515 visible each at 193.949 and 194.057 tok/s. Different replies change subsequent context and costs.

**Decision** — Neither release nor preview. Q4 fits the measured workloads with the existing guard, but misses fixed and review performance gates and fails task checks. There is no demonstrated quality improvement or engine speedup. Preserve the pinned control and test storage modes against identical new-target replies. Rebuild the CSV files with `python tools/dynamic225.py q223-fixed-223-a q223-fixed-223-b q225-fixed-a --csv NEW.csv` and `python tools/review225.py OTHER.csv q223-cache-223-a q223-cache-223-b q225-cache-a` from the local logs.

## v226 • Bounded SSD lookup versus mapped and copied weights

The model card describes SSD support. In Qraft the original PLE table was already a read-only Windows mapping. A mapped range reserves address space, but the physical pages resident at each instant depend on the workload and the Windows cache. There was never a required 11.52 GB VRAM allocation to remove.

The [upstream host](https://github.com/alesha-pro/llm.asm/blob/796c74be457307b3bc5319939b5fa923eb0ff760/00-engine/kernels/sm86/qwen35-moe/host_qwen4.asm) stages a batch of token and n-gram lookups together. Our independent test keeps 16 exact 72-byte IQ4_NL rows per token and the existing CUDA expansion. It collects up to 4,096 positions per batch, sorts misses by page, coalesces duplicates and scatters each fragment back to its original slot. Cross-page rows are cached only after both fragments arrive. The key is the final table row, so replacement never changes any hash or value. The direct path uses a single submitting thread, a Windows completion port and up to 64 outstanding reads. It does not read through the payload mapping. None of these paths skips any expert computation.

Use the v225 CMake command with a new `build/dynamic226` directory and the same model environment. The fresh-only check now rejects legacy prefix features. Set `QRAFT_PLE_MODE` before each launch.

| Mode | Storage | What is timed |
|---|---|---|
| mapped (default) | Existing file mapping | Pages on demand, parallel gather. OS cache state uncontrolled |
| ram | Separate private 11,520,258,048-byte payload | Sequential copy in load, then parallel RAM gather |
| ssd | Unbuffered 4 KiB reads, 2,097,152 direct-mapped entries (152 MiB) plus queue and sort scratch | Empty application cache at launch, reused across replies |

Cold here means empty Qraft state and no application row cache entries. No system cache flush, storage reset or claim of cold NAND. Unbuffered reads bypass Windows file caching. Mapped page faults can be soft. Process counters include unrelated files and allocations within the CLI. Only explicit table bytes and read calls are attributed to PLE. The host probe uses an independent reference mapping outside timed lookup and checks every byte. Pass 1 repeats exactly the same positions after pass 0. Its scalar segment uses the first 394 committed tokens without speculative work. The real application has proposals, rejections and repeated prompts. Its later answers have different seeds, so they do not measure a perfect cache replay.

### Reproduction

Use the x64 VS environment from the project guide. Create fresh run names and retain the input logs. Run each app command only after the preceding process exits.

```powershell
cl /nologo /std:c++17 /EHsc /O2 /DQRAFT_DYNAMIC35 /I src /Fo:build\ple_probe.obj /Fe:build\ple_probe.exe tests\ple_probe.cpp
foreach ($trial in 'ssd-a','ram-a','mapped-a','ram-b','ssd-b') {
    $mode = $trial.Split('-')[0]
    build/ple_probe.exe $env:QRAFT_DYNAMIC35_ROOT results/q225-fixed-a/log.txt $mode *> "results/cpu226-$trial.log"
    if ($LASTEXITCODE) { throw 'lookup mismatch' }
}
python tools/storage226.py host
$names = @()
foreach ($trial in 'ssd-a','ram-a','mapped-a','mapped-b','ram-b','ssd-b') {
    $env:QRAFT_PLE_MODE = $trial.Split('-')[0]
    $names += "q226-$trial"
    python tools/dynamic225.py "q226-$trial" --launch build/dynamic226/spec150.exe
    if ($LASTEXITCODE) { throw 'application trial' }
}
python tools/storage226.py @names
python tools/dynamic225.py @names --csv benchmarks/v226-turns.csv
```

For a fresh export use a separate output checkout or unused CSV filenames. The exporters refuse to overwrite existing results. [Host evidence](../benchmarks/v226-host.csv) covers both orders. All 173,253,888 bytes per pass matched. First-pass SSD prompt gather took 1.689–1.699 s, warm 59–60 ms. The first 394 scalar lookups took 385–389 ms cold and 3.91–4.87 ms warm. RAM gather cost 27–31 ms for the prefix after a 3.18–3.33 s copy. Mapped gather took 60 ms then 27 ms with the OS cache already exercised.

### Application decision

[Six independent starts](../benchmarks/v226-app.csv) used one executable and the same v225 inputs, seeds and v223 tuning switches. All 36 replies matched v225 in target IDs, bytes, counts, rounds, proposals, acceptances and EOS. Every trial retained 783.898 MiB minimum free GPU memory. See [each reply](../benchmarks/v226-turns.csv) and [all stage counters](../benchmarks/v226-phases.csv). Load includes preload. TTFT starts at the request. Wall includes six answers and teardown. GPU clock and power means use samples at 90% GPU utilization or higher.

| Mode | Load s | Fresh 150K s | First TTFT s | Pooled visible tok/s | Process wall s | Peak working set GiB |
|---|---|---|---|---|---|---|
| SSD | 9.28 / 9.11 | 116.77 / 118.94 | 118.15 / 120.29 | 253.99 / 253.51 | 139.80 / 141.81 | 47.24 / 47.24 |
| RAM | 12.78 / 15.31 | 116.72 / 117.09 | 118.11 / 118.47 | 308.09 / 308.34 | 142.63 / 145.64 | 57.82 / 57.82 |
| Mapped | 9.05 / 8.99 | 117.88 / 116.91 | 119.22 / 118.26 | 237.42 / 307.10 | 141.28 / 138.42 | 47.15 / 47.25 |

The 150K fixture repeats many n-grams. In each SSD start the prefix needed just 67,874,816 unbuffered bytes for 2.4 million row requests. Generation read another 48,570,368 bytes in 11,858 calls. Lookup occupied 1.596 and 1.543 s across six replies, including rejected speculation. Relative to RAM, SSD cost 17.6% and 17.8% in generation but saved 2.83 and 3.83 s of process wall and about 10.6 GiB at peak. The original mapping already avoids the private copy. The mapped starts had similar page-fault counts yet very different generation speeds, with the slow run following the sequential RAM preload. Windows cache residency was uncontrolled. This comparison cannot establish the cause or a reliable mapped speed advantage. Additional high-entropy workloads would be needed to generalize.

**Keep mapping.** Neither direct storage mode earns a release. Unbuffered lookup is viable when a bounded cache is necessary, at a visible generation cost. The full copy offers consistent warm throughput at higher startup and memory cost. The observed changes in process wall do not demonstrate a repeatable win over the existing default. All modes share v225's task failures.

## v227 • Eight independent NVMe readers

[Four host replays](../benchmarks/v227-host.csv), single queue / eight readers / eight readers / single queue. Each reader owns an independent file handle, file position and aligned page buffer. A join precedes publication. All bytes matched. Cold prefix time increased from 1.707–1.729 s to 2.041–2.059 s, and cold scalar time increased from 388–389 ms to 448–458 ms. Warm prefix cost also rose. This host-only screen ran during the v226 CUDA build. Reject the added complexity, with no application performance claim or release.

Reproduce the exact host variant in ignored files, leaving the engine unchanged.

```powershell
Copy-Item src/ple_store.h results/striped227.h
Copy-Item tests/ple_probe.cpp results/striped227.cpp
git apply --unidiff-zero tests/striped227.patch
cl /nologo /std:c++17 /EHsc /O2 /DQRAFT_DYNAMIC35 /I src /Fo:build\striped227.obj /Fe:build\striped227.exe results\striped227.cpp
foreach ($trial in 'ssd-a','striped-a','striped-b','ssd-b') {
    build/striped227.exe $env:QRAFT_DYNAMIC35_ROOT results/q225-fixed-a/log.txt $trial.Split('-')[0] *> "results/cpu227-$trial.log"
    if ($LASTEXITCODE) { throw 'lookup mismatch' }
}
python tools/storage226.py striped
```

## v228 • Where the extra Q8 head cost lands

With v226's mapped storage, Nsight Systems captured the second fixed reply (seed 17) after a real cold prefill and matched both output ID streams. [92 output projections](../benchmarks/v228-head.csv) consumed 90.411 ms summed over a single stream, inside 1,188.168 ms of union GPU kernel time and a 1,675.604 ms first-to-last kernel span. That is 5.40% of the span. This is a kernel budget, not exclusive latency saved. Instrumentation changes clocks, memory reservation, sweep size and request time. Do not compare profiled rates with qualification results.

The SM86 research suggests sharing signed weights across input rows and packing once. Qraft already does the former for Q8, but a width of three padded up to four and six padded to eight. We tested Qraft's own 2,048-column panel kernel on the new vocabulary projection with widths 1, 2, 3, 4, 6 and 8, without the activation quantization used by some upstream IMMA paths. Every candidate includes input packing. The independent reference reads the actual GGUF blocks directly with matching FP32 multiply/add order and warp reduction. Random inputs differ on each of four order-reversed passes. [All 95,354,880 comparisons](../benchmarks/v228-replay.csv) matched bitwise across the baseline and three shapes. This checks the mathematical packing layout and kernel, with the separate end-to-end trial needed for the production stripe packer.

Shape 0 is v226, 1 uses one row per warp and 128 threads, 2 uses two rows per warp and 128 threads, 3 uses two rows per warp and 64 threads with less unrolling. Shape 2 cut mean width-3 time from 1.317 to 0.626 ms and width-8 from 1.317 to 0.950 ms. Weighted by the 6/21/10/5/14/36 observed launches, the isolated times sum to 104.24 vs 71.47 ms. Leave scalar alone. Try shape 2 for all five multi-row widths. No release for replay results.

```powershell
python tools/profile228.py capture
python tools/profile228.py
nvcc -arch=sm_86 -std=c++17 -lineinfo -Xcompiler=/utf-8 -O3 -DQRAFT_DYNAMIC35 tests/head228.cu -o build/head228.exe
build/head228.exe $env:QRAFT_DYNAMIC35_ROOT
```

Use the captured v226 executable, its mapped-b identity and logs. Run on an idle GPU and export into an unused results location. The source and trace driver were tested in the ignored results directory before archiving here.

## v229 • Exact-width Q8 output panels

The experimental standalone executable can now select the two-row panel only for the new Q8 head and only for widths 2, 3, 4, 6 and 8. It uses the existing FP32 verifier workspace and preserves scalar and unsupported widths. Both switches are off by default. The baseline v223 release and original weights are unchanged.

Build with the v225 instructions into `build/dynamic229`. Use the pinned revision, original DFlash artifacts and fresh historical fixture. For the comparison, the private RAM copy on both sides isolates computation from mapped page residency. The runner sets the switches in its own process and verifies target IDs and bytes against v225. For an individual experimental invocation set `QRAFT_Q8_PANEL_HEAD=1` before launching. Set it to `0` for the control.

```powershell
python tools/panels229.py --launch
$env:QRAFT_PLE_MODE = 'ram'
$opts = Get-Content benchmarks/v223-agent.args
foreach ($mode in 'panel','control') {
    $env:QRAFT_Q8_PANEL_HEAD = if ($mode -eq 'panel') { '1' } else { '0' }
    python tools/agent15.py cache "q229-review-$mode" --candidate build/dynamic229/spec150.exe --history q223-cache-223-a @opts
    if ($LASTEXITCODE) { throw 'review failed' }
}
python tools/panels229.py --review
```

The archived measurements used separate launcher processes per start and the offline form `python tools/panels229.py`. Use empty output destinations. [Starts](../benchmarks/v229-starts.csv) · [all 24 replies](../benchmarks/v229-turns.csv) · [resources](../benchmarks/v229-resources.csv) · [review](../benchmarks/v229-review.csv).

| Fixed 150K | First pair, control → panel | Second pair, panel → control |
|---|---:|---:|
| Pooled visible tok/s | 309.436 → 314.175 | 313.986 → 307.281 |
| Verification ms/round | 12.151 → 11.944 | 11.951 → 12.239 |
| Fresh prefill s | 115.545 → 116.235 | 117.049 → 117.003 |
| Process wall s | 145.622 → 145.050 | 146.245 → 145.801 |

The 12 replies per arm pooled at 308.355 versus 314.081 tok/s (+1.86%). Both paired improvements (+1.53% and +2.18%) matched output, EOS and speculation counts, with 787.336 MiB free. Worst panel reply was 291.103 tok/s. The change runs during verification. It did not speed up prefill. Process time fell by 0.572 s then rose by 0.444 s. Keep the original release. The first control also had a concurrent read-only log inspection during prefill, outside the projection timing. Phase timers, launch costs and wall time should be interpreted separately.

### Coding review and decision

One panel-first, control-second comparison on the same frozen 192,574-token opening, 74 files and four turns. The controller reused the opening and applied the same deterministic feedback rules. All 4,196 visible IDs, decoded bytes, stop flags, context counts, round counts and task outcomes matched the v225 run. Both arms ended at 198,875 occupied tokens, with 913.336 MiB minimum free. Verification was faster in this pair. The sample is too small to claim a replicated session gain.

| Metric | Control | Panel |
|---|---:|---:|
| Load (s) | 14.507 | 14.580 |
| Fresh prefill (s) | 155.041 | 154.016 |
| First request TTFT (s) | 156.542 | 155.519 |
| Pooled visible tok/s | 185.267 | 188.543 |
| Follow-up tok/s including waits | 151.301 | 153.475 |
| Full process (s) | 204.733 | 203.220 |
| Passed cue checks | 2/4 | 2/4 |

The panel applies after the cold prompt, so attribute no prefill change to it. Active clocks averaged 1,341 and 1,348 MHz respectively, at 293.54 and 294.66 W in samples at 90% or more utilization. Peak dedicated GPU usage was 22,660 MiB in both arms. Host working sets peaked at 57.77 GiB. The resource CSV reports sampled process and system values separately.

Retain behind the explicit switch for research. Neither release nor preview. The original Q4 control has better qualified results. The new target misses the 316 pooled and 300 per-reply fixed thresholds, falls below 190 pooled on review and still fails the opening and rollback checks. The changed target and prompt continuations prevent attributing those differences to the loader alone. No approximation, context reduction, service change or hardware tuning was used.

The fallback also built from this source with `-DQRAFT_DYNAMIC35=OFF`. Five CTest targets passed (verify, draw_policy, selector_test, host_budget and host_workers). The CUDA draft_stage test matched 2,605,056 outputs. This is a build and regression check. The original v223 binary and qualification evidence remain separate.
