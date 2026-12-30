# Dynamic 3.5 on Qraft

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
