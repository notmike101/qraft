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
