# Qraft

Qraft (pronounced “craft”) runs **Qwen4-35B-A3B on a single 24 GiB RTX 3090**. It’s a standalone C++17 and CUDA text inference engine for Windows. Use `qwen.exe` for local prompts and `spec150.exe` for the experimental DFlash2 benchmarks. Ordinary scalar chat defaults to Qwen4 high effort and the recommended sampling profile; use `--reasoning-effort xhigh|high|low|off`, with optional `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, and `--repetition-penalty`. `--legacy-sampling` and historical fixture/compact/speculative benchmark switches keep the old diagnostic settings; the explicit model mode is not supported in experimental speculative/compact benchmark modes.

The two GGUF shards total about 33.75 GiB. Qraft reads n-gram embeddings from system RAM and caches frequently used experts in VRAM. On a cache miss it fetches the missing weights from pinned RAM. Each layer runs all eight experts the router selects from 256, plus the shared expert.

## Choose a build

- **[v57 stable](https://github.com/notmike101/qraft/releases/tag/v0.57.0)** is the qualified Q4 benchmark baseline.
- **[v223 source-build preview](https://github.com/notmike101/qraft/blob/v0.223.0-preview.1/docs/JOINED_DRAFT.md)** averaged 116.728 s for fresh 150K prefill and 154.445 s at 192,574 tokens. Its speculative verifier streamed 317.77 tok/s fixed and 194.00 tok/s on coding review.
- **[Experimental Q5 research](https://github.com/notmike101/qraft/blob/research/v265/docs/DYNAMIC35_GOAL.md)** remains unqualified. Q5_K_M is a separate benchmark target.
- **[Local agent demo on this branch](docs/LOCAL_AGENT.md)** uses the original Q4 scalar worker and a loopback client. Try one named function, a client-side synthetic receipt and a final text answer. The API does not execute tools or automatically choose among them. The benchmark rates above apply only to the verifier.

## Build and run

### Requirements

- Windows x64, Visual Studio 2022 Build Tools with MSVC and the Windows SDK, CUDA Toolkit 13.3, CMake 3.24+ and Ninja. The build targets SM 86.
- The test machine had 128 GiB of RAM. The [150K runs](docs/PACKED_ACTIVATIONS.md#memory-and-pcie) peaked at a 46 GiB process working set and left as little as 690 MiB of free VRAM at reply boundaries. Other GPUs and smaller RAM configurations are unverified.

### Compile

Open an **x64 Developer PowerShell for VS 2022** with `nvcc`, `cmake` and `ninja` on PATH.

```powershell
git clone --branch feat/agent-loop-v266 https://github.com/notmike101/qraft.git
Set-Location qraft
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target qwen verify host_workers selector_test
ctest --test-dir build -R '^(verify|host_workers|selector_test)$' --output-on-failure
```

These three tests run without a GPU or weights. The native CLI runs without Python. For the speculative benchmarks, also build `cmake --build build --target spec150` and follow the [benchmark instructions](benchmarks/README.md). Some historical analyses require local traces or binaries outside the checkout.

### Place the weights

Download both [Unsloth Qwen4-35B-A3B GGUF shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/baa46a43ed24a6d0a8f058087cab2cae7f4e84cd/UD-Q4_K_XL). For the benchmarks only, also download the [incoai DFlash2 model](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7). Check the [file hashes](benchmarks/README.md#model-files) before running the verifier, which relies on fixed tensor offsets.

```text
C:\models\Qwen4-35B-A3B\
├── UD-Q4_K_XL\
│   ├── Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
│   └── Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
└── DFlash2\
    └── model.safetensors
```

Use `--root` to point the CLI at a different directory containing `UD-Q4_K_XL`. The verifier expects the paths above.

### Generate text

```powershell
.\build\qwen.exe --ctx 4096 --chunk 64 --graph --reuse --tokens 256 --prompt "Write a Python function to merge closed intervals."
.\build\qwen.exe --ctx 8192 --chunk 64 --reasoning-effort off --seed 17 --tokens 512 --file .\question.txt
```

Supply UTF-8 user text without chat control tokens. The CLI writes generated text to stdout and timing information to stderr. Ordinary scalar chat defaults to high reasoning effort and sampling. Use `--reasoning-effort off` to disable reasoning and `--temperature 0` for greedy selection after penalties. Each CLI invocation handles one request and exits. For a separate experimental persistent HTTP server with optional LAN binding and bearer authentication, see [OpenAI-compatible API](docs/OPENAI_API.md). The HTTP service is not the qualified speculative benchmark path.

## Benchmarks

The qualified **v57** results below use the DFlash2 verifier on one RTX 3090 with PCIe Gen3 ×8 under load. The CLI uses a different decoder. Streaming rates count intervals from the first visible token to the last, excluding the initial wait.

### Fixed coding prompt at 150K

Each of two processes evaluated the full prompt once and reused it for five more replies. Across 12 replies, v57 streamed **316.32 tok/s** pooled. The slowest reply reached **300.95 tok/s**, clearing 300 by 5.09 ms. Fresh prefill averaged 155.85 s and the first token arrived after 157.17 s on average, excluding model load. Including that wait, the two fresh requests delivered **2.40 tok/s**.

All token IDs, rendered bytes and stops matched the v4-slim baseline, including [errors in the generated code](docs/PACKED_ACTIVATIONS.md#correctness-and-scope).

### Coding sessions with tool feedback

A separate [four-turn review](docs/PACKED_ACTIVATIONS.md#four-turn-agent-session) grew from 192,574 to 199,194 tokens. It streamed **186.73 tok/s** and delivered **17.88 tok/s** over the full process including startup and prefill. The first answer hit its token cap and contained a calculation error. See the [session results and task outcomes](docs/BENCHMARKS_V57.md#coding-sessions-with-tool-feedback) for the other workloads.

Run `python tools/goal_budget.py --latest` to compare the latest development build and its control using the archived benchmarks. This works without a GPU or model files.

## Further reading

- [Stable releases and performance previews](https://github.com/notmike101/qraft/releases) · [Engine architecture](docs/ARCHITECTURE.md)
- [Benchmark setup and reproduction](benchmarks/README.md) · [Results through v57](docs/BENCHMARKS_V57.md)
- [Optimization history and profiling](docs/PERFORMANCE.md) · [Current performance goals](docs/PERFORMANCE_GOAL.md) · [Roadmap](docs/OPTIMIZATION_ROADMAP.md)

## Acknowledgments

[Nowayz/strix-qwen4](https://github.com/Nowayz/strix-qwen4) informed the work on feature taps, prefix restoration and grouped expert computation. Its HIP implementation targets Strix Halo. Qraft executes its own CUDA kernels on NVIDIA hardware. The [original MIT notice](refs/LICENSE) belongs to the Strix reference. The checkpoint and draft are distributed by their respective publishers.
