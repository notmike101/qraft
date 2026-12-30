# Qwen model sampling Implementation Plan

> **For agentic workers:** Use test-first native execution. Steps use checkbox syntax.

**Goal:** Select official inference presets per request, support explicit overrides and preserve text reasoning history.

**Architecture:** Keep frozen research sampler untouched. A model settings header supplies defaults, shared CPU sampling and prompt rendering; API wire carries fully resolved settings; native worker streams reasoning separately. CLI ordinary prompts use the same settings and historical diagnostics retain legacy behavior.

**Tech Stack:** C++17/CUDA and Python stdlib.

**Spec:** docs/superpowers/specs/2026-12-29-model-sampling-design.md

## Global constraints
- No change to active worker, GPU research or historical benchmark prompt/sampler.
- No tool calling or unrelated scope. Validate native and HTTP independently; real CUDA validation requires remote safe checkpoint.
- Use bot commit identity if committing, no publication without approval.

## Tasks
- [x] Add failing C++ tests for presets, penalties, top-k/top-p/min-p, deterministic greedy, chat rendering, reasoning split, wire validation; implement settings and native wire/worker.
- [x] Add failing Python tests for preset wire fields, overrides, conflict validation, reasoning JSON/SSE and request reset; update transport and fixture.
- [x] Add ordinary CLI model settings and explicit legacy switch without changing spec150 or benchmark fixtures; document behavior and limits.
- [ ] Run native CPU tests and Python HTTP suite; review diff, compare frozen benchmark sources, prepare isolated branch for real CUDA qualification.

## Review focus
- Missing/contradictory effort and duplicate nested flags; reject conflicts.
- Empty/partial thinking and prior assistant reasoning; never mix channels.
- Invalid/nonfinite sampler settings and explicit zero values; do not silently default.
- Request history and penalties reset per completion; model controls cannot be injected as special tokens by message content.
- Frozen benchmark parity and legacy CLI usage remain reproducible.

## Real-weight validation gate (on the GPU workstation at an idle checkpoint)
- Build `qwen`, `qraft_worker` and `api_wire` from the exact integration tree; run the native regression suite, HTTP tests and optional OMP fixture. No running benchmark or shared GPU disturbance.
- Compare real API and CLI on the same short prompts, seed, context, chunk, max tokens and explicit effort, including off with its 1.5 presence penalty and high/low/xhigh. Compare JSON/SSE assembled reasoning and final content, request token usage, and effective sampler settings in worker stderr. Off must carry no reasoning prefix; other levels can legitimately produce empty reasoning for trivial tasks.
- Verify preserving prior reasoning across requests with an assistant history message, off/on switches without worker restart, and explicit override temperature=0/top_k=1. Stop listeners/workers and restore idle state.
- Keep existing performance history frozen. For model-correct speculative performance, implement an explicitly selected profile in a separate follow-up, with candidate pruning that remains exact under penalties and correct history at every accepted/rollback row. Establish matched baselines per effort and workload instead of comparing against frozen mismatched sessions.
