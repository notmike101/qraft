# Qraft OpenAI API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or superpowers:subagent-driven-development to implement task-by-task.

**Goal:** Serve text completions and model discovery through OpenAI-compatible JSON and SSE while keeping model weights resident.

**Architecture:** Python HTTP transport talks over framed ASCII stdio to a native C++/CUDA worker. Only the worker runs model/tokenizer/sampling and resets state per request. Existing CUDA optimization and CLI paths remain untouched.

**Tech Stack:** Python 3 stdlib, C++17 CUDA, CMake, unittest.

**Spec:** `docs/superpowers/specs/2026-12-29-openai-api-design.md`.

- [ ] Add failing CPU protocol unit tests (UTF-8 bytes, empty strings, stop boundary, malformed frame) and HTTP integration tests (auth, models, request errors, nonstream and SSE, usage, repeated requests, busy). Run and observe failure.
- [ ] Implement `src/api_wire.h` parser/stop buffer and native `src/api_worker.cu`; add distinct `qraft_worker` CMake target and CPU protocol test.
- [ ] Implement `tools/openai_server.py` standard library transport and fake-worker tests; verify errors and auth; no model loaded in tests.
- [ ] Document launch/security/supported parameters/unsupported requests and Windows CUDA acceptance command; run CPU tests and compiler checks available in isolated checkout, report unavailable GPU/toolchain test explicitly.
- [ ] Prepare isolated branch and patch; do not merge into active optimization branch or run GPU work.
