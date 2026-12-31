# One local agent exchange on Q4

Use this experimental branch for one client-selected function, one text result and a final answer. The client calls only its own synthetic `inspect` function. It has no mail, filesystem, shell or external network action. The server runs inference and never dispatches a function.

## Run it

Use the [Windows build environment and the two original Q4 shards](../README.md#build-and-run). Run the following in a parent directory to keep this experiment separate from a working installation.

```powershell
git clone --branch feat/agent-loop-v266 --single-branch https://github.com/notmike101/qraft.git qraft-agent
Set-Location qraft-agent
cmake -S . -B build/api266 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/api266 --parallel 2 --target qraft_worker api_wire
ctest --test-dir build/api266 -R '^api_wire$' --output-on-failure
python tests/test_tool_calls.py
python tests/test_agent_loop.py
```

For an isolated real smoke test, use an idle RTX 3090 and a fresh output filename. The script starts a worker and an authenticated loopback listener on a temporary port, checks the agent exchange and failure cases, then closes both. It does not use a running server. Leave Python assertions enabled.

```powershell
python tests/agent266.py --loopback --output build/my-agent-smoke.csv
```

To use the API directly, start it in one terminal. If you set `QRAFT_API_KEY`, make the same value available to the client through its environment. Keep it out of command lines and logs.

```powershell
python tools/openai_server.py --host 127.0.0.1 --port 8080 --ctx 1024 --chunk 64 --worker .\build\api266\qraft_worker.exe
```

In a second terminal in the same checkout, run the [standard-library client](../tools/local_agent.py). Stop the server with Ctrl+C in the first terminal.

```powershell
python tools/local_agent.py --port 8080
```

## What crosses the API

1. The client sends a non-streaming `POST /v1/chat/completions` with one closed function schema. It names `inspect` in `tool_choice`, sets reasoning off, seed 16, temperature zero and a 32-token limit. The worker constrains the arguments and the adapter validates the complete JSON object. The client requires a single `tool_calls` finish, a valid ID, the exact function name and one string argument equal to `pine`.
2. The client calls the allowlisted local function once. It creates a fresh receipt like `PINE-1234` after the first answer. The original prompt has no receipt code.
3. The client sends the user message, the returned assistant message verbatim and a `role: tool` message containing the receipt as text with the matching `tool_call_id`. It resends the original schema with `tool_choice: none`. The adapter validates the pair against that schema. The native template emits the Qwen tool delimiters and tool role. The worker resets request state and renders the supplied history on each turn.
4. The client requires normal `stop`, no further call, and the exact new receipt as the final text after stripping surrounding whitespace. Any error ends the run. There are two requests at most, one tool execution at most, zero retries and a 60-second socket timeout. No request can direct the client to load or execute another function.

## Compatibility and limits

- Use the adapter and worker from this branch together. A v252 worker can still produce a forced call but cannot consume its history. The adapter rejects that continuation before writing to an older worker.
- The [forced-call contract](FORCED_TOOLS.md) covers required or named selection, JSON and buffered SSE. The demo uses JSON. It does not demonstrate autonomous tool selection, multiple calls, Responses API, OMP integration, arbitrary JSON Schema or speculative decoding. Ordinary JSON in text never triggers a call.
- A continuation accepts one adjacent call/result pair. Include the same function definition and use `none`. The prior call must have no text or reasoning, a unique argument key for each required property in schema order and no embedded template delimiters. The result must be text. The API checks consistency within this request. A call ID is not proof of an earlier request or permission to perform an action.
- Unsupported selection and schema return HTTP 400. Mismatched IDs, malformed arguments and orphan results fail before inference. Partial or invalid generated calls return HTTP 422 before any successful response or stream. No retries or partial tool actions occur. Clients remain responsible for authorization, bounds and the trustworthiness of result text.
- This path uses the original Q4 scalar model. The [Q5_K_M work](https://github.com/notmike101/qraft/tree/research/v265) defines its loader and kernels on the speculative benchmark and probes only. That checkout has no persistent API target. Its Q6_K attention projections and host placement require a compatible scalar loader, execution path and memory validation. Changing a model path cannot provide them. No Q5 serving or long-context API qualification is claimed.

## Evidence

The Release build passed `api_wire`, `verify`, `host_workers` and `selector_test`. The two Python handler suites passed 12 tests, including malformed and repeated calls, streaming channel separation, prior worker compatibility and no execution after truncation.

The [in-memory handler run](../benchmarks/v266-memory.csv) used the native Q4 worker at 1,024 context and chunk 64. It returned six argument tokens, then eight completion tokens with the fresh receipt `PINE-6481`. Client execution count stayed at one through all subsequent checks. This run opened no socket. Response times include handler and inference time with weights loaded. Free VRAM is sampled after each request. None of these short checks measure long-context speed.

### v267 authenticated loopback result

The [single-exchange harness](../tests/loopback267.py) used the v266 client, adapter and original Q4 worker at commit `751ad5387eedec00d77e5e3d9b4e2b8d832e0e23`. The [raw run](../benchmarks/v267-loopback.json) records the worker SHA-256 and exact turn data. A temporary key protected IPv4 loopback port 61357. An unauthenticated models request returned 401. Both authenticated chat requests returned 200.

| Turn | Finish | Prompt / completion tokens | Observation |
| --- | --- | ---: | --- |
| Named selection | tool_calls | 117 / 6 | `inspect({"value":"pine"})` |
| Result in history, choice none | stop | 90 / 8 | `PINE-5442` |

The client executed the synthetic function once. The result ID matched the call ID. The response reproduced the receipt without a second call. No automatic selection, retries or server-side actions were used.

**Exchange passed. The original shutdown assertion failed.** The raw result preserves `passed: false`. The worker had exited and the listener thread and socket had closed, but the two-second connection probe did not return a refusal in time. The initial probe did not log its numeric return code. The [independent Windows check](../benchmarks/v267-shutdown.json) reproduced 10035 at 1.994 s with a two-second timeout and received 10061 (connection refused) after 2.025 s with an eight-second timeout. It found zero listeners, zero surviving test processes and zero Qraft workers. No second generation run was made.

To reproduce this exact narrow test on an idle system after building above, run `python tests/loopback267.py --output build/loopback.json`. The historical harness retains its two-second check. Immediately after it exits, including on a port assertion failure, verify shutdown in PowerShell 7 with `./tests/shutdown267.ps1 -Run build/loopback.json -OutputFile build/shutdown.json`. Use fresh filenames. The second script only checks the recorded socket and processes.

This is a research snapshot. Neither the stable release nor the performance preview changes.
