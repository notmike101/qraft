# OpenAI-compatible HTTP server (experimental)

The server keeps Qraft's native model in one long-lived `qraft_worker.exe` process. It uses Python 3 (standard library only) for HTTP and JSON; tokenization, chat templating, CUDA inference and sampling remain in C++. This is a separate integration target, not the existing optimized `spec150.exe` benchmark or a new performance qualification. No GPU processes are started by building or by the model-free tests.

## Build and run

In the same x64 Developer PowerShell used for the normal Qraft build, with the existing CUDA toolkit and weights:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target qraft_worker api_wire
ctest --test-dir build -R '^api_wire$' --output-on-failure
python tests/test_openai_server.py
python tools/openai_server.py --worker .\build\qraft_worker.exe --ctx 8192
```

Do not launch this with active inference or profiling jobs; the worker needs the GPU and a full weight load. The HTTP listener becomes ready after the worker prints `READY`. Defaults: 127.0.0.1, port 8080, model `qwen4-35b-a3b`, context 8192, chunk size 64, greedy decoding (temperature 0). Set `--root` to choose weights, `--ctx` to choose the native context capacity subject to GPU/RAM availability; `--no-graph` turns CUDA graphs off. The native worker rejects prompts plus requested completion length beyond capacity, rather than truncating history. The current implementation resets the engine each request and does fresh prefill; the weight mapping and allocations stay resident. There is no cross-request prefix-cache sharing. The benchmark's speculative/experimental decoding paths are not wired into this initial server; do not apply their measured throughput to the API.

### LAN and optional API key

```powershell
# Option 1: set QRAFT_API_KEY securely in the process environment before running.
# Option 2: put the key in a local file readable only by your account.
python tools/openai_server.py --host 0.0.0.0 --port 8080 --api-key-file C:\private\qraft-key.txt
```

Omit the key source to disable auth; set `QRAFT_API_KEY` or pass `--api-key-file` to enforce `Authorization: Bearer <key>` on both endpoints. File takes precedence over env. Do not commit keys or use them in command-line parameters. The server warns on non-loopback binding. Limit Windows Firewall to your trusted subnet and the intended port; this server creates no firewall rules and implements no TLS. If used beyond a trusted LAN, put it behind authenticated TLS termination and restrict access. Do not forward it publicly. A bearer token over plaintext HTTP is not encrypted.

## API

- `GET /v1/models`: returns single configured model ID.
- `POST /v1/chat/completions`: accepts a text-only messages array (system/developer/user/assistant), `max_tokens` or `max_completion_tokens`, `temperature` (0–2), `top_p` (0–1 exclusive at zero), `seed` (uint32), up to four `stop` strings, `n: 1`, `stream`, and `stream_options.include_usage`. Text parts are accepted; tool/function calls, images/audio, logprobs, structured output, nonzero penalties and multiple choices are explicitly rejected. In particular, not all coding-agent clients can use tools until native tool calling is implemented and validated.
- Nonstream responses include choices, finish reason and prompt/completion usage. Completion usage counts every sampled token, including a sampled EOS, even though EOS is not emitted as text. SSE responses provide assistant role, UTF-8 text deltas, finish reason, optional usage, then `[DONE]` on success.
- Worker runs a single request at a time (overlap returns 429). Client disconnects drain the current native response before releasing the engine; this version does not cancel generation early. A native worker failure returns an error and requires restarting the server. Errors do not include prompt text.

For example, from PowerShell:

```powershell
curl.exe http://127.0.0.1:8080/v1/models
$body = @{model='qwen4-35b-a3b';messages=@(@{role='user';content='Say hello in one sentence.'});max_tokens=32} | ConvertTo-Json -Depth 6
Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType application/json -Body $body
$body = @{model='qwen4-35b-a3b';messages=@(@{role='user';content='Count to five.'});max_tokens=32;stream=$true} | ConvertTo-Json -Depth 6 -Compress
$body | curl.exe -N http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' --data-binary '@-'
```

With authentication enabled add `Authorization: Bearer <key>`. Use API base URL `http://127.0.0.1:8080/v1` (or the selected LAN IP), model ID as above, and configured key for OpenAI-compatible clients.

## Acceptance and limitations

CPU tests cover real loopback HTTP, auth on/off, model discovery, JSON and SSE, UTF-8 across byte fragments, validation, busy handling, repeated calls to one test process and wire framing/stop buffering. The fixture is not the inference engine. On an idle Windows RTX 3090, build the worker, launch it once, issue two unrelated requests and a repeat of the first with deterministic settings, compare token IDs/rendered output to the ordinary CLI for the same simple prompt (the server uses that scalar path), check streaming and model usage, confirm no cross-request content, and test LAN auth from a separate allowed device. Record actual launch/build and model output before declaring GPU compatibility. CUDA build and GPU speed are not established by CPU tests.

### OMP text-mode smoke test

A clean temporary profile under installed OMP 19.8.16 on Windows was tested against the fake native worker, with `api: openai-completions`, base URL `http://127.0.0.1:<test-port>/v1`, exact model ID, `supportsTools: false`, `reasoning: false`, `input: [text]`, and `--no-tools --no-extensions --no-skills --no-session --thinking off --print`. The captured synthetic request contained no tool definitions, used SSE and requested usage. The first attempt exposed OMP's `preserve_thinking` metadata in both the outer body and `chat_template_kwargs`. The API now accepts that harmless reasoning-off metadata but still rejects enabling thinking; all seven HTTP tests passed, and the real OMP CLI displayed the fixture response and exited successfully. This verifies the **text transport only**, not tool calling or live native CUDA inference.
