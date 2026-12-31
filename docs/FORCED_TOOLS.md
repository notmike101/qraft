# One required function call (v252 experiment)

This branch adds a request-driven path to the scalar API on main at 82cb17b. It is separate from the Q5 performance branch. There is no default model change, no automatic tool execution and no automatic retry. Callers should surface validation failures and bound any retry policy they choose. Never blindly retry an unchanged 4xx request.

Build qraft_worker and use the Python adapter from this revision together. The adapter accepts the older READY 2 worker for ordinary text only. The v252 worker advertises READY 2 TOOL. For [one tool-result continuation](LOCAL_AGENT.md), use the worker in this branch advertising READY 2 TOOL HISTORY. Send a chat completions request like the following.

```json
{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Use inspect with value pine."}],
  "reasoning_effort": "off",
  "max_tokens": 32,
  "temperature": 0,
  "seed": 16,
  "tool_choice": "required",
  "tools": [{
    "type": "function",
    "function": {
      "name": "inspect",
      "strict": true,
      "parameters": {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
        "additionalProperties": false
      }
    }
  }]
}
```

* Supply one function. Use required or the explicit function choice with its matching name. With tools present, auto and an omitted choice return 400. Choice none ignores tool definitions and keeps ordinary text, reasoning and stop behavior. No JSON-based termination runs for ordinary text.
* Only closed objects with all keys required, nested objects and string values are supported. Fields are emitted in property order. Object depth is at most eight, with at most 64 fields total. Names are 1–64 ASCII letters, digits, underscores or hyphens. Optional descriptions are allowed. Set strict to true or omit it. Numbers, arrays, enums, optional fields, additional constraints and unsupported schema keywords return 400. General response_format schemas, parallel calls, multiple prior tool results and automatic selection are unsupported.
* Explicitly disable reasoning for forced calls and omit custom stops. The adapter includes the selected schema in a system message, counted in the prompt. Up to 2,048 completion tokens are allowed. Output is screened byte by byte before target sampling, including escaped strings, UTF-8 and surrogate pairs. The grammar masks invalid logits before penalties, temperature and top-k/top-p. A sampled piece may not cross the root closing brace. No extra EOS draw is billed.
* Only a complete object passing a second independent JSON and shape check produces tool_calls. Content is null for JSON responses. Streaming buffers arguments and sends one complete indexed tool delta before the finish event and optional usage. Clients receive no partial call. A short limit gives 422 truncated_tool_call, an invalid object gives 422 invalid_tool_call. Unsupported schemas have a separate 400 unsupported_tool_schema error. A syntactically valid argument can still be wrong or dangerous. Check semantics and authorize any action separately.

## Historical v252 evidence and limits

At tag research/v252, build Release in build/api252 with CMake and run api_wire, then python tests/test_tool_calls.py. With the GPU idle and a fresh benchmark destination, run python tests/worker252.py for the real model. The test sends requests directly through Handler and the persistent CUDA worker, with no socket. The [six requests](../benchmarks/v252-worker.csv) used the original Q4 model, a 1,024-token capacity and chunk 64. They cover a complete call, one token short, exactly six tokens, a named SSE call with usage and ordinary text on both sides. The two ordinary responses match. At least 1,066 MiB was reported free after each request. The failure row counts zero returned tokens, not the native draws spent on a discarded partial call. No listener, network transport, remote client, OMP integration or parallel tool execution was tested.

The shared [grammar](../src/tool_grammar.h) has the same bytes as [v251](https://github.com/notmike101/qraft/tree/research/v251). Its [long-context results](https://github.com/notmike101/qraft/blob/research/v251/benchmarks/v251-mail.csv) use the separate Q5 speculative benchmark, which requests a tool envelope directly in its original prompt. They do not establish long-context performance of this scalar adapter. No frozen result has been replaced.
