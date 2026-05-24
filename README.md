# agent-run-context

Structured context object for a single AI agent invocation.

Attach a `RunContext` at the start of each agent run to track the input, output, tool calls, token usage, and wall-clock duration in one place. Serialize it afterwards for logging, replay, or cost auditing.

## Install

```bash
pip install agent-run-context
```

## Quick start

```python
from agent_run_context import RunContext

ctx = RunContext(model="claude-sonnet-4-6")
ctx.set_input("What is 2 + 2?")

# Record each tool call
ctx.record_tool_call("calculator", args={"expr": "2+2"}, result="4")

# Accumulate token usage (call once per LLM turn)
ctx.record_usage(input_tokens=100, output_tokens=30)

ctx.set_output("The answer is 4.")
ctx.finish()

ctx.duration_ms          # wall-clock ms
ctx.tool_call_count      # 1
ctx.total_input_tokens   # 100
ctx.total_output_tokens  # 30
ctx.total_tokens         # 130
ctx.is_finished          # True
```

## Recording errors

```python
ctx.record_tool_call("search", args={"q": "cats"}, error="timeout")
ctx.failed_tool_calls    # [ToolCall(tool_name="search", ...)]
ctx.succeeded_tool_calls # []
```

## Serialisation

```python
d = ctx.to_dict()         # JSON-serialisable dict
ctx2 = RunContext.from_dict(d)
```

## `ToolCall`

```python
tc.tool_name    # str
tc.args         # dict
tc.result       # str | None
tc.error        # str | None
tc.succeeded    # bool — result is set and error is None
tc.to_dict() / ToolCall.from_dict(d)
```

## `finish()` semantics

- Only the **first** call to `finish()` records the end time; subsequent calls are a no-op.
- `duration_ms` is `None` until `finish()` is called.

## License

MIT
