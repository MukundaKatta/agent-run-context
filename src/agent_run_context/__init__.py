"""agent-run-context: structured context object for a single agent invocation.

Attach a :class:`RunContext` at the start of each agent run to track the
input, output, tool calls, token usage, and wall-clock duration in one
place.  Serialize it after the run for logging, replay, or cost auditing.

Quick start::

    from agent_run_context import RunContext

    ctx = RunContext(model="claude-sonnet-4-6")
    ctx.set_input("What is 2 + 2?")

    ctx.record_tool_call("calculator", args={"expr": "2+2"}, result="4")
    ctx.record_usage(input_tokens=100, output_tokens=30)

    ctx.set_output("The answer is 4.")
    ctx.finish()

    print(ctx.duration_ms)        # wall-clock milliseconds
    print(ctx.tool_call_count)    # 1
    print(ctx.total_input_tokens) # 100
"""

from .core import RunContext, ToolCall

__all__ = ["RunContext", "ToolCall"]
__version__ = "0.1.0"
