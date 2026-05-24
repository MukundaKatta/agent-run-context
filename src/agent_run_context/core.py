"""Structured context object for a single agent run.

Attach a :class:`RunContext` at the beginning of each agent invocation to
record the input, output, tool calls made, token usage, and elapsed time.
After calling :meth:`RunContext.finish` the context is frozen and ready
to serialise.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolCall:
    """Record of a single tool invocation.

    Attributes:
        tool_name: Name of the tool that was called.
        args: Arguments passed to the tool.
        result: String representation of the tool's return value.
        error: Error message if the call failed, else ``None``.
    """

    tool_name: str
    args: dict[str, Any]
    result: str | None = None
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        """``True`` when the call has a result and no error."""
        return self.error is None and self.result is not None

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain ``dict``."""
        return {
            "tool_name": self.tool_name,
            "args": self.args,
            "result": self.result,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCall:
        """Restore from a plain ``dict``."""
        return cls(
            tool_name=data["tool_name"],
            args=data.get("args", {}),
            result=data.get("result"),
            error=data.get("error"),
        )


class RunContext:
    """Context object tracking a single agent run.

    Create one at the start of the run, record events as the run proceeds,
    then call :meth:`finish` to freeze the context and capture wall-clock
    duration.

    Args:
        run_id: Optional identifier for this run.  A UUID is generated when
            omitted.
        model: Optional model identifier (e.g. ``"claude-sonnet-4-6"``).
        clock: Optional callable returning the current time in seconds.
            Defaults to :func:`time.monotonic`.  Useful for deterministic
            tests.

    Example::

        ctx = RunContext(model="claude-sonnet-4-6")
        ctx.set_input("What is the capital of France?")
        ctx.record_usage(input_tokens=20, output_tokens=5)
        ctx.set_output("Paris.")
        ctx.finish()
        assert ctx.is_finished
    """

    def __init__(
        self,
        run_id: str | None = None,
        model: str | None = None,
        *,
        clock: Any = None,
    ) -> None:
        self.run_id: str = run_id or str(uuid.uuid4())
        self.model: str | None = model
        self._clock = clock or time.monotonic

        self._input: str | None = None
        self._output: str | None = None
        self._tool_calls: list[ToolCall] = []
        self._total_input_tokens: int = 0
        self._total_output_tokens: int = 0

        self._start: float = self._clock()
        self._end: float | None = None

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def set_input(self, text: str) -> None:
        """Record the agent's input / user message.

        Args:
            text: Input string.

        Raises:
            TypeError: If *text* is not a string.
        """
        if not isinstance(text, str):
            raise TypeError(f"Input must be a str, got {type(text).__name__!r}.")
        self._input = text

    def set_output(self, text: str) -> None:
        """Record the agent's final output / response.

        Args:
            text: Output string.

        Raises:
            TypeError: If *text* is not a string.
        """
        if not isinstance(text, str):
            raise TypeError(f"Output must be a str, got {type(text).__name__!r}.")
        self._output = text

    def record_tool_call(
        self,
        tool_name: str,
        *,
        args: dict[str, Any] | None = None,
        result: str | None = None,
        error: str | None = None,
    ) -> ToolCall:
        """Append a tool-call record to the run.

        Args:
            tool_name: Name of the tool invoked.
            args: Arguments passed to the tool.
            result: String result returned by the tool.
            error: Error message if the call failed.

        Returns:
            The :class:`ToolCall` that was appended.
        """
        tc = ToolCall(
            tool_name=tool_name,
            args=args or {},
            result=result,
            error=error,
        )
        self._tool_calls.append(tc)
        return tc

    def record_usage(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        """Accumulate token usage for this run.

        May be called multiple times (e.g. once per LLM turn); values are
        summed.

        Args:
            input_tokens: Prompt / input token count for this call.
            output_tokens: Completion / output token count for this call.
        """
        self._total_input_tokens += input_tokens
        self._total_output_tokens += output_tokens

    def finish(self) -> None:
        """Freeze the context and record the end time.

        Calling ``finish()`` more than once is a no-op; only the first call
        records the end time.
        """
        if self._end is None:
            self._end = self._clock()

    # ------------------------------------------------------------------
    # Read-only properties
    # ------------------------------------------------------------------

    @property
    def is_finished(self) -> bool:
        """``True`` after :meth:`finish` has been called."""
        return self._end is not None

    @property
    def input(self) -> str | None:
        """The recorded input, or ``None`` if not set."""
        return self._input

    @property
    def output(self) -> str | None:
        """The recorded output, or ``None`` if not set."""
        return self._output

    @property
    def tool_calls(self) -> list[ToolCall]:
        """Snapshot of all recorded tool calls (list copy)."""
        return list(self._tool_calls)

    @property
    def tool_call_count(self) -> int:
        """Number of tool calls recorded."""
        return len(self._tool_calls)

    @property
    def total_input_tokens(self) -> int:
        """Cumulative input token count."""
        return self._total_input_tokens

    @property
    def total_output_tokens(self) -> int:
        """Cumulative output token count."""
        return self._total_output_tokens

    @property
    def total_tokens(self) -> int:
        """Sum of input and output tokens."""
        return self._total_input_tokens + self._total_output_tokens

    @property
    def duration_ms(self) -> int | None:
        """Wall-clock duration in milliseconds, or ``None`` before :meth:`finish`."""
        if self._end is None:
            return None
        return max(0, round((self._end - self._start) * 1000))

    @property
    def failed_tool_calls(self) -> list[ToolCall]:
        """Tool calls that recorded an error."""
        return [tc for tc in self._tool_calls if tc.error is not None]

    @property
    def succeeded_tool_calls(self) -> list[ToolCall]:
        """Tool calls that recorded a result without an error."""
        return [tc for tc in self._tool_calls if tc.error is None and tc.result is not None]

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"RunContext(run_id={self.run_id!r}, model={self.model!r}, "
            f"is_finished={self.is_finished}, tool_calls={self.tool_call_count}, "
            f"tokens={self.total_tokens})"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain ``dict``.

        Returns:
            JSON-serialisable mapping of all run attributes.
        """
        return {
            "run_id": self.run_id,
            "model": self.model,
            "input": self._input,
            "output": self._output,
            "tool_calls": [tc.to_dict() for tc in self._tool_calls],
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
            "duration_ms": self.duration_ms,
            "is_finished": self.is_finished,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunContext:
        """Restore a :class:`RunContext` from a plain ``dict``.

        The restored context is pre-finished (start/end times are synthetic)
        so ``duration_ms`` matches the serialised value.

        Args:
            data: Mapping produced by :meth:`to_dict`.

        Returns:
            Restored :class:`RunContext`.
        """
        # Use a fixed clock so duration stays stable
        duration_ms = data.get("duration_ms") or 0
        start_s = 0.0
        end_s = start_s + duration_ms / 1000.0
        _calls = [0]

        def _clock() -> float:
            _calls[0] += 1
            return start_s if _calls[0] <= 1 else end_s

        ctx = cls(run_id=data.get("run_id"), model=data.get("model"), clock=_clock)
        if data.get("input") is not None:
            ctx.set_input(data["input"])
        if data.get("output") is not None:
            ctx.set_output(data["output"])
        for tc_data in data.get("tool_calls", []):
            ctx._tool_calls.append(ToolCall.from_dict(tc_data))
        ctx._total_input_tokens = data.get("total_input_tokens", 0)
        ctx._total_output_tokens = data.get("total_output_tokens", 0)
        if data.get("is_finished", False):
            ctx.finish()
        return ctx
