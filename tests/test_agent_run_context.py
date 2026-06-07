"""Tests for agent-run-context."""

from __future__ import annotations

import pytest

from agent_run_context import RunContext, ToolCall

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_clock(start: float = 0.0):
    """Fake monotonic clock: returns start, then start + each advance."""
    _t = [start]

    def clock() -> float:
        return _t[0]

    def advance(seconds: float) -> None:
        _t[0] += seconds

    return clock, advance


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_auto_generates_run_id():
    ctx = RunContext()
    assert isinstance(ctx.run_id, str)
    assert len(ctx.run_id) > 0


def test_custom_run_id():
    ctx = RunContext(run_id="my-run-001")
    assert ctx.run_id == "my-run-001"


def test_run_ids_are_unique():
    ctx1 = RunContext()
    ctx2 = RunContext()
    assert ctx1.run_id != ctx2.run_id


def test_model_stored():
    ctx = RunContext(model="claude-sonnet-4-6")
    assert ctx.model == "claude-sonnet-4-6"


def test_model_defaults_none():
    ctx = RunContext()
    assert ctx.model is None


def test_not_finished_on_init():
    ctx = RunContext()
    assert ctx.is_finished is False


def test_no_tool_calls_on_init():
    ctx = RunContext()
    assert ctx.tool_call_count == 0


def test_zero_tokens_on_init():
    ctx = RunContext()
    assert ctx.total_input_tokens == 0
    assert ctx.total_output_tokens == 0


def test_duration_none_before_finish():
    ctx = RunContext()
    assert ctx.duration_ms is None


# ---------------------------------------------------------------------------
# set_input / set_output
# ---------------------------------------------------------------------------


def test_set_input():
    ctx = RunContext()
    ctx.set_input("Hello, world!")
    assert ctx.input == "Hello, world!"


def test_set_output():
    ctx = RunContext()
    ctx.set_output("The answer is 42.")
    assert ctx.output == "The answer is 42."


def test_input_defaults_none():
    ctx = RunContext()
    assert ctx.input is None


def test_output_defaults_none():
    ctx = RunContext()
    assert ctx.output is None


def test_set_input_non_string_raises():
    ctx = RunContext()
    with pytest.raises(TypeError, match="must be a str"):
        ctx.set_input(123)  # type: ignore[arg-type]


def test_set_output_non_string_raises():
    ctx = RunContext()
    with pytest.raises(TypeError, match="must be a str"):
        ctx.set_output(["list"])  # type: ignore[arg-type]


def test_set_input_overwrite():
    ctx = RunContext()
    ctx.set_input("first")
    ctx.set_input("second")
    assert ctx.input == "second"


# ---------------------------------------------------------------------------
# record_tool_call
# ---------------------------------------------------------------------------


def test_record_tool_call_basic():
    ctx = RunContext()
    tc = ctx.record_tool_call("search", args={"query": "cats"}, result="3 results")
    assert tc.tool_name == "search"
    assert tc.args == {"query": "cats"}
    assert tc.result == "3 results"
    assert tc.error is None


def test_tool_call_count():
    ctx = RunContext()
    ctx.record_tool_call("search")
    ctx.record_tool_call("calculator")
    assert ctx.tool_call_count == 2


def test_tool_calls_snapshot():
    ctx = RunContext()
    ctx.record_tool_call("search", result="ok")
    calls = ctx.tool_calls
    assert len(calls) == 1
    assert calls[0].tool_name == "search"


def test_tool_calls_snapshot_is_copy():
    ctx = RunContext()
    ctx.record_tool_call("search")
    snapshot = ctx.tool_calls
    snapshot.clear()
    assert ctx.tool_call_count == 1


def test_record_tool_call_error():
    ctx = RunContext()
    tc = ctx.record_tool_call("search", error="timeout")
    assert tc.error == "timeout"
    assert tc.result is None


def test_record_tool_call_no_args():
    ctx = RunContext()
    tc = ctx.record_tool_call("ping")
    assert tc.args == {}


def test_succeeded_tool_calls():
    ctx = RunContext()
    ctx.record_tool_call("a", result="ok")
    ctx.record_tool_call("b", error="fail")
    ctx.record_tool_call("c", result="also ok")
    assert len(ctx.succeeded_tool_calls) == 2


def test_failed_tool_calls():
    ctx = RunContext()
    ctx.record_tool_call("a", result="ok")
    ctx.record_tool_call("b", error="fail")
    assert len(ctx.failed_tool_calls) == 1
    assert ctx.failed_tool_calls[0].tool_name == "b"


# ---------------------------------------------------------------------------
# record_usage
# ---------------------------------------------------------------------------


def test_record_usage_basic():
    ctx = RunContext()
    ctx.record_usage(input_tokens=100, output_tokens=50)
    assert ctx.total_input_tokens == 100
    assert ctx.total_output_tokens == 50


def test_record_usage_accumulates():
    ctx = RunContext()
    ctx.record_usage(input_tokens=100, output_tokens=50)
    ctx.record_usage(input_tokens=80, output_tokens=40)
    assert ctx.total_input_tokens == 180
    assert ctx.total_output_tokens == 90


def test_total_tokens():
    ctx = RunContext()
    ctx.record_usage(input_tokens=100, output_tokens=50)
    assert ctx.total_tokens == 150


def test_record_usage_partial():
    ctx = RunContext()
    ctx.record_usage(input_tokens=50)
    assert ctx.total_input_tokens == 50
    assert ctx.total_output_tokens == 0


# ---------------------------------------------------------------------------
# finish / duration
# ---------------------------------------------------------------------------


def test_finish_sets_is_finished():
    ctx = RunContext()
    ctx.finish()
    assert ctx.is_finished is True


def test_finish_is_idempotent():
    clock, advance = make_clock(0.0)
    ctx = RunContext(clock=clock)
    ctx.finish()
    advance(1.0)
    ctx.finish()  # second call should be a no-op
    # duration should reflect only first finish
    assert ctx.duration_ms is not None
    assert ctx.duration_ms < 500


def test_duration_ms_after_finish():
    clock, advance = make_clock(0.0)
    ctx = RunContext(clock=clock)
    advance(1.5)
    ctx.finish()
    assert ctx.duration_ms == 1500


def test_duration_ms_zero():
    clock, _ = make_clock(100.0)
    ctx = RunContext(clock=clock)
    ctx.finish()
    assert ctx.duration_ms == 0


# ---------------------------------------------------------------------------
# ToolCall dataclass
# ---------------------------------------------------------------------------


def test_toolcall_succeeded_true():
    tc = ToolCall(tool_name="search", args={}, result="ok")
    assert tc.succeeded is True


def test_toolcall_succeeded_false_error():
    tc = ToolCall(tool_name="search", args={}, error="timeout")
    assert tc.succeeded is False


def test_toolcall_succeeded_false_no_result():
    tc = ToolCall(tool_name="search", args={})
    assert tc.succeeded is False


def test_toolcall_to_dict():
    tc = ToolCall(tool_name="search", args={"q": "cats"}, result="3 results")
    d = tc.to_dict()
    assert d["tool_name"] == "search"
    assert d["args"] == {"q": "cats"}
    assert d["result"] == "3 results"


def test_toolcall_from_dict():
    tc = ToolCall.from_dict(
        {"tool_name": "search", "args": {"q": "cats"}, "result": "3 results", "error": None}
    )
    assert tc.tool_name == "search"
    assert tc.result == "3 results"


def test_toolcall_roundtrip():
    tc = ToolCall(tool_name="search", args={"q": "test"}, result="ok", error=None)
    tc2 = ToolCall.from_dict(tc.to_dict())
    assert tc2.tool_name == tc.tool_name
    assert tc2.result == tc.result


# ---------------------------------------------------------------------------
# to_dict / from_dict
# ---------------------------------------------------------------------------


def test_to_dict_keys():
    ctx = RunContext(run_id="abc", model="gpt-5.4")
    ctx.set_input("Hi")
    ctx.set_output("Hello")
    ctx.record_tool_call("search", result="ok")
    ctx.record_usage(input_tokens=10, output_tokens=5)
    ctx.finish()
    d = ctx.to_dict()
    assert d["run_id"] == "abc"
    assert d["model"] == "gpt-5.4"
    assert d["input"] == "Hi"
    assert d["output"] == "Hello"
    assert len(d["tool_calls"]) == 1
    assert d["total_input_tokens"] == 10
    assert d["total_output_tokens"] == 5
    assert d["is_finished"] is True
    assert isinstance(d["duration_ms"], int)


def test_from_dict_basic():
    ctx = RunContext(run_id="r1", model="claude-sonnet-4-6")
    ctx.set_input("Hi")
    ctx.set_output("Hello")
    ctx.record_tool_call("calc", args={"expr": "1+1"}, result="2")
    ctx.record_usage(input_tokens=50, output_tokens=20)
    ctx.finish()

    ctx2 = RunContext.from_dict(ctx.to_dict())
    assert ctx2.run_id == "r1"
    assert ctx2.model == "claude-sonnet-4-6"
    assert ctx2.input == "Hi"
    assert ctx2.output == "Hello"
    assert ctx2.tool_call_count == 1
    assert ctx2.total_input_tokens == 50
    assert ctx2.total_output_tokens == 20
    assert ctx2.is_finished is True


def test_roundtrip_duration():
    clock, advance = make_clock()
    ctx = RunContext(run_id="r2", clock=clock)
    advance(0.250)
    ctx.finish()
    ctx2 = RunContext.from_dict(ctx.to_dict())
    assert ctx2.duration_ms == 250


# ---------------------------------------------------------------------------
# repr
# ---------------------------------------------------------------------------


def test_repr_contains_run_id():
    ctx = RunContext(run_id="test-run")
    r = repr(ctx)
    assert "test-run" in r


def test_repr_contains_model():
    ctx = RunContext(model="my-model")
    r = repr(ctx)
    assert "my-model" in r


# ---------------------------------------------------------------------------
# Additional serialisation coverage
# ---------------------------------------------------------------------------


def test_to_dict_serialises_tool_call_contents():
    ctx = RunContext()
    ctx.record_tool_call("search", args={"q": "cats"}, result="ok")
    ctx.record_tool_call("calc", error="boom")
    d = ctx.to_dict()
    assert d["tool_calls"][0] == {
        "tool_name": "search",
        "args": {"q": "cats"},
        "result": "ok",
        "error": None,
    }
    assert d["tool_calls"][1]["error"] == "boom"
    assert d["tool_calls"][1]["result"] is None


def test_from_dict_preserves_tool_call_outcomes():
    ctx = RunContext()
    ctx.record_tool_call("a", result="ok")
    ctx.record_tool_call("b", error="fail")
    ctx.finish()

    ctx2 = RunContext.from_dict(ctx.to_dict())
    assert ctx2.tool_call_count == 2
    assert len(ctx2.succeeded_tool_calls) == 1
    assert len(ctx2.failed_tool_calls) == 1
    assert ctx2.failed_tool_calls[0].tool_name == "b"


def test_from_dict_unfinished_roundtrip():
    ctx = RunContext(run_id="r3")
    ctx.set_input("hi")
    # not finished
    ctx2 = RunContext.from_dict(ctx.to_dict())
    assert ctx2.run_id == "r3"
    assert ctx2.input == "hi"
    assert ctx2.is_finished is False
    assert ctx2.duration_ms is None


def test_total_tokens_zero_on_init():
    ctx = RunContext()
    assert ctx.total_tokens == 0
