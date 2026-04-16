"""Tests for ModelBehaviorError retry mechanism (issue #325)."""

from __future__ import annotations

import pytest

from agents import Agent, ModelBehaviorError, RunConfig, Runner

from .fake_model import FakeModel
from .test_responses import get_function_tool, get_function_tool_call, get_text_message


@pytest.mark.asyncio
async def test_no_retry_by_default():
    """With default config (retries=0), ModelBehaviorError should propagate immediately."""
    model = FakeModel()
    agent = Agent(name="test", model=model, tools=[get_function_tool("valid_tool")])
    # Model calls a tool that doesn't exist
    model.set_next_output([get_function_tool_call("nonexistent_tool")])

    with pytest.raises(ModelBehaviorError, match="nonexistent_tool"):
        await Runner.run(agent, input="test")


@pytest.mark.asyncio
async def test_retry_recovers_on_second_attempt():
    """When retries=1 and the model self-corrects, the run should succeed."""
    model = FakeModel()
    agent = Agent(name="test", model=model, tools=[get_function_tool("valid_tool")])

    # First response: model calls nonexistent tool (will fail)
    # Second response: model returns a text message (will succeed)
    model.set_next_output([get_function_tool_call("nonexistent_tool")])
    model.set_next_output([get_text_message("recovered")])

    result = await Runner.run(
        agent,
        input="test",
        run_config=RunConfig(model_behavior_error_retries=1),
    )
    assert result.final_output == "recovered"


@pytest.mark.asyncio
async def test_retry_exhausted():
    """When all retries are exhausted, the error should propagate."""
    model = FakeModel()
    agent = Agent(name="test", model=model, tools=[get_function_tool("valid_tool")])

    # All three attempts call a nonexistent tool
    model.set_next_output([get_function_tool_call("bad_tool")])
    model.set_next_output([get_function_tool_call("bad_tool")])
    model.set_next_output([get_function_tool_call("bad_tool")])

    with pytest.raises(ModelBehaviorError, match="bad_tool"):
        await Runner.run(
            agent,
            input="test",
            run_config=RunConfig(model_behavior_error_retries=2),
        )


@pytest.mark.asyncio
async def test_retry_uses_all_attempts_then_succeeds():
    """Model fails twice then succeeds on the last allowed attempt."""
    model = FakeModel()
    agent = Agent(name="test", model=model, tools=[get_function_tool("valid_tool")])

    model.set_next_output([get_function_tool_call("bad_tool")])
    model.set_next_output([get_function_tool_call("bad_tool")])
    model.set_next_output([get_text_message("finally ok")])

    result = await Runner.run(
        agent,
        input="test",
        run_config=RunConfig(model_behavior_error_retries=2),
    )
    assert result.final_output == "finally ok"


@pytest.mark.asyncio
async def test_retry_error_context_sent_to_model():
    """Verify that the retry feeds back the error message so the model has context."""
    model = FakeModel()
    agent = Agent(name="test", model=model, tools=[get_function_tool("valid_tool")])

    model.set_next_output([get_function_tool_call("missing_tool", call_id="call_1")])
    model.set_next_output([get_text_message("fixed")])

    result = await Runner.run(
        agent,
        input="test",
        run_config=RunConfig(model_behavior_error_retries=1),
    )
    assert result.final_output == "fixed"

    # The second model call should have received input containing the error context
    last_input = model.last_turn_args.get("input", [])
    error_items = [
        item for item in last_input
        if isinstance(item, dict) and "error" in str(item.get("output", "")).lower()
    ]
    user_hints = [
        item for item in last_input
        if isinstance(item, dict) and item.get("role") == "user"
        and "error" in str(item.get("content", "")).lower()
    ]
    assert len(error_items) > 0 or len(user_hints) > 0, (
        "Retry should include error context in model input"
    )


@pytest.mark.asyncio
async def test_retry_zero_retries_same_as_default():
    """Explicitly setting retries=0 should behave the same as the default."""
    model = FakeModel()
    agent = Agent(name="test", model=model, tools=[get_function_tool("valid_tool")])
    model.set_next_output([get_function_tool_call("nonexistent_tool")])

    with pytest.raises(ModelBehaviorError):
        await Runner.run(
            agent,
            input="test",
            run_config=RunConfig(model_behavior_error_retries=0),
        )
