"""Tests for SSE streaming utilities."""

from unittest.mock import MagicMock

import pytest

from llamabot.sse import sse_stream


@pytest.mark.asyncio
async def test_sse_stream_event_format_and_types():
    """sse_stream yields message events then done, honors custom event names,
    and forwards multiple input messages to stream_async."""
    bot = MagicMock()

    async def multi_chunk_stream(*args):
        yield "Hello"
        yield " world"

    bot.stream_async = multi_chunk_stream

    events = []
    async for event in sse_stream(bot, ["test message"]):
        events.append(event)

    assert len(events) == 3  # 2 message events + 1 done event
    assert events[0]["event"] == "message"
    assert events[0]["data"] == "Hello"
    assert events[1]["event"] == "message"
    assert events[1]["data"] == " world"
    assert events[2]["event"] == "done"
    assert events[2]["data"] == ""

    # Custom event types and a single input message.
    bot2 = MagicMock()

    async def single_chunk_stream(*args):
        yield "test"

    bot2.stream_async = single_chunk_stream

    events = []
    async for event in sse_stream(
        bot2, ["test"], event_type="content", done_event="complete"
    ):
        events.append(event)

    assert events[0]["event"] == "content"
    assert events[1]["event"] == "complete"


@pytest.mark.asyncio
async def test_sse_stream_error_and_empty_stream():
    """sse_stream emits an error event on exceptions and done-only for empty streams."""
    # Exception mid-stream -> error event.
    bot = MagicMock()

    async def failing_stream(*args):
        yield "some"
        raise Exception("Test error")

    bot.stream_async = failing_stream

    events = []
    async for event in sse_stream(bot, ["test"]):
        events.append(event)

    assert len(events) == 2  # 1 message + 1 error
    assert events[0]["event"] == "message"
    assert events[1]["event"] == "error"
    assert "Test error" in events[1]["data"]

    # Empty stream -> done event only.
    empty_bot = MagicMock()

    async def empty_stream(*args):
        if False:
            yield

    empty_bot.stream_async = empty_stream

    events = []
    async for event in sse_stream(empty_bot, ["test"]):
        events.append(event)

    assert len(events) == 1
    assert events[0]["event"] == "done"
    assert events[0]["data"] == ""
