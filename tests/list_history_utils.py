"""Shared setup for the list() tests that read past the FT.SEARCH limit (#260).

FT.SEARCH returns at most MAXSEARCHRESULTS documents (10,000 on Redis Stack, where
a larger LIMIT raises), and the savers asked for at most 10,000 (100 in the async
shallow saver), so `get_state_history` and listings across threads silently lost
the oldest checkpoints. Past that the savers read the matches through an
FT.AGGREGATE cursor. The tests live in the module of each saver; this module
holds what they share.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    Checkpoint,
    CheckpointTuple,
    create_checkpoint,
    empty_checkpoint,
)
from redis import Redis

from langgraph.checkpoint.redis import base as saver_base
from tests.resp3_test_utils import _requires_redisvl_resp3_search

# Past 10,000: Redis Stack's default MAXSEARCHRESULTS and the savers' old cap
COUNT = 10_050

# The cursor path reads aggregate replies, whose shape depends on the protocol
PROTOCOLS = [
    pytest.param(2, id="resp2"),
    pytest.param(3, id="resp3", marks=_requires_redisvl_resp3_search),
]

# For the interruption tests: a thread this long takes the cursor path, in reads
# of SHORT_READ_SIZE rows, once short_cursor_reads() lowers the limits
SHORT_COUNT = 150
SHORT_SEARCH_LIMIT = 100
SHORT_READ_SIZE = 10


def short_cursor_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Take the cursor path past SHORT_SEARCH_LIMIT matches, SHORT_READ_SIZE per read."""
    monkeypatch.setattr(saver_base, "LIST_SEARCH_LIMIT", SHORT_SEARCH_LIMIT)
    monkeypatch.setattr(saver_base, "LIST_CURSOR_READ_SIZE", SHORT_READ_SIZE)


def open_cursors(redis_url: str, index_name: str) -> int:
    """The number of cursors the index holds open (FT.INFO cursor_stats.index_total)."""
    with Redis.from_url(redis_url) as client:
        stats = client.ft(index_name).info()["cursor_stats"]
    if isinstance(stats, list):
        stats = dict(zip(stats[::2], stats[1::2]))
    values: Dict[str, Any] = {
        (k.decode() if isinstance(k, bytes) else k): v for k, v in stats.items()
    }
    return int(values["index_total"])


def ids(tuples: List[CheckpointTuple]) -> List[str]:
    return [t.config["configurable"]["checkpoint_id"] for t in tuples]


def thread_config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def _next_checkpoint(previous: Checkpoint, step: int) -> Checkpoint:
    checkpoint = create_checkpoint(previous, None, step)
    checkpoint["channel_values"] = {"step": step}
    return checkpoint


def write_history(saver: Any, thread_id: str, count: int = COUNT) -> List[str]:
    """count checkpoints on one thread, a pending write on the oldest; their ids."""
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id, "checkpoint_ns": ""}
    }
    checkpoint = empty_checkpoint()
    written = []
    for step in range(count):
        checkpoint = _next_checkpoint(checkpoint, step)
        config = saver.put(config, checkpoint, {"source": "loop", "step": step}, {})
        written.append(config["configurable"]["checkpoint_id"])
        if step == 0:
            saver.put_writes(config, [("channel", "value")], "task-1")
    return written


async def awrite_history(saver: Any, thread_id: str, count: int = COUNT) -> List[str]:
    """The async variant of write_history()."""
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id, "checkpoint_ns": ""}
    }
    checkpoint = empty_checkpoint()
    written = []
    for step in range(count):
        checkpoint = _next_checkpoint(checkpoint, step)
        config = await saver.aput(
            config, checkpoint, {"source": "loop", "step": step}, {}
        )
        written.append(config["configurable"]["checkpoint_id"])
        if step == 0:
            await saver.aput_writes(config, [("channel", "value")], "task-1")
    return written


def assert_history(tuples: List[CheckpointTuple], written: List[str]) -> None:
    """The whole thread, newest first, with the data of the oldest checkpoints."""
    assert ids(tuples) == written[::-1]
    # The oldest checkpoints come from the cursor read, with all their data
    oldest, second = tuples[-1], tuples[-2]
    assert oldest.metadata["step"] == 0
    assert oldest.checkpoint["channel_values"] == {"step": 0}
    assert oldest.parent_config is None
    assert [(w[1], w[2]) for w in oldest.pending_writes or []] == [("channel", "value")]
    assert second.parent_config is not None
    assert second.parent_config["configurable"]["checkpoint_id"] == written[0]


def thread_ids(count: int) -> List[str]:
    run = uuid.uuid4().hex[:8]
    return [f"thread-{run}-{i:05d}" for i in range(count)]


def shallow_put_args(thread_id: str, step: int) -> Any:
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id, "checkpoint_ns": ""}
    }
    checkpoint = _next_checkpoint(empty_checkpoint(), step)
    return config, checkpoint, {"source": "loop", "step": step}, {}


def assert_threads(tuples: List[CheckpointTuple], expected: List[str]) -> None:
    """One checkpoint per thread, newest first, with its data."""
    listed = [t.config["configurable"]["thread_id"] for t in tuples]
    assert sorted(listed) == expected
    assert ids(tuples) == sorted(ids(tuples), reverse=True)
    steps = {
        t.config["configurable"]["thread_id"]: t.checkpoint["channel_values"]
        for t in tuples
    }
    assert steps[expected[0]] == {"step": 0}
