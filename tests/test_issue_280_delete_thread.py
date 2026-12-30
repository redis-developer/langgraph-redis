"""Tests for issue #280 - delete_thread leaves checkpoints and writes behind
when a thread has more than 10,000 of either.

A single index search returns at most 10,000 documents, so delete_thread must
repeat the search and delete until nothing of the thread is left.
"""

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import create_checkpoint, empty_checkpoint
from redis import Redis

from langgraph.checkpoint.redis import RedisSaver
from langgraph.checkpoint.redis.aio import AsyncRedisSaver

# One more than the 10,000 documents a single search can return.
CHECKPOINT_COUNT = 10_050


def _count_thread_keys(redis_url: str, thread_id: str) -> int:
    client = Redis.from_url(redis_url)
    try:
        return sum(1 for _ in client.scan_iter(match=f"*{thread_id}*", count=10_000))
    finally:
        client.close()


def _populate_sync(saver: RedisSaver, thread_id: str, count: int) -> None:
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id, "checkpoint_ns": ""}
    }
    checkpoint = empty_checkpoint()
    for step in range(count):
        checkpoint = create_checkpoint(checkpoint, None, step)
        config = saver.put(config, checkpoint, {"source": "loop", "step": step}, {})
        saver.put_writes(config, [("messages", f"m{step}")], task_id=f"t{step}")


async def _populate_async(saver: AsyncRedisSaver, thread_id: str, count: int) -> None:
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id, "checkpoint_ns": ""}
    }
    checkpoint = empty_checkpoint()
    for step in range(count):
        checkpoint = create_checkpoint(checkpoint, None, step)
        config = await saver.aput(
            config, checkpoint, {"source": "loop", "step": step}, {}
        )
        await saver.aput_writes(config, [("messages", f"m{step}")], task_id=f"t{step}")


def _list_config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}


def test_delete_thread_removes_more_than_one_search_batch(redis_url):
    """delete_thread removes all 10,050 checkpoints and writes of a thread."""
    thread_id = "issue-280-long-thread"
    with RedisSaver.from_conn_string(redis_url) as saver:
        saver.setup()
        _populate_sync(saver, thread_id, CHECKPOINT_COUNT)
        assert _count_thread_keys(redis_url, thread_id) > 0

        saver.delete_thread(thread_id)

        assert _count_thread_keys(redis_url, thread_id) == 0
        assert list(saver.list(_list_config(thread_id))) == []


@pytest.mark.asyncio
async def test_adelete_thread_removes_more_than_one_search_batch(redis_url):
    """adelete_thread removes all 10,050 checkpoints and writes of a thread."""
    thread_id = "issue-280-long-thread-async"
    async with AsyncRedisSaver.from_conn_string(redis_url) as saver:
        await saver.asetup()
        await _populate_async(saver, thread_id, CHECKPOINT_COUNT)
        assert _count_thread_keys(redis_url, thread_id) > 0

        await saver.adelete_thread(thread_id)

        assert _count_thread_keys(redis_url, thread_id) == 0
        assert [t async for t in saver.alist(_list_config(thread_id))] == []


def test_delete_thread_keeps_case_variant_thread(redis_url):
    """TAG matching is case-insensitive: deleting one thread must not delete
    or loop on a thread whose ID differs only in case."""
    with RedisSaver.from_conn_string(redis_url) as saver:
        saver.setup()
        _populate_sync(saver, "Issue-280-Thread", 3)
        _populate_sync(saver, "issue-280-thread", 3)

        saver.delete_thread("Issue-280-Thread")

        # Assert on raw keys: list() itself matches thread IDs
        # case-insensitively, so it cannot tell the two threads apart.
        assert _count_thread_keys(redis_url, "Issue-280-Thread") == 0
        assert _count_thread_keys(redis_url, "issue-280-thread") > 0
        assert len(list(saver.list(_list_config("issue-280-thread")))) == 3
