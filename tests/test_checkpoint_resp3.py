"""The checkpoint savers on clients that speak RESP3.

On a client created with ``protocol=3``, redis-py hands back FT.SEARCH replies
as the map Redis sends (``{"total_results": n, "results": [{"id": ...,
"extra_attributes": {...}}]}``) instead of parsing them into a ``Result``. The
savers read ``.docs`` off those replies, so before redisvl 0.32.0, which parses
them, every read that searches (``get_tuple`` without a checkpoint id,
``list``, pending writes, ``delete_thread``) raised ``AttributeError``.

Each test runs ``RedisSaver``, ``ShallowRedisSaver``, ``AsyncRedisSaver`` and
``AsyncShallowRedisSaver`` on every client setting in ``RESP3_CLIENTS``.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, AsyncIterator, Iterator, TypedDict, Union

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    Checkpoint,
    CheckpointMetadata,
    create_checkpoint,
    empty_checkpoint,
)
from langgraph.graph import END, START, StateGraph
from redis import Redis
from redis.asyncio import Redis as AsyncRedis
from testcontainers.redis import RedisContainer

from langgraph.checkpoint.redis import AsyncRedisSaver, RedisSaver
from langgraph.checkpoint.redis.ashallow import AsyncShallowRedisSaver
from langgraph.checkpoint.redis.shallow import ShallowRedisSaver
from tests.resp3_test_utils import RESP3_CLIENTS

SYNC_SAVERS = [
    pytest.param(RedisSaver, id="full"),
    pytest.param(ShallowRedisSaver, id="shallow"),
]
ASYNC_SAVERS = [
    pytest.param(AsyncRedisSaver, id="full"),
    pytest.param(AsyncShallowRedisSaver, id="shallow"),
]

SyncSaver = Union[RedisSaver, ShallowRedisSaver]
AsyncSaver = Union[AsyncRedisSaver, AsyncShallowRedisSaver]


@pytest.fixture(scope="module")
def resp3_checkpoint_redis_container() -> Iterator[RedisContainer]:
    """A Redis 8 container of this module's own, named apart from the
    session-scoped ``redis_container``/``redis_url`` fixtures so this module
    never tears down the shared container."""
    container = RedisContainer("redis:8")
    container.start()
    try:
        yield container
    finally:
        container.stop()


@pytest.fixture(scope="module")
def resp3_checkpoint_redis_url(
    resp3_checkpoint_redis_container: RedisContainer,
) -> str:
    host = resp3_checkpoint_redis_container.get_container_host_ip()
    port = resp3_checkpoint_redis_container.get_exposed_port(6379)
    return f"redis://{host}:{port}"


@pytest.fixture(autouse=True)
def _clean_redis(resp3_checkpoint_redis_url: str) -> Iterator[None]:
    client = Redis.from_url(resp3_checkpoint_redis_url)
    client.flushall()
    yield
    client.close()


@pytest.fixture(params=RESP3_CLIENTS)
def resp3_client(
    request: pytest.FixtureRequest, resp3_checkpoint_redis_url: str
) -> Iterator[Redis]:
    client = Redis.from_url(resp3_checkpoint_redis_url, **request.param)
    yield client
    client.close()


@pytest.fixture(params=RESP3_CLIENTS)
async def aresp3_client(
    request: pytest.FixtureRequest, resp3_checkpoint_redis_url: str
) -> AsyncIterator[AsyncRedis]:
    client = AsyncRedis.from_url(resp3_checkpoint_redis_url, **request.param)
    yield client
    await client.aclose()


def _config(thread_id: str, checkpoint_ns: str = "") -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id, "checkpoint_ns": checkpoint_ns}}


def _checkpoints() -> tuple[Checkpoint, Checkpoint]:
    first = empty_checkpoint()
    first["channel_values"] = {"messages": ["hello"]}
    first["channel_versions"] = {"messages": "1"}
    second = create_checkpoint(first, None, 2)
    second["channel_values"] = {"messages": ["hello", "world"]}
    second["channel_versions"] = {"messages": "2"}
    return first, second


def _metadata(step: int) -> CheckpointMetadata:
    return {"source": "loop", "step": step, "writes": {}}  # type: ignore[typeddict-unknown-key]


def _write_ids(writes: Any) -> list[tuple[str, str, Any]]:
    return sorted((task_id, channel, value) for task_id, channel, value in writes)


# --- sync -------------------------------------------------------------------


@pytest.mark.parametrize("saver_cls", SYNC_SAVERS)
def test_sync_saver_round_trips_checkpoints_on_resp3(
    saver_cls: type[SyncSaver], resp3_client: Redis
) -> None:
    saver = saver_cls(redis_client=resp3_client)
    saver.setup()
    first, second = _checkpoints()

    saved_first = saver.put(_config("t1"), first, _metadata(1), {"messages": "1"})
    saved_second = saver.put(saved_first, second, _metadata(2), {"messages": "2"})

    # Latest checkpoint, found by search since no checkpoint_id is given
    latest = saver.get_tuple(_config("t1"))
    assert latest is not None
    assert latest.checkpoint["id"] == second["id"]
    assert latest.checkpoint["channel_values"] == {"messages": ["hello", "world"]}
    assert latest.metadata["step"] == 2

    # The same checkpoint by id
    by_id = saver.get_tuple(saved_second)
    assert by_id is not None
    assert by_id.checkpoint["id"] == second["id"]

    listed = list(saver.list(_config("t1")))
    expected = (
        [second["id"]]
        if saver_cls is ShallowRedisSaver
        else [
            second["id"],
            first["id"],
        ]
    )
    assert [t.checkpoint["id"] for t in listed] == expected

    # A metadata filter goes through the same search
    filtered = list(saver.list(None, filter={"step": 2}))
    assert [t.checkpoint["id"] for t in filtered] == [second["id"]]
    assert list(saver.list(None, filter={"step": 99})) == []

    # An unknown thread is empty, not an error
    assert saver.get_tuple(_config("missing")) is None
    assert list(saver.list(_config("missing"))) == []


@pytest.mark.parametrize("saver_cls", SYNC_SAVERS)
def test_sync_saver_reads_pending_writes_on_resp3(
    saver_cls: type[SyncSaver], resp3_client: Redis
) -> None:
    saver = saver_cls(redis_client=resp3_client)
    saver.setup()
    first, _ = _checkpoints()
    saved = saver.put(_config("t1"), first, _metadata(1), {"messages": "1"})

    saver.put_writes(saved, [("messages", "a"), ("other", {"k": 1})], "task-1")
    saver.put_writes(saved, [("messages", "b")], "task-2")

    expected = [
        ("task-1", "messages", "a"),
        ("task-1", "other", {"k": 1}),
        ("task-2", "messages", "b"),
    ]
    by_id = saver.get_tuple(saved)
    assert by_id is not None
    assert _write_ids(by_id.pending_writes) == expected

    latest = saver.get_tuple(_config("t1"))
    assert latest is not None
    assert _write_ids(latest.pending_writes) == expected

    listed = list(saver.list(_config("t1")))
    assert len(listed) == 1
    assert _write_ids(listed[0].pending_writes) == expected


@pytest.mark.parametrize("saver_cls", SYNC_SAVERS)
def test_sync_saver_deletes_thread_on_resp3(
    saver_cls: type[SyncSaver], resp3_client: Redis
) -> None:
    saver = saver_cls(redis_client=resp3_client)
    saver.setup()
    first, second = _checkpoints()
    for thread_id in ("doomed", "kept"):
        saved = saver.put(_config(thread_id), first, _metadata(1), {"messages": "1"})
        saved = saver.put(saved, second, _metadata(2), {"messages": "2"})
        saver.put_writes(saved, [("messages", "w")], "task-1")

    saver.delete_thread("doomed")

    assert saver.get_tuple(_config("doomed")) is None
    assert list(saver.list(_config("doomed"))) == []
    assert not list(resp3_client.scan_iter(match="*doomed*"))

    kept = saver.get_tuple(_config("kept"))
    assert kept is not None
    assert kept.checkpoint["id"] == second["id"]
    assert _write_ids(kept.pending_writes) == [("task-1", "messages", "w")]


# --- async ------------------------------------------------------------------


@pytest.mark.parametrize("saver_cls", ASYNC_SAVERS)
async def test_async_saver_round_trips_checkpoints_on_resp3(
    saver_cls: type[AsyncSaver], aresp3_client: AsyncRedis
) -> None:
    saver = saver_cls(redis_client=aresp3_client)
    await saver.asetup()
    first, second = _checkpoints()

    saved_first = await saver.aput(
        _config("t1"), first, _metadata(1), {"messages": "1"}
    )
    saved_second = await saver.aput(
        saved_first, second, _metadata(2), {"messages": "2"}
    )

    latest = await saver.aget_tuple(_config("t1"))
    assert latest is not None
    assert latest.checkpoint["id"] == second["id"]
    assert latest.checkpoint["channel_values"] == {"messages": ["hello", "world"]}
    assert latest.metadata["step"] == 2

    by_id = await saver.aget_tuple(saved_second)
    assert by_id is not None
    assert by_id.checkpoint["id"] == second["id"]

    listed = [t async for t in saver.alist(_config("t1"))]
    expected = (
        [second["id"]]
        if saver_cls is AsyncShallowRedisSaver
        else [
            second["id"],
            first["id"],
        ]
    )
    assert [t.checkpoint["id"] for t in listed] == expected

    filtered = [t async for t in saver.alist(None, filter={"step": 2})]
    assert [t.checkpoint["id"] for t in filtered] == [second["id"]]
    assert [t async for t in saver.alist(None, filter={"step": 99})] == []

    assert await saver.aget_tuple(_config("missing")) is None
    assert [t async for t in saver.alist(_config("missing"))] == []


@pytest.mark.parametrize("saver_cls", ASYNC_SAVERS)
async def test_async_saver_reads_pending_writes_on_resp3(
    saver_cls: type[AsyncSaver], aresp3_client: AsyncRedis
) -> None:
    saver = saver_cls(redis_client=aresp3_client)
    await saver.asetup()
    first, _ = _checkpoints()
    saved = await saver.aput(_config("t1"), first, _metadata(1), {"messages": "1"})

    await saver.aput_writes(saved, [("messages", "a"), ("other", {"k": 1})], "task-1")
    await saver.aput_writes(saved, [("messages", "b")], "task-2")

    expected = [
        ("task-1", "messages", "a"),
        ("task-1", "other", {"k": 1}),
        ("task-2", "messages", "b"),
    ]
    by_id = await saver.aget_tuple(saved)
    assert by_id is not None
    assert _write_ids(by_id.pending_writes) == expected

    latest = await saver.aget_tuple(_config("t1"))
    assert latest is not None
    assert _write_ids(latest.pending_writes) == expected

    listed = [t async for t in saver.alist(_config("t1"))]
    assert len(listed) == 1
    assert _write_ids(listed[0].pending_writes) == expected


@pytest.mark.parametrize("saver_cls", ASYNC_SAVERS)
async def test_async_saver_deletes_thread_on_resp3(
    saver_cls: type[AsyncSaver], aresp3_client: AsyncRedis
) -> None:
    saver = saver_cls(redis_client=aresp3_client)
    await saver.asetup()
    first, second = _checkpoints()
    for thread_id in ("doomed", "kept"):
        saved = await saver.aput(
            _config(thread_id), first, _metadata(1), {"messages": "1"}
        )
        saved = await saver.aput(saved, second, _metadata(2), {"messages": "2"})
        await saver.aput_writes(saved, [("messages", "w")], "task-1")

    await saver.adelete_thread("doomed")

    assert await saver.aget_tuple(_config("doomed")) is None
    assert [t async for t in saver.alist(_config("doomed"))] == []
    assert not [k async for k in aresp3_client.scan_iter(match="*doomed*")]

    kept = await saver.aget_tuple(_config("kept"))
    assert kept is not None
    assert kept.checkpoint["id"] == second["id"]
    assert _write_ids(kept.pending_writes) == [("task-1", "messages", "w")]


# --- a graph end to end -----------------------------------------------------


class _State(TypedDict):
    messages: Annotated[list[str], operator.add]


def _graph() -> StateGraph:
    builder = StateGraph(_State)
    builder.add_node("first", lambda state: {"messages": ["first"]})
    builder.add_node("second", lambda state: {"messages": ["second"]})
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    return builder


@pytest.mark.parametrize("saver_cls", SYNC_SAVERS)
def test_sync_graph_resumes_thread_on_resp3(
    saver_cls: type[SyncSaver], resp3_client: Redis
) -> None:
    saver = saver_cls(redis_client=resp3_client)
    saver.setup()
    graph = _graph().compile(checkpointer=saver, interrupt_before=["second"])
    config: RunnableConfig = {"configurable": {"thread_id": "g1"}}

    graph.invoke({"messages": ["start"]}, config)
    paused = graph.get_state(config)
    assert paused.next == ("second",)
    assert paused.values["messages"] == ["start", "first"]

    result = graph.invoke(None, config)
    assert result["messages"] == ["start", "first", "second"]
    assert graph.get_state(config).next == ()
    assert len(list(graph.get_state_history(config))) >= 1


@pytest.mark.parametrize("saver_cls", ASYNC_SAVERS)
async def test_async_graph_resumes_thread_on_resp3(
    saver_cls: type[AsyncSaver], aresp3_client: AsyncRedis
) -> None:
    saver = saver_cls(redis_client=aresp3_client)
    await saver.asetup()
    graph = _graph().compile(checkpointer=saver, interrupt_before=["second"])
    config: RunnableConfig = {"configurable": {"thread_id": "g1"}}

    await graph.ainvoke({"messages": ["start"]}, config)
    paused = await graph.aget_state(config)
    assert paused.next == ("second",)
    assert paused.values["messages"] == ["start", "first"]

    result = await graph.ainvoke(None, config)
    assert result["messages"] == ["start", "first", "second"]
    assert (await graph.aget_state(config)).next == ()
    assert len([s async for s in graph.aget_state_history(config)]) >= 1
