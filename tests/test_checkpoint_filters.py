import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Any

import orjson
import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    Checkpoint,
    CheckpointMetadata,
    create_checkpoint,
    empty_checkpoint,
)
from langgraph.graph import START, StateGraph
from redis import Redis
from redis.asyncio.cluster import RedisCluster as AsyncRedisCluster
from redis.cluster import RedisCluster
from redis.commands.search.aggregation import Cursor
from redis.exceptions import TimeoutError as RedisTimeoutError
from typing_extensions import TypedDict
from ulid import ULID

from langgraph.checkpoint.redis import RedisSaver
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from langgraph.checkpoint.redis.ashallow import AsyncShallowRedisSaver
from langgraph.checkpoint.redis.shallow import ShallowRedisSaver
from langgraph.checkpoint.redis.util import _to_aggregate_result, safely_decode
from tests.resp3_test_utils import RESP3_CLIENTS

METADATA_SAVERS = [
    RedisSaver,
    AsyncRedisSaver,
    ShallowRedisSaver,
    AsyncShallowRedisSaver,
]


def _make_checkpoint(checkpoint_id: str) -> Checkpoint:
    return Checkpoint(
        v=1,
        id=checkpoint_id,
        ts="2024-01-01T00:00:00Z",
        channel_values={"messages": [f"checkpoint-{checkpoint_id}"]},
        channel_versions={"messages": "1"},
        versions_seen={"agent": {"messages": "1"}},
        pending_sends=[],
        tasks=[],
    )


@pytest.fixture
def metadata_client_options(request: pytest.FixtureRequest) -> dict[str, Any]:
    return getattr(request, "param", {})


@pytest.fixture(
    params=METADATA_SAVERS,
    ids=lambda cls: cls.__name__,
)
async def metadata_saver(
    request: pytest.FixtureRequest,
    redis_url: str,
    metadata_client_options: dict[str, Any],
) -> AsyncIterator[Any]:
    cls = request.param
    if cls in (AsyncRedisSaver, AsyncShallowRedisSaver):
        async with cls.from_conn_string(
            redis_url, connection_args=metadata_client_options
        ) as saver:
            await saver.asetup()
            yield saver
    else:
        with cls.from_conn_string(
            redis_url, connection_args=metadata_client_options
        ) as saver:
            saver.setup()
            yield saver


@pytest.fixture
async def seeded_metadata_saver(
    request: pytest.FixtureRequest, metadata_saver: Any
) -> Any:
    await _seed_metadata_cursor_checkpoints(
        metadata_saver, count=getattr(request, "param", 105)
    )
    return metadata_saver


@pytest.fixture(params=METADATA_SAVERS, ids=lambda cls: cls.__name__)
async def cluster_metadata_saver(
    request: pytest.FixtureRequest,
    redis_cluster_port: int,
    metadata_client_options: dict[str, Any],
) -> AsyncIterator[tuple[Any, RedisCluster]]:
    cls = request.param
    sync_cls = RedisSaver if cls in (RedisSaver, AsyncRedisSaver) else ShallowRedisSaver
    with RedisCluster(
        host="127.0.0.1", port=redis_cluster_port, protocol=2
    ) as seed_client:
        seed_client.flushall()
        try:
            # Both reader types consume the same storage format. Initialize
            # indexes and data through the sync writer: older redis-py versions
            # have an unrelated async cluster JSON pipeline incompatibility.
            seed = sync_cls(redis_client=seed_client)
            seed.setup()
            await _seed_metadata_cursor_checkpoints(seed)
            options = {
                "host": "127.0.0.1",
                "port": redis_cluster_port,
                **metadata_client_options,
            }
            if cls in (AsyncRedisSaver, AsyncShallowRedisSaver):
                async with AsyncRedisCluster(**options) as client:
                    yield cls(redis_client=client), seed_client
            else:
                with RedisCluster(**options) as client:
                    yield cls(redis_client=client), seed_client
        finally:
            seed_client.flushall()


async def _put_metadata_checkpoint(
    saver: Any,
    step: int,
    metadata: dict[str, Any],
    namespace: str = "",
    *,
    checkpoint: Checkpoint | None = None,
) -> RunnableConfig:
    # Separate threads preserve the same dataset with shallow and full savers.
    config: RunnableConfig = {
        "configurable": {
            "thread_id": f"metadata-{step}",
            "checkpoint_ns": namespace,
            "run_id": f"run-{step}",
        }
    }
    if checkpoint is None:
        checkpoint = _make_checkpoint(str(ULID.from_timestamp(1700000000 + step)))
    args = (config, checkpoint, {"source": "loop", "step": step, **metadata}, {})
    if isinstance(saver, (AsyncRedisSaver, AsyncShallowRedisSaver)):
        return await saver.aput(*args)
    return saver.put(*args)


async def _list_metadata_checkpoints(
    saver: Any, config: RunnableConfig | None = None, **kwargs: Any
) -> list[Any]:
    if isinstance(saver, (AsyncRedisSaver, AsyncShallowRedisSaver)):
        return [item async for item in saver.alist(config, **kwargs)]
    return list(saver.list(config, **kwargs))


async def _seed_metadata_cursor_checkpoints(saver: Any, count: int = 105) -> None:
    for step in range(count):
        await _put_metadata_checkpoint(
            saver,
            step,
            {
                "user_id": "alice" if step in (0, 50, 104) else "bob",
                "ordinal": step,
            },
        )


def _metadata_cursor_count(saver: Any, client: Redis | RedisCluster) -> int:
    stats = safely_decode(client.ft(saver.checkpoints_index.name).info())[
        "cursor_stats"
    ]
    if not isinstance(stats, dict):
        stats = dict(zip(stats[::2], stats[1::2]))
    return int(stats["index_total"])


@pytest.mark.parametrize(
    "filter_, expected_steps",
    [
        ({"user_id": "alice"}, [2, 0]),
        ({"score": 42}, [2, 0]),
        ({"source": "loop", "user_id": "alice"}, [2, 0]),
        ({"step": 0, "user_id": "alice"}, [0]),
        ({"thread_id": "metadata-0", "user_id": "alice"}, [0]),
        ({"run_id": "run-0", "user_id": "alice"}, [0]),
        ({"user_id": "alice", "score": 99}, []),
        ({"user_id": "Alice"}, []),
        ({"labels": ["a", "b"]}, [2, 0]),
        ({"labels": ["a"]}, []),
        ({"labels": "a"}, []),
        ({"details": {"nested": [1, 2]}}, [0]),
        ({"details": {"nested": [1, 2], "extra": True}}, [2]),
        ({"flag": False}, [2, 0]),
        ({"missing": "value"}, []),
        ({"missing": None}, [2, 1, 0]),
        ({"nullable": None}, [2, 1, 0]),
        pytest.param({"flag": 0}, [2, 0], id="zero-equals-false"),
        pytest.param({"empty": ""}, [0], id="empty-string"),
        pytest.param({"empty": []}, [1], id="empty-list"),
        pytest.param({"empty": {}}, [2], id="empty-dict"),
        pytest.param(
            {"owner.name": "用户 🚀 |:{}\\"}, [2, 1, 0], id="unicode-literal-key"
        ),
        pytest.param({"owner.name": "nested"}, [], id="literal-key-not-nested"),
    ],
)
async def test_list_matches_custom_metadata_by_equality(
    metadata_saver: Any, filter_: dict[str, Any], expected_steps: list[int]
) -> None:
    for step in range(3):
        metadata: dict[str, Any] = {
            "user_id": "bob" if step == 1 else "alice",
            "score": 99 if step == 1 else 42,
            "labels": ["b", "a"] if step == 1 else ["a", "b"],
            "details": {"nested": [2, 1] if step == 1 else [1, 2]},
            "flag": step == 1,
            "empty": ["", [], {}][step],
            "owner.name": "用户 🚀 |:{}\\",
            "owner": {"name": "nested"},
        }
        if step == 2:
            metadata["details"]["extra"] = True
        if step != 1:
            metadata["nullable"] = None
        await _put_metadata_checkpoint(metadata_saver, step, metadata)

    matches = await _list_metadata_checkpoints(metadata_saver, filter=filter_)
    assert [item.metadata["step"] for item in matches] == expected_steps


@pytest.mark.parametrize("before_step", [None, 1, 4])
async def test_list_applies_limit_after_metadata_filtering(
    metadata_saver: Any, before_step: int | None
) -> None:
    configs = [
        await _put_metadata_checkpoint(
            metadata_saver, step, {"user_id": "alice" if step < 2 else "bob"}
        )
        for step in range(5)
    ]
    before = configs[before_step] if before_step is not None else None
    for limit in (None, 0, 1, 2, 5):
        expected = [
            step for step in (1, 0) if before_step is None or step < before_step
        ]
        if limit:
            expected = expected[:limit]
        matches = await _list_metadata_checkpoints(
            metadata_saver, filter={"user_id": "alice"}, limit=limit, before=before
        )
        assert [item.metadata["step"] for item in matches] == expected, f"{limit=}"


async def test_list_rejects_negative_limits(metadata_saver: Any) -> None:
    for limit in (-1, -5):
        for filter_ in (None, {"source": "loop"}, {"user_id": "alice"}):
            with pytest.raises(ValueError, match="limit must be >= 0"):
                await _list_metadata_checkpoints(
                    metadata_saver, filter=filter_, limit=limit
                )


@pytest.mark.parametrize(
    "seeded_metadata_saver, filter_, limit, expected_steps",
    [
        *[
            pytest.param(
                count,
                {"missing": None},
                None,
                list(reversed(range(count))),
                id=f"candidates-{count}",
            )
            for count in (0, 99, 100, 101, 200)
        ],
        pytest.param(105, {"ordinal": 104}, 1, [104], id="match-after-empty-page"),
        pytest.param(105, {"ordinal": -1}, 1, [], id="no-matches"),
    ],
    indirect=["seeded_metadata_saver"],
)
async def test_metadata_cursor_pagination(
    seeded_metadata_saver: Any,
    client: Redis,
    filter_: dict[str, Any],
    limit: int | None,
    expected_steps: list[int],
) -> None:
    matches = await _list_metadata_checkpoints(
        seeded_metadata_saver, filter=filter_, limit=limit
    )
    assert [item.metadata["step"] for item in matches] == expected_steps
    assert _metadata_cursor_count(seeded_metadata_saver, client) == 0


@pytest.mark.parametrize(
    "metadata_client_options",
    [pytest.param({"protocol": 2}, id="resp2"), *RESP3_CLIENTS],
    indirect=True,
)
async def test_cluster_metadata_filter_reads_all_pages_before_limiting(
    cluster_metadata_saver: tuple[Any, RedisCluster],
) -> None:
    saver, _ = cluster_metadata_saver
    for limit, expected in [(1, [104]), (2, [104, 50]), (None, [104, 50, 0])]:
        matches = await _list_metadata_checkpoints(
            saver, filter={"source": "loop", "user_id": "alice"}, limit=limit
        )
        assert [item.metadata["step"] for item in matches] == expected


async def test_cluster_metadata_filter_releases_cursor_after_comparison_error(
    cluster_metadata_saver: tuple[Any, RedisCluster],
) -> None:
    class FailingComparison:
        def __eq__(self, other: Any) -> bool:
            raise RuntimeError("metadata comparison failed")

    saver, client = cluster_metadata_saver
    with pytest.raises(RuntimeError, match="metadata comparison failed"):
        await _list_metadata_checkpoints(
            saver, filter={"user_id": FailingComparison()}, limit=1
        )
    assert _metadata_cursor_count(saver, client) == 0


@pytest.mark.parametrize(
    "cluster_metadata_saver, failure",
    [
        pytest.param(cls, failure, id=f"{cls.__name__}-{failure}")
        for cls in METADATA_SAVERS
        for failure in ("timeout", "cancel")
        if failure == "timeout" or cls in (AsyncRedisSaver, AsyncShallowRedisSaver)
    ],
    indirect=["cluster_metadata_saver"],
)
async def test_metadata_cursor_releases_after_interrupted_read(
    cluster_metadata_saver: tuple[Any, RedisCluster],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    saver, client = cluster_metadata_saver
    execute = saver._redis.execute_command
    is_async = isinstance(saver, (AsyncRedisSaver, AsyncShallowRedisSaver))
    if is_async:

        async def interrupted_read(*args: Any, **kwargs: Any) -> Any:
            if args[:2] == ("FT.CURSOR", "READ"):
                assert _metadata_cursor_count(saver, client) == 1
                if failure == "cancel":
                    task = asyncio.current_task()
                    assert task is not None
                    task.cancel("cursor read interrupted")
                    await asyncio.sleep(0)
                raise RedisTimeoutError("cursor read interrupted")
            return await execute(*args, **kwargs)

    else:

        def interrupted_read(*args: Any, **kwargs: Any) -> Any:
            if args[:2] == ("FT.CURSOR", "READ"):
                assert _metadata_cursor_count(saver, client) == 1
                raise RedisTimeoutError("cursor read interrupted")
            return execute(*args, **kwargs)

    monkeypatch.setattr(saver._redis, "execute_command", interrupted_read)
    expected_error = (
        asyncio.CancelledError if failure == "cancel" else RedisTimeoutError
    )
    with pytest.raises(expected_error, match="cursor read interrupted"):
        listing = _list_metadata_checkpoints(saver, filter={"user_id": "alice"})
        await (asyncio.create_task(listing) if is_async else listing)
    assert _metadata_cursor_count(saver, client) == 0


async def test_metadata_cursor_skips_expired_unread_checkpoints(
    seeded_metadata_saver: Any, client: Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    saver = seeded_metadata_saver
    aggregate = saver.checkpoints_index.aggregate

    def expire_unread(reply: Any, request: Any) -> Any:
        if not isinstance(request, Cursor):
            result = _to_aggregate_result(reply, request)
            assert result.cursor is not None and result.cursor.cid
            returned = {
                dict(zip(row[::2], row[1::2]))["__key"]
                for row in safely_decode(result.rows)
            }
            unread = (
                set(safely_decode(list(client.scan_iter(match="checkpoint:*"))))
                - returned
            )
            assert len(unread) == 5
            for key in unread:
                client.pexpire(key, 0)
        return reply

    if isinstance(saver, (AsyncRedisSaver, AsyncShallowRedisSaver)):

        async def aggregate_and_expire(request: Any) -> Any:
            return expire_unread(await aggregate(request), request)

    else:

        def aggregate_and_expire(request: Any) -> Any:
            return expire_unread(aggregate(request), request)

    monkeypatch.setattr(saver.checkpoints_index, "aggregate", aggregate_and_expire)
    matches = await _list_metadata_checkpoints(saver, filter={"missing": None})
    assert len(matches) == 100
    assert _metadata_cursor_count(saver, client) == 0


@pytest.mark.parametrize("missing_field", ["$.metadata", "$.checkpoint"])
async def test_metadata_filter_skips_damaged_nonmatching_checkpoint(
    metadata_saver: Any, client: Redis, missing_field: str
) -> None:
    alice = await _put_metadata_checkpoint(metadata_saver, 0, {"user_id": "alice"})
    await _put_metadata_checkpoint(metadata_saver, 1, {"user_id": "bob"})
    (key,) = client.scan_iter(match="checkpoint:metadata-1:*")
    client.json().delete(key, missing_field)

    matches = await _list_metadata_checkpoints(
        metadata_saver, filter={"user_id": "alice"}
    )
    assert [item.config for item in matches] == [alice]
    assert _metadata_cursor_count(metadata_saver, client) == 0


@pytest.mark.parametrize(
    "metadata_client_options",
    [pytest.param({"protocol": 2}, id="resp2"), *RESP3_CLIENTS],
    indirect=True,
)
async def test_list_metadata_filter_reaches_past_search_and_aggregate_limits(
    seeded_metadata_saver: Any, client: Redis, max_search_results: Any
) -> None:
    max_search_results(100)
    previous = next(iter(client.ft().config_get("MAXAGGREGATERESULTS").values()))
    if safely_decode(previous) == "unlimited":
        previous = -1
    client.ft().config_set("MAXAGGREGATERESULTS", 100)
    try:
        for limit, expected in [(2, [104, 50]), (None, [104, 50, 0])]:
            matches = await _list_metadata_checkpoints(
                seeded_metadata_saver, filter={"user_id": "alice"}, limit=limit
            )
            assert [item.metadata["step"] for item in matches] == expected
            assert all(item.checkpoint["channel_values"] for item in matches)
    finally:
        client.ft().config_set("MAXAGGREGATERESULTS", previous)


async def test_list_metadata_filter_preserves_namespaces_and_pending_writes(
    metadata_saver: Any,
) -> None:
    metadata = {"user_id": "alice", "custom": "kept", "parents": {}}
    checkpoint = create_checkpoint(empty_checkpoint(), {}, 1)
    checkpoint["id"] = str(ULID.from_timestamp(1700000000))
    checkpoint["channel_values"] = {
        "count": 3,
        "messages": [HumanMessage("hi", id="m-1")],
    }
    checkpoint["channel_versions"] = {"count": "1", "messages": "1"}
    root = await _put_metadata_checkpoint(
        metadata_saver, 0, metadata, checkpoint=checkpoint
    )
    await _put_metadata_checkpoint(metadata_saver, 0, metadata, "child")
    # Other threads ensure config restrictions exclude matching metadata.
    await _put_metadata_checkpoint(metadata_saver, 1, metadata)
    await _put_metadata_checkpoint(metadata_saver, 2, {"user_id": "bob"})
    if isinstance(metadata_saver, (AsyncRedisSaver, AsyncShallowRedisSaver)):
        fetched = await metadata_saver.aget_tuple(root)
    else:
        fetched = metadata_saver.get_tuple(root)

    # Custom filters preserve every tuple field, including empty pending writes.
    matches = await _list_metadata_checkpoints(
        metadata_saver, root, filter={"custom": "kept"}
    )
    assert matches == [fetched]
    assert not await _list_metadata_checkpoints(
        metadata_saver, root, filter={"custom": "other"}
    )

    if isinstance(metadata_saver, (AsyncRedisSaver, AsyncShallowRedisSaver)):
        await metadata_saver.aput_writes(root, [("messages", "done")], "task")
        fetched = await metadata_saver.aget_tuple(root)
    else:
        metadata_saver.put_writes(root, [("messages", "done")], "task")
        fetched = metadata_saver.get_tuple(root)

    matches = await _list_metadata_checkpoints(
        metadata_saver, root, filter={"user_id": "alice"}, limit=1
    )
    assert matches == [fetched]
    assert [item.metadata["step"] for item in matches] == [0]
    assert matches[0].pending_writes == [("task", "messages", "done")]
    assert not await _list_metadata_checkpoints(
        metadata_saver, root, filter={"user_id": "bob"}, limit=1
    )

    thread = {"configurable": {"thread_id": "metadata-0"}}
    matches = await _list_metadata_checkpoints(
        metadata_saver, thread, filter={"user_id": "alice"}
    )
    assert sorted(item.config["configurable"]["checkpoint_ns"] for item in matches) == [
        "",
        "child",
    ]


async def test_list_matches_decoded_typed_metadata(
    metadata_saver: Any, client: Redis, typed_json_record: tuple[dict, dict]
) -> None:
    wire, values = typed_json_record
    saved = await _put_metadata_checkpoint(metadata_saver, 0, {})
    key = next(client.scan_iter(match="checkpoint:*"))
    raw = client.json().get(key)
    raw["checkpoint"]["type"] = "redis-json-typed"
    metadata = {"source": "loop", "step": 0, "payload": wire}
    raw["metadata"] = (
        orjson.dumps(metadata).decode()
        if isinstance(raw["metadata"], str)
        else metadata
    )
    client.json().set(key, "$", raw)

    matches = await _list_metadata_checkpoints(
        metadata_saver, filter={"payload": values}, limit=1
    )
    assert len(matches) == 1
    assert matches[0].config == saved
    assert matches[0].metadata["payload"] == values
    assert not await _list_metadata_checkpoints(
        metadata_saver, filter={"payload": wire}, limit=1
    )
    assert client.json().get(key) == raw


def test_list_filters_run_id_and_thread_id(redis_url: str) -> None:
    with RedisSaver.from_conn_string(redis_url) as checkpointer:
        checkpointer.setup()

        thread_id = "thread-filter-sync"
        run_id_1 = "run-1"
        run_id_2 = "run-2"

        config_1: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": "",
                "checkpoint_id": "1",
                "run_id": run_id_1,
            }
        }
        config_2: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": "",
                "checkpoint_id": "2",
            }
        }

        checkpointer.put(
            config=config_1,
            checkpoint=_make_checkpoint("1"),
            metadata=CheckpointMetadata(source="input", step=0, writes={}),
            new_versions={"messages": "1"},
        )

        checkpointer.put(
            config=config_2,
            checkpoint=_make_checkpoint("2"),
            metadata=CheckpointMetadata(
                source="input", step=1, writes={}, run_id=run_id_2
            ),
            new_versions={"messages": "1"},
        )

        run_id_results = list(checkpointer.list(None, filter={"run_id": run_id_1}))
        assert len(run_id_results) == 1
        assert run_id_results[0].checkpoint["id"] == "1"

        thread_id_results = list(
            checkpointer.list(None, filter={"thread_id": thread_id})
        )
        assert len(thread_id_results) == 2


@pytest.mark.asyncio
async def test_alist_filters_run_id_and_thread_id(redis_url: str) -> None:
    async with AsyncRedisSaver.from_conn_string(redis_url) as checkpointer:
        thread_id = "thread-filter-async"
        run_id_1 = "run-async-1"
        run_id_2 = "run-async-2"

        config_1: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": "",
                "checkpoint_id": "1",
                "run_id": run_id_1,
            }
        }
        config_2: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": "",
                "checkpoint_id": "2",
            }
        }

        await checkpointer.aput(
            config=config_1,
            checkpoint=_make_checkpoint("1"),
            metadata=CheckpointMetadata(source="input", step=0, writes={}),
            new_versions={"messages": "1"},
        )

        await checkpointer.aput(
            config=config_2,
            checkpoint=_make_checkpoint("2"),
            metadata=CheckpointMetadata(
                source="input", step=1, writes={}, run_id=run_id_2
            ),
            new_versions={"messages": "1"},
        )

        run_id_results = [
            item async for item in checkpointer.alist(None, filter={"run_id": run_id_1})
        ]
        assert len(run_id_results) == 1
        assert run_id_results[0].checkpoint["id"] == "1"

        thread_id_results = [
            item
            async for item in checkpointer.alist(None, filter={"thread_id": thread_id})
        ]
        assert len(thread_id_results) == 2


# Now test using the higher-level configuration
async def test_aget_state_history_run_id_and_thread_id_pregel(redis_url: str) -> None:
    class State(TypedDict):
        foo: str

    def node_1(state: State):
        return {"foo": "hi node1! " + state["foo"]}

    def node_2(state: State):
        return {"foo": "hi node2! " + state["foo"]}

    builder = StateGraph(State)
    builder.add_node("node_1", node_1)
    builder.add_node("node_2", node_2)
    builder.add_edge(START, "node_1")
    builder.add_edge("node_1", "node_2")

    async with AsyncRedisSaver.from_conn_string(redis_url) as checkpointer:
        await checkpointer.asetup()
        thread_id = uuid.uuid4()
        run_id_1 = uuid.uuid4()
        run_id_2 = uuid.uuid4()
        thread_id_2 = uuid.uuid4()
        run_id_3 = uuid.uuid4()
        graph = builder.compile(checkpointer=checkpointer)
        expected = {"foo": "hi node2! hi node1! input1"}
        result = await graph.ainvoke(
            {"foo": "input1"},
            config={"configurable": {"thread_id": thread_id, "run_id": run_id_1}},
        )
        assert result == expected
        expected = {"foo": "hi node2! hi node1! input2"}
        result = await graph.ainvoke(
            {"foo": "input2"},
            config={"configurable": {"thread_id": thread_id, "run_id": run_id_2}},
        )
        assert result == expected
        expected = {"foo": "hi node2! hi node1! input3"}
        result = await graph.ainvoke(
            {"foo": "input3"},
            config={"configurable": {"thread_id": thread_id_2, "run_id": run_id_3}},
        )
        assert result == expected
        full_history = []
        async for item in graph.aget_state_history(
            config={"configurable": {"thread_id": thread_id}}
        ):
            full_history.append(item)
        history_run_1 = []
        async for item in graph.aget_state_history(
            config={"configurable": {"thread_id": thread_id}},
            filter={"run_id": run_id_1},
        ):
            history_run_1.append(item)
        history_run_2 = []
        async for item in graph.aget_state_history(
            config={"configurable": {"thread_id": thread_id}},
            filter={"run_id": run_id_2},
        ):
            history_run_2.append(item)
        assert len(full_history) == 8
        assert full_history == history_run_2 + history_run_1
        history_run_3 = []
        async for item in graph.aget_state_history(
            config={"configurable": {"thread_id": thread_id_2}},
            filter={"run_id": run_id_3},
        ):
            history_run_3.append(item)
        assert len(history_run_3) == 4
        # run_id_3 was NOT on thread_id, so we expect no items
        async for item in graph.aget_state_history(
            config={"configurable": {"thread_id": thread_id}},
            filter={"run_id": run_id_3},
        ):
            raise Exception("Should not have any items")


def test_get_state_history_run_id_and_thread_id_pregel(redis_url: str) -> None:
    class State(TypedDict):
        foo: str

    def node_1(state: State):
        return {"foo": "hi node1! " + state["foo"]}

    def node_2(state: State):
        return {"foo": "hi node2! " + state["foo"]}

    builder = StateGraph(State)
    builder.add_node("node_1", node_1)
    builder.add_node("node_2", node_2)
    builder.add_edge(START, "node_1")
    builder.add_edge("node_1", "node_2")

    with RedisSaver.from_conn_string(redis_url) as checkpointer:
        checkpointer.setup()
        thread_id = uuid.uuid4()
        run_id_1 = uuid.uuid4()
        run_id_2 = uuid.uuid4()
        thread_id_2 = uuid.uuid4()
        run_id_3 = uuid.uuid4()
        graph = builder.compile(checkpointer=checkpointer)
        expected = {"foo": "hi node2! hi node1! input1"}
        result = graph.invoke(
            {"foo": "input1"},
            config={"configurable": {"thread_id": thread_id, "run_id": run_id_1}},
        )
        assert result == expected
        expected = {"foo": "hi node2! hi node1! input2"}
        result = graph.invoke(
            {"foo": "input2"},
            config={"configurable": {"thread_id": thread_id, "run_id": run_id_2}},
        )
        assert result == expected
        expected = {"foo": "hi node2! hi node1! input3"}
        result = graph.invoke(
            {"foo": "input3"},
            config={"configurable": {"thread_id": thread_id_2, "run_id": run_id_3}},
        )
        assert result == expected
        full_history = []
        for item in graph.get_state_history(
            config={"configurable": {"thread_id": thread_id}}
        ):
            full_history.append(item)
        history_run_1 = []
        for item in graph.get_state_history(
            config={"configurable": {"thread_id": thread_id}},
            filter={"run_id": run_id_1},
        ):
            history_run_1.append(item)
        history_run_2 = []
        for item in graph.get_state_history(
            config={"configurable": {"thread_id": thread_id}},
            filter={"run_id": run_id_2},
        ):
            history_run_2.append(item)
        assert len(full_history) == 8
        assert full_history == history_run_2 + history_run_1
        history_run_3 = []
        for item in graph.get_state_history(
            config={"configurable": {"thread_id": thread_id_2}},
            filter={"run_id": run_id_3},
        ):
            history_run_3.append(item)
        assert len(history_run_3) == 4
        # run_id_3 was NOT on thread_id, so we expect no items
        for item in graph.get_state_history(
            config={"configurable": {"thread_id": thread_id}},
            filter={"run_id": run_id_3},
        ):
            raise Exception("Should not have any items")
