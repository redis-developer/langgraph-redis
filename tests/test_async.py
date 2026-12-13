"""Tests for AsyncRedisSaver."""

import asyncio
import base64
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, AsyncIterator, Dict, List, Literal
from uuid import uuid4

import pytest
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_core.tools.base import BaseTool
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    Checkpoint,
    CheckpointMetadata,
    create_checkpoint,
    empty_checkpoint,
)
from redis.asyncio import BlockingConnectionPool, Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redisvl.exceptions import RedisVLError

from langgraph.checkpoint.redis import BaseRedisSaver
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from tests.list_history_utils import (
    COUNT,
    PROTOCOLS,
    SHORT_COUNT,
    assert_history,
    awrite_history,
    ids,
    open_cursors,
    short_cursor_reads,
    thread_config,
)


@pytest.fixture
async def test_data() -> Dict[str, Any]:
    """Test data fixture."""
    config_1: RunnableConfig = {
        "configurable": {
            "thread_id": "thread-1",
            "thread_ts": "1",
            "checkpoint_ns": "",
        }
    }
    config_2: RunnableConfig = {
        "configurable": {
            "thread_id": "thread-2",
            "checkpoint_id": "2",
            "checkpoint_ns": "",
        }
    }
    config_3: RunnableConfig = {
        "configurable": {
            "thread_id": "thread-2",
            "checkpoint_id": "2-inner",
            "checkpoint_ns": "inner",
        }
    }

    chkpnt_1: Checkpoint = empty_checkpoint()
    chkpnt_2: Checkpoint = create_checkpoint(chkpnt_1, {}, 1)
    chkpnt_3: Checkpoint = empty_checkpoint()

    metadata_1: CheckpointMetadata = {
        "source": "input",
        "step": 2,
        "writes": {},
    }
    metadata_2: CheckpointMetadata = {
        "source": "loop",
        "step": 1,
        "writes": {"foo": "bar"},
    }
    metadata_3: CheckpointMetadata = {
        "source": "",
        "step": 0,
        "writes": {},
    }

    return {
        "configs": [config_1, config_2, config_3],
        "checkpoints": [chkpnt_1, chkpnt_2, chkpnt_3],
        "metadata": [metadata_1, metadata_2, metadata_3],
    }


@pytest.fixture
async def saver(redis_url: str) -> AsyncGenerator[AsyncRedisSaver, None]:
    """Async saver fixture."""
    saver = AsyncRedisSaver(redis_url)
    await saver.asetup()
    yield saver


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,expected_count",
    [
        ({"source": "input"}, 1),  # Matches metadata.source
        ({"step": 1}, 1),  # Matches metadata.step
        ({}, 3),  # Retrieve all checkpoints
        ({"source": "update"}, 0),  # No matches
    ],
)
async def test_search(
    saver: AsyncRedisSaver,
    test_data: Dict[str, Any],
    query: Dict[str, Any],
    expected_count: int,
) -> None:
    """Test search functionality with different queries."""
    configs = test_data["configs"]
    checkpoints = test_data["checkpoints"]
    metadata = test_data["metadata"]

    # Save test data
    await saver.aput(configs[0], checkpoints[0], metadata[0], {})
    await saver.aput(configs[1], checkpoints[1], metadata[1], {})
    await saver.aput(configs[2], checkpoints[2], metadata[2], {})

    # Execute search
    search_results = [c async for c in saver.alist(None, filter=query)]
    assert len(search_results) == expected_count


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key, value",
    [
        ("source", "\x00abc"),  # Null character in value
    ],
)
async def test_null_chars(
    saver: AsyncRedisSaver,
    key: str,
    value: str,
    test_data: dict[str, list[Any]],
) -> None:
    config = await saver.aput(
        test_data["configs"][0],
        test_data["checkpoints"][0],
        {key: value},  # type: ignore[misc]
        {},
    )

    result = await saver.aget_tuple(config)
    assert result is not None, "Checkpoint not found in Redis"
    sanitized_value = value.replace("\x00", "")
    assert result.metadata[key] == sanitized_value  # type: ignore[literal-required]


@pytest.mark.asyncio
async def test_put_writes_async(redis_url: str, test_data: Dict[str, Any]) -> None:
    """Test storing writes in Redis asynchronously."""
    async with AsyncRedisSaver(redis_url) as saver:
        await saver.asetup()

        config = test_data["configs"][0]
        checkpoint = test_data["checkpoints"][0]
        metadata = test_data["metadata"][0]

        # First store a checkpoint
        saved_config = await saver.aput(config, checkpoint, metadata, {})

        # Test regular writes
        writes = [("channel1", "value1"), ("channel2", "value2")]
        task_id = "task1"
        await saver.aput_writes(saved_config, writes, task_id)

        # Test special writes (using WRITES_IDX_MAP)
        special_writes = [("__error__", "error_value"), ("channel3", "value3")]
        task_id2 = "task2"
        await saver.aput_writes(saved_config, special_writes, task_id2)

        # Verify writes through get_tuple
        result = await saver.aget_tuple(saved_config)
        assert result is not None, "Expected to find checkpoint"
        pending_writes = result.pending_writes
        assert pending_writes is not None, "Expected pending writes"
        assert len(pending_writes) > 0, "Expected at least one write"

        # Verify regular writes
        found_writes = {(w[1], w[2]) for w in pending_writes}
        assert ("channel1", "value1") in found_writes
        assert ("channel2", "value2") in found_writes

        # Verify special writes
        assert ("__error__", "error_value") in found_writes


@pytest.mark.asyncio
async def test_concurrent_writes_async(
    redis_url: str, test_data: Dict[str, Any]
) -> None:
    """Test concurrent writes to Redis."""
    async with AsyncRedisSaver(redis_url) as saver:
        await saver.asetup()

        config = test_data["configs"][0]
        checkpoint = test_data["checkpoints"][0]
        metadata = test_data["metadata"][0]

        # First store a checkpoint
        saved_config = await saver.aput(config, checkpoint, metadata, {})

        # Create multiple write operations
        tasks = []
        for i in range(5):
            writes = [(f"channel{i}", f"value{i}")]
            tasks.append(saver.aput_writes(saved_config, writes, f"task{i}"))

        # Execute writes concurrently
        await asyncio.gather(*tasks)

        # Verify all writes were stored
        result = await saver.aget_tuple(saved_config)
        assert result is not None, "Expected to find checkpoint"
        pending_writes = result.pending_writes
        assert pending_writes is not None, "Expected pending writes"

        found_writes = {(w[1], w[2]) for w in pending_writes}

        # Verify each write was stored
        for i in range(5):
            assert (f"channel{i}", f"value{i}") in found_writes


@pytest.mark.asyncio
async def test_from_conn_string_with_url(redis_url: str) -> None:
    """Test creating an AsyncRedisSaver with a connection URL."""
    async with AsyncRedisSaver.from_conn_string(redis_url) as saver:
        await saver.asetup()
        # Verify connection works by creating and checking a key
        await saver._redis.set("test_key", "test_value")
        value = await saver._redis.get("test_key")
        assert value == b"test_value"


@pytest.mark.asyncio
async def test_from_conn_string_with_client(redis_url: str) -> None:
    """Test creating an AsyncRedisSaver with an existing Redis client."""
    client = Redis.from_url(redis_url)
    try:
        async with AsyncRedisSaver.from_conn_string(redis_client=client) as saver:
            await saver.asetup()
            # Verify connection works
            await saver._redis.set("test_key2", "test_value")
            value = await saver._redis.get("test_key2")
            assert value == b"test_value"
    finally:
        await client.aclose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_from_conn_string_with_connection_args(redis_url: str) -> None:
    """Test creating an AsyncRedisSaver with connection arguments."""
    async with AsyncRedisSaver.from_conn_string(
        redis_url, connection_args={"decode_responses": True}
    ) as saver:
        await saver.asetup()
        # Test with decode_responses=True, so we get str instead of bytes
        await saver._redis.set("test_key3", "test_value")
        value = await saver._redis.get("test_key3")
        assert isinstance(value, str)  # not bytes
        assert value == "test_value"


@pytest.mark.asyncio
async def test_from_conn_string_cleanup(redis_url: str) -> None:
    """Test proper cleanup of Redis connections."""
    # When creating from URL
    client = None
    saver = None
    async with AsyncRedisSaver.from_conn_string(redis_url) as s:
        saver = s
        client = s._redis
        assert await client.ping()  # Connection works

    # When passing external client, should not close it
    ext_client = Redis.from_url(redis_url)
    try:
        async with AsyncRedisSaver.from_conn_string(redis_client=ext_client) as saver:
            client = saver._redis
            assert await client == ext_client
        assert await ext_client.ping()  # Should still work
    finally:
        await ext_client.aclose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_async_client_info_setting(redis_url: str, monkeypatch) -> None:
    """Test that async client_setinfo is called with correct library information."""
    from langgraph.checkpoint.redis.version import __full_lib_name__

    # Track if client_setinfo was called with the right parameters
    client_info_called = False

    # Store the original method
    original_client_setinfo = Redis.client_setinfo

    # Create a mock function for client_setinfo
    async def mock_client_setinfo(self, key, value):
        nonlocal client_info_called
        # Track calls with our full lib name
        if key == "LIB-NAME" and value == __full_lib_name__:
            client_info_called = True
        # Call original method to ensure normal function
        return await original_client_setinfo(self, key, value)

    # Apply the mock
    monkeypatch.setattr(Redis, "client_setinfo", mock_client_setinfo)

    # Test client info setting when creating a new saver with async context manager
    async with AsyncRedisSaver.from_conn_string(redis_url) as saver:
        await saver.asetup()
        # __aenter__ should have called aset_client_info

    # Verify client_setinfo was called with our library info
    assert client_info_called, "client_setinfo was not called with our library name"


@pytest.mark.asyncio
async def test_async_client_info_fallback_to_echo(redis_url: str, monkeypatch) -> None:
    """Test that async client_setinfo falls back to echo when not available."""
    from redis.exceptions import ResponseError

    from langgraph.checkpoint.redis.version import __redisvl_version__

    # Expected client info format
    expected_client_info = f"redis-py(redisvl_v{__redisvl_version__})"

    # Remove client_setinfo to simulate older Redis version
    async def mock_client_setinfo(self, key, value):
        raise ResponseError("ERR unknown command")

    # Track if echo was called as fallback
    echo_called = False
    original_echo = Redis.echo

    # Create mock for echo
    async def mock_echo(self, message):
        nonlocal echo_called
        echo_called = True
        assert message == expected_client_info
        return await original_echo(self, message)

    # Apply the mocks
    monkeypatch.setattr(Redis, "client_setinfo", mock_client_setinfo)
    monkeypatch.setattr(Redis, "echo", mock_echo)

    # Test client info setting with fallback
    async with AsyncRedisSaver.from_conn_string(redis_url) as saver:
        await saver.asetup()
        # __aenter__ should have called aset_client_info with fallback to echo

    # Verify echo was called as fallback
    assert (
        echo_called
    ), "echo was not called as fallback when async client_setinfo failed"


@pytest.mark.asyncio
async def test_async_client_info_graceful_failure(redis_url: str, monkeypatch) -> None:
    """Test that async client info setting fails gracefully when all methods fail."""
    from redis.exceptions import ResponseError

    # Create a patch for the RedisVL validation to avoid it using echo
    from redisvl.redis.connection import RedisConnectionFactory

    original_validate = RedisConnectionFactory.validate_async_redis

    # Create a replacement validation function that doesn't use echo
    async def mock_validate(redis_client, lib_name=None):
        return redis_client

    # Apply the validation mock first to prevent echo from being called by RedisVL
    monkeypatch.setattr(RedisConnectionFactory, "validate_async_redis", mock_validate)

    # Simulate failures for both methods
    async def mock_client_setinfo(self, key, value):
        raise ResponseError("ERR unknown command")

    async def mock_echo(self, message):
        raise ResponseError("ERR connection broken")

    # Apply the Redis mocks
    monkeypatch.setattr(Redis, "client_setinfo", mock_client_setinfo)
    monkeypatch.setattr(Redis, "echo", mock_echo)

    # Should not raise any exceptions when both methods fail
    try:
        async with AsyncRedisSaver.from_conn_string(redis_url) as saver:
            await saver.asetup()
            # __aenter__ should handle failures gracefully
    except Exception as e:
        assert False, f"aset_client_info did not handle failure gracefully: {e}"


@pytest.mark.asyncio
async def test_from_conn_string_errors() -> None:
    """Test error conditions for from_conn_string."""
    # Test with neither URL nor client provided
    with pytest.raises(
        ValueError, match="Either redis_url or redis_client must be provided"
    ):
        async with AsyncRedisSaver.from_conn_string() as saver:
            await saver.asetup()

    # Test with empty URL - should fail
    with pytest.raises(ValueError, match="REDIS_URL"):
        async with AsyncRedisSaver.from_conn_string("") as saver:
            await saver.asetup()

    # Test with invalid connection URL
    with pytest.raises(RedisConnectionError):
        async with AsyncRedisSaver.from_conn_string(
            "redis://nonexistent:6379"
        ) as saver:
            await saver.asetup()

    # Test with non-functional client
    client = Redis.from_url("redis://nonexistent:6379")
    with pytest.raises(RedisConnectionError):
        async with AsyncRedisSaver.from_conn_string(redis_client=client) as saver:
            await saver.asetup()


@pytest.mark.asyncio
async def test_put_writes_json_structure_async(
    redis_url: str, test_data: Dict[str, Any]
) -> None:
    """Test that writes are properly stored in Redis JSON format."""
    async with AsyncRedisSaver.from_conn_string(redis_url) as saver:
        await saver.asetup()

        config = test_data["configs"][0]
        checkpoint = test_data["checkpoints"][0]
        metadata = test_data["metadata"][0]

        # First store a checkpoint to get proper config
        saved_config = await saver.aput(config, checkpoint, metadata, {})

        writes = [("channel1", "value1")]
        task_id = "task1"

        # Store write
        await saver.aput_writes(saved_config, writes, task_id)

        # Verify JSON structure directly
        thread_id = saved_config["configurable"]["thread_id"]
        checkpoint_ns = saved_config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = saved_config["configurable"]["checkpoint_id"]

        # Verify JSON structure directly
        write_key = saver._make_redis_checkpoint_writes_key(
            thread_id,
            checkpoint_ns,
            checkpoint_id,
            task_id,
            WRITES_IDX_MAP.get("channel1", 0),
        )

        # Get raw JSON
        json_data = await saver._redis.json().get(write_key)

        # Verify structure
        assert json_data["thread_id"] == saved_config["configurable"]["thread_id"]
        assert json_data["channel"] == "channel1"
        assert json_data["task_id"] == task_id


@pytest.mark.asyncio
async def test_search_writes_async(redis_url: str) -> None:
    """Test searching writes using Redis Search."""
    async with AsyncRedisSaver.from_conn_string(redis_url) as saver:
        await saver.asetup()

        # Set up test data with proper typing
        config: RunnableConfig = {
            "configurable": {"thread_id": "thread1", "checkpoint_ns": "ns1"}
        }
        checkpoint = empty_checkpoint()
        metadata: CheckpointMetadata = {"source": "test", "step": 1, "writes": {}}

        # Store checkpoint to get proper config
        saved_config = await saver.aput(config, checkpoint, metadata, {})

        # Add writes for multiple channels
        writes1 = [("channel1", "value1"), ("channel2", "value2")]
        await saver.aput_writes(saved_config, writes1, "task1")

        writes2 = [("channel1", "value3")]
        await saver.aput_writes(saved_config, writes2, "task2")

        # Search by channel
        query = "(@channel:{channel1})"
        results = await saver.checkpoint_writes_index.search(query)
        assert len(results.docs) == 2  # One document per channel1 writes

        doc1 = json.loads(results.docs[0].json)
        doc2 = json.loads(results.docs[1].json)

        assert doc1["channel"] == doc2["channel"] == "channel1"

        # Search by task
        query = "(@task_id:{task1})"
        results = await saver.checkpoint_writes_index.search(query)
        assert len(results.docs) == 2  # One document per channel1 writes

        doc1 = json.loads(results.docs[0].json)
        doc2 = json.loads(results.docs[1].json)

        # Search by thread/namespace
        query = "(@thread_id:{thread1} @checkpoint_ns:{ns1})"
        results = await saver.checkpoint_writes_index.search(query)
        assert len(results.docs) == 3  # Contains all three writes

        doc1 = json.loads(results.docs[0].json)
        doc2 = json.loads(results.docs[1].json)
        doc3 = json.loads(results.docs[2].json)

        # Blobs are now base64-encoded in Redis (checkpoint 3.0)
        assert base64.b64decode(doc1["blob"]).decode() == '"value1"'
        assert base64.b64decode(doc2["blob"]).decode() == '"value2"'
        assert base64.b64decode(doc3["blob"]).decode() == '"value3"'


@pytest.mark.asyncio
async def test_no_running_loop(redis_url: str, test_data: dict[str, Any]) -> None:
    """Test that sync operations raise error when called from async loop."""
    async with AsyncRedisSaver.from_conn_string(redis_url) as saver:
        await saver.asetup()
        saver.loop = asyncio.get_running_loop()  # Set the loop explicitly

        # Test get_tuple which has the explicit check
        with pytest.raises(asyncio.InvalidStateError):
            saver.get_tuple(test_data["configs"][0])

        # Other sync operations from background threads should work
        with ThreadPoolExecutor() as pool:
            future = pool.submit(
                saver.put,
                test_data["configs"][0],
                test_data["checkpoints"][0],
                test_data["metadata"][0],
                {},
            )
            result = await asyncio.wrap_future(future)
            assert result is not None


@pytest.mark.asyncio
async def test_large_batches(redis_url: str, test_data: dict[str, Any]) -> None:
    """Test handling large numbers of operations with thread pool."""
    async with AsyncRedisSaver.from_conn_string(redis_url) as saver:
        await saver.asetup()
        saver.loop = asyncio.get_running_loop()

        N = 1000
        M = 5

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = []
            for m in range(M):
                for i in range(N):
                    # Create config and cast to RunnableConfig type
                    test_config: RunnableConfig = {
                        "configurable": {
                            "thread_id": f"thread-{m}-{i}",
                            "checkpoint_ns": "",
                            "checkpoint_id": f"checkpoint-{i}",
                        }
                    }
                    futures.append(
                        executor.submit(
                            saver.put,
                            test_config,
                            test_data["checkpoints"][0],
                            test_data["metadata"][0],
                            {},
                        )
                    )

            results = await asyncio.gather(
                *(asyncio.wrap_future(future) for future in futures)
            )
            assert len(results) == M * N


@asynccontextmanager
async def _blocking_pool_saver(
    redis_url: str, *, max_connections: int, timeout: float
) -> AsyncIterator[tuple[AsyncRedisSaver, BlockingConnectionPool]]:
    pool = BlockingConnectionPool.from_url(
        redis_url, max_connections=max_connections, timeout=timeout
    )
    client = Redis(connection_pool=pool)

    try:
        async with AsyncRedisSaver.from_conn_string(redis_client=client) as saver:
            yield saver, pool
    finally:
        await client.aclose()
        await pool.disconnect()


@pytest.mark.asyncio
async def test_large_batches_async(redis_url: str, test_data: dict[str, Any]) -> None:
    """Test handling large numbers of async operations."""
    async with _blocking_pool_saver(redis_url, max_connections=10, timeout=30) as (
        saver,
        _,
    ):
        await saver.asetup()

        N = 1000
        M = 2

        # Store configs and their responses
        stored_configs = []
        coros = []

        for m in range(M):
            for i in range(N):
                test_config: RunnableConfig = {
                    "configurable": {
                        "thread_id": f"thread-{m}-{i}",
                        "checkpoint_ns": "",
                        "checkpoint_id": f"checkpoint-{i}",
                    }
                }
                stored_configs.append(test_config)
                coros.append(
                    saver.aput(
                        test_config,
                        test_data["checkpoints"][0],
                        test_data["metadata"][0],
                        {},
                    )
                )

        put_tasks = [asyncio.create_task(coro) for coro in coros]
        try:
            put_results = await asyncio.gather(*put_tasks)
        finally:
            for task in put_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*put_tasks, return_exceptions=True)

        assert len(put_results) == M * N

        # Verify we can retrieve using the configs returned from put
        verify_tasks = [
            asyncio.create_task(saver.aget_tuple(result_config))
            for result_config in put_results
        ]
        try:
            verify_results = await asyncio.gather(*verify_tasks)
        finally:
            for task in verify_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*verify_tasks, return_exceptions=True)

        assert len(verify_results) == M * N
        assert all(r is not None for r in verify_results)


@pytest.mark.asyncio
async def test_blocking_pool_applies_backpressure(
    redis_url: str, test_data: dict[str, Any]
) -> None:
    """An async checkpoint write waits until a pooled connection is available."""
    async with _blocking_pool_saver(redis_url, max_connections=1, timeout=1) as (
        saver,
        pool,
    ):
        connection = await pool.get_connection(command_name="SET")
        put_task = asyncio.create_task(
            saver.aput(
                test_data["configs"][0],
                test_data["checkpoints"][0],
                test_data["metadata"][0],
                {},
            )
        )

        try:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(put_task), timeout=0.1)
        finally:
            await pool.release(connection)

        result = await asyncio.wait_for(put_task, timeout=2)
        assert result["configurable"]["thread_id"] == "thread-1"


@pytest.mark.asyncio
async def test_blocking_pool_timeout_surfaces_redisvl_error(
    redis_url: str, test_data: dict[str, Any]
) -> None:
    """A pool timeout preserves the underlying redis-py connection error."""
    async with _blocking_pool_saver(redis_url, max_connections=1, timeout=0.1) as (
        saver,
        pool,
    ):
        connection = await pool.get_connection(command_name="SET")

        try:
            with pytest.raises(RedisVLError) as exc_info:
                await saver.aput(
                    test_data["configs"][0],
                    test_data["checkpoints"][0],
                    test_data["metadata"][0],
                    {},
                )
        finally:
            await pool.release(connection)

        assert isinstance(exc_info.value.__cause__, RedisConnectionError)

        result = await saver.aput(
            test_data["configs"][0],
            test_data["checkpoints"][0],
            test_data["metadata"][0],
            {},
        )
        assert result["configurable"]["thread_id"] == "thread-1"


@tool
def get_weather(city: Literal["nyc", "sf"]) -> str:
    """Use this to get weather information."""
    if city == "nyc":
        return "It might be cloudy in nyc"
    elif city == "sf":
        return "It's always sunny in sf"
    else:
        raise AssertionError("Unknown city")


@pytest.fixture
def tools() -> List[BaseTool]:
    return [get_weather]


@pytest.fixture
def mock_llm() -> Any:
    """Create a mock LLM for testing without requiring API keys."""
    from unittest.mock import MagicMock

    # Create a mock that can be used in place of a real LLM
    mock = MagicMock()
    mock.ainvoke.return_value = "This is a mock response from the LLM"
    return mock


@pytest.fixture
def mock_agent() -> Any:
    """Create a mock agent that creates checkpoints without requiring a real LLM."""
    from unittest.mock import MagicMock

    # Create a mock agent that returns a dummy response
    mock = MagicMock()

    # Set the ainvoke method to also create a fake chat session
    async def mock_ainvoke(messages, config):
        # Return a dummy response that mimics a chat conversation
        return {
            "messages": [
                (
                    "human",
                    messages.get("messages", [("human", "default message")])[0][1],
                ),
                ("ai", "I'll help you with that"),
                ("tool", "get_weather"),
                ("ai", "The weather looks good"),
            ]
        }

    mock.ainvoke = mock_ainvoke
    return mock


@pytest.mark.asyncio
async def test_async_redis_checkpointer(
    redis_url: str, tools: List[BaseTool], mock_agent: Any
) -> None:
    """Test AsyncRedisSaver checkpoint functionality using a mock agent."""
    async with AsyncRedisSaver.from_conn_string(redis_url) as checkpointer:
        await checkpointer.asetup()

        # Use the mock agent instead of creating a real one
        graph = mock_agent

        # Use a unique thread_id
        thread_id = f"test-{uuid4()}"

        # Test initial query
        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": "",
                "checkpoint_id": "",
            }
        }

        # Create a checkpoint manually to simulate what would happen during agent execution
        checkpoint = {
            "id": str(uuid4()),
            "ts": str(int(time.time())),
            "v": 1,
            "channel_values": {
                "messages": [
                    ("human", "what's the weather in sf?"),
                    ("ai", "I'll check the weather for you"),
                    ("tool", "get_weather(city='sf')"),
                    ("ai", "It's always sunny in sf"),
                ]
            },
            "channel_versions": {"messages": "1"},
            "versions_seen": {},
            "pending_sends": [],
        }

        # Store the checkpoint
        next_config = await checkpointer.aput(
            config, checkpoint, {"source": "test", "step": 1}, {"messages": "1"}
        )

        # Verify next_config has the right structure
        assert "configurable" in next_config
        assert "thread_id" in next_config["configurable"]

        # Test checkpoint retrieval
        latest = await checkpointer.aget(config)

        assert latest is not None
        assert all(
            k in latest
            for k in [
                "v",
                "ts",
                "id",
                "channel_values",
                "channel_versions",
                "versions_seen",
            ]
        )
        assert "messages" in latest["channel_values"]
        assert isinstance(latest["channel_values"]["messages"], list)

        # Test checkpoint tuple
        tuple_result = await checkpointer.aget_tuple(config)
        assert tuple_result is not None
        assert tuple_result.checkpoint["id"] == latest["id"]

        # Test listing checkpoints
        checkpoints = [c async for c in checkpointer.alist(config)]
        assert len(checkpoints) > 0
        assert checkpoints[-1].checkpoint["id"] == latest["id"]


@pytest.mark.asyncio
async def test_root_graph_checkpoint(
    redis_url: str, tools: List[BaseTool], mock_agent: Any
) -> None:
    """
    A regression test for a bug where queries for checkpoints from the
    root graph were failing to find valid checkpoints. When called from
    a root graph, the `checkpoint_id` and `checkpoint_ns` keys are not
    in the config object.
    """
    async with AsyncRedisSaver.from_conn_string(redis_url) as checkpointer:
        await checkpointer.asetup()

        # Use a unique thread_id
        thread_id = f"root-graph-{uuid4()}"

        # Create a config with checkpoint_id and checkpoint_ns
        # For a root graph test, we need to add an empty checkpoint_ns
        # since that's how real root graphs work
        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": "",  # Empty string is valid
            }
        }

        # Create a checkpoint manually to simulate what would happen during agent execution
        checkpoint = {
            "id": str(uuid4()),
            "ts": str(int(time.time())),
            "v": 1,
            "channel_values": {
                "messages": [
                    ("human", "what's the weather in sf?"),
                    ("ai", "I'll check the weather for you"),
                    ("tool", "get_weather(city='sf')"),
                    ("ai", "It's always sunny in sf"),
                ]
            },
            "channel_versions": {"messages": "1"},
            "versions_seen": {},
            "pending_sends": [],
        }

        # Store the checkpoint
        next_config = await checkpointer.aput(
            config, checkpoint, {"source": "test", "step": 1}, {"messages": "1"}
        )

        # Verify the checkpoint was stored
        assert next_config is not None

        # Test retrieving the checkpoint with a root graph config
        # that doesn't have checkpoint_id or checkpoint_ns
        latest = await checkpointer.aget(config)

        # This is the key test - verify we can retrieve checkpoints
        # when called from a root graph configuration
        assert latest is not None
        assert all(
            k in latest
            for k in [
                "v",
                "ts",
                "id",
                "channel_values",
                "channel_versions",
                "versions_seen",
            ]
        )
        assert "messages" in latest["channel_values"]
        assert (
            len(latest["channel_values"]["messages"]) == 4
        )  # Initial + LLM + Tool + Final

        # Test checkpoint tuple
        tuple_result = await checkpointer.aget_tuple(config)
        assert tuple_result is not None
        assert tuple_result.checkpoint == latest

        # Test listing checkpoints
        checkpoints = [c async for c in checkpointer.alist(config)]
        assert len(checkpoints) > 0
        assert checkpoints[-1].checkpoint["id"] == latest["id"]


# --- Issue #179: AsyncRedisSaver construction outside async context ---


def test_async_redis_saver_construction_outside_event_loop(redis_url: str) -> None:
    """AsyncRedisSaver should be constructable outside an async context (Issue #179).

    Previously, AsyncRedisSaver.__init__ called asyncio.get_running_loop() which
    raised RuntimeError when no event loop was running.
    """
    # This must not raise RuntimeError even when there is no running event loop
    saver = AsyncRedisSaver(redis_url)
    assert saver is not None
    # Loop should be None until asetup() is called
    assert saver.loop is None


def test_async_redis_saver_construction_with_client_outside_event_loop(
    redis_url: str,
) -> None:
    """AsyncRedisSaver should accept a pre-built client without a running loop (Issue #179).

    The typical use-case from the issue: constructing the saver synchronously,
    then setting up (and using it) later inside an async lifespan handler.
    """
    from redis.asyncio import Redis as AsyncRedis

    client = AsyncRedis.from_url(redis_url)
    try:
        saver = AsyncRedisSaver(redis_client=client)
        assert saver is not None
        assert saver.loop is None
    finally:
        asyncio.run(client.aclose())


@pytest.mark.asyncio
async def test_async_redis_saver_loop_captured_in_asetup(redis_url: str) -> None:
    """asetup() must capture the running event loop so sync wrappers work (Issue #179)."""
    saver = AsyncRedisSaver(redis_url)
    assert saver.loop is None  # not yet set

    await saver.asetup()

    # After asetup the loop attribute must point to the current running loop
    assert saver.loop is not None
    assert saver.loop is asyncio.get_running_loop()

    await saver._redis.aclose()


@pytest.mark.asyncio
async def test_async_redis_saver_context_manager_after_sync_construction(
    redis_url: str,
) -> None:
    """Saver built before entering the async context manager must still work."""
    # Construct before entering `async with`; in this async test a loop is already
    # running, but this still verifies the saver is usable end-to-end once setup
    # happens on context-manager entry.
    saver = AsyncRedisSaver(redis_url)

    async with saver:
        # After entering the context the loop must be set
        assert saver.loop is asyncio.get_running_loop()

        # Basic functional smoke test
        config: RunnableConfig = {
            "configurable": {"thread_id": "issue-179-test", "checkpoint_ns": ""}
        }
        chk: Checkpoint = empty_checkpoint()
        meta: CheckpointMetadata = {"source": "input", "step": 0, "writes": {}}
        await saver.aput(config, chk, meta, {})
        result = await saver.aget_tuple(config)
        assert result is not None


# alist() past the FT.SEARCH limit (#260); setup shared in list_history_utils


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_alist_returns_every_checkpoint_of_a_long_thread(
    redis_url: str, protocol: int
) -> None:
    client = Redis.from_url(redis_url, protocol=protocol)
    try:
        saver = AsyncRedisSaver(redis_client=client)
        await saver.asetup()
        thread_id = f"long-{uuid4()}"
        written = await awrite_history(saver, thread_id)
        thread = thread_config(thread_id)

        assert_history([t async for t in saver.alist(thread)], written)
        assert len([t async for t in saver.alist(None, filter={"source": "loop"})]) == (
            COUNT
        )
        # A limit above the server's FT.SEARCH maximum doesn't raise
        assert ids([t async for t in saver.alist(thread, limit=COUNT - 20)]) == (
            written[:19:-1]
        )
        # A small limit stays on the single FT.SEARCH
        assert ids([t async for t in saver.alist(thread, limit=5)]) == written[:-6:-1]
    finally:
        await client.aclose()


async def test_alist_deletes_its_cursor_when_a_read_fails(
    redis_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    short_cursor_reads(monkeypatch)
    async with AsyncRedisSaver.from_conn_string(redis_url) as saver:
        thread_id = f"long-{uuid4()}"
        written = await awrite_history(saver, thread_id, SHORT_COUNT)
        index = saver.checkpoints_index
        before = open_cursors(redis_url, index.name)

        aggregate = index.aggregate
        reads: List[Any] = []

        async def fail_the_second_cursor_read(
            query: Any, *args: Any, **kwargs: Any
        ) -> Any:
            reads.append(query)
            if len(reads) == 3:
                raise RedisConnectionError("connection lost while reading the cursor")
            return await aggregate(query, *args, **kwargs)

        monkeypatch.setattr(index, "aggregate", fail_the_second_cursor_read)
        with pytest.raises(RedisConnectionError, match="while reading the cursor"):
            [t async for t in saver.alist(thread_config(thread_id))]
        assert len(reads) == 3  # the aggregate and two cursor reads ran
        assert open_cursors(redis_url, index.name) == before

        monkeypatch.setattr(index, "aggregate", aggregate)
        listed = [t async for t in saver.alist(thread_config(thread_id))]
        assert ids(listed) == written[::-1]


async def test_alist_deletes_its_cursor_when_cancelled(
    redis_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    short_cursor_reads(monkeypatch)
    async with AsyncRedisSaver.from_conn_string(redis_url) as saver:
        thread_id = f"long-{uuid4()}"
        written = await awrite_history(saver, thread_id, SHORT_COUNT)
        index = saver.checkpoints_index
        before = open_cursors(redis_url, index.name)

        aggregate = index.aggregate
        reads: List[Any] = []
        reading = asyncio.Event()

        async def hang_on_the_first_cursor_read(
            query: Any, *args: Any, **kwargs: Any
        ) -> Any:
            reads.append(query)
            if len(reads) == 2:
                reading.set()
                await asyncio.sleep(60)
            return await aggregate(query, *args, **kwargs)

        monkeypatch.setattr(index, "aggregate", hang_on_the_first_cursor_read)

        async def list_thread() -> List[Any]:
            return [t async for t in saver.alist(thread_config(thread_id))]

        task = asyncio.create_task(list_thread())
        await asyncio.wait_for(reading.wait(), timeout=10)
        # The aggregate allocated a cursor that the hanging read would continue
        assert open_cursors(redis_url, index.name) == before + 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert open_cursors(redis_url, index.name) == before

        monkeypatch.setattr(index, "aggregate", aggregate)
        listed = [t async for t in saver.alist(thread_config(thread_id))]
        assert ids(listed) == written[::-1]
