"""Cluster-mode behavior and real-cluster namespace cursor regressions."""

import time
from contextlib import AsyncExitStack, ExitStack
from datetime import datetime, timezone
from typing import Any
from unittest.mock import DEFAULT, MagicMock, patch
from uuid import uuid4

import pytest
from langgraph.store.base import GetOp, ListNamespacesOp, PutOp, SearchOp
from redis import Redis
from redis.asyncio.cluster import RedisCluster as AsyncRedisCluster
from redis.cluster import RedisCluster as SyncRedisCluster
from redis.crc import key_slot
from redis.exceptions import RedisClusterException, ResponseError
from testcontainers.core.network import Network
from testcontainers.redis import RedisContainer
from ulid import ULID

from langgraph.checkpoint.redis import RedisSaver
from langgraph.store.redis import AsyncRedisStore, RedisStore
from langgraph.store.redis.base import (
    REDIS_KEY_SEPARATOR,
    STORE_PREFIX,
    STORE_VECTOR_PREFIX,
)


# Override session-scoped redis_container fixture to prevent Docker operations and provide dummy host/port
class DummyCompose:
    def get_service_host_and_port(self, service, port):
        # Return localhost and default port for dummy usage
        return ("localhost", port)


@pytest.fixture(scope="session", autouse=True)
def redis_container():
    """Override redis_container to use DummyCompose instead of real DockerCompose."""
    yield DummyCompose()


@pytest.fixture
def redis_url():
    """These tests use mock clients, so no Redis server is needed."""
    return "redis://localhost:6379"


@pytest.fixture(autouse=True)
def clear_redis():
    """Override the conftest flush: there is no Redis server to clear."""


# Synchronous Mock Redis Clients
class BaseMockRedis:
    def __init__(self, *args, **kwargs):
        # Do not call super().__init__ to avoid real connection
        self.pipeline_calls = []
        self.expire_calls = []
        self.delete_calls = []
        self.ttl_calls = []
        self.cluster_info_calls = 0

        # Pipeline mock
        self._pipeline = MagicMock()
        self._pipeline.expire = MagicMock(return_value=self._pipeline)
        self._pipeline.delete = MagicMock(return_value=self._pipeline)
        self._pipeline.json = MagicMock(
            return_value=MagicMock(get=MagicMock(return_value=None))
        )
        self._pipeline.execute = MagicMock(return_value=[])

    def pipeline(self, transaction=True):
        self.pipeline_calls.append({"transaction": transaction})
        return self._pipeline

    def expire(self, key, ttl):
        self.expire_calls.append({"key": key, "ttl": ttl})
        return True

    def connection_pool(self):
        return MagicMock()

    def delete(self, *keys):
        for key in keys:
            self.delete_calls.append({"key": key})
        return len(keys)

    def ttl(self, key):
        self.ttl_calls.append({"key": key})
        return 3600

    def json(self):
        json_mock = MagicMock()
        json_mock.get = MagicMock(
            return_value={
                "key": "test",
                "value": {"data": "test"},
                "created_at": int(datetime.now(timezone.utc).timestamp() * 1_000_000),
                "updated_at": int(datetime.now(timezone.utc).timestamp() * 1_000_000),
            }
        )
        return json_mock

    def cluster(self, subcmd: str, *args, **kwargs):
        self.cluster_info_calls += 1
        from redis.exceptions import ResponseError

        if subcmd.lower() == "info":
            raise ResponseError("ERR This instance has cluster support disabled")
        return {}

    def client_setinfo(self, key, value):
        """Mock client_setinfo for testing."""
        return "OK"

    def echo(self, message):
        """Mock echo for testing."""
        return message


class MockRedis(BaseMockRedis, Redis):
    pass


class MockRedisCluster(BaseMockRedis, SyncRedisCluster):
    def __init__(self, *args, **kwargs):
        # Do not call super().__init__ from SyncRedisCluster
        BaseMockRedis.__init__(self)

    def cluster(self, subcmd: str, *args, **kwargs):
        self.cluster_info_calls += 1
        if subcmd.lower() == "info":
            return {"cluster_state": "ok"}
        return {}


@pytest.fixture(params=[False, True])
def store(request):
    """Parameterized fixture for RedisStore with regular or cluster client."""
    is_cluster = request.param
    client = MockRedisCluster() if is_cluster else MockRedis()

    # Basic IndexConfig, embeddings won't be used in these tests
    index_config = {
        "embed": MagicMock(),
        "dims": 128,
        "distance_type": "cosine",
        "fields": ["content"],
    }

    store = RedisStore(conn=client, index=index_config)  # type: ignore

    # Mock the search indices
    store.store_index = MagicMock()
    store.store_index.create = MagicMock()
    store.store_index.exists = MagicMock(return_value=False)  # setup() creates it
    store.store_index.info = MagicMock(return_value={"indexing": 0})
    store.store_index.search = MagicMock(return_value=MagicMock(docs=[], total=0))
    store.store_index.load = MagicMock()

    store.vector_index = MagicMock()
    store.vector_index.create = MagicMock()
    store.vector_index.exists = MagicMock(return_value=False)
    store.vector_index.info = MagicMock(return_value={"indexing": 0})
    store.vector_index.search = MagicMock(return_value=MagicMock(docs=[], total=0))
    store.vector_index.query = MagicMock(return_value=[])
    store.vector_index.load = MagicMock()

    # Adding the sort field needs a real search index; that is tested against
    # Redis in test_store_reads_past_ten_results.py. Here the index has it.
    store._backfill_namespace_tags = MagicMock()  # type: ignore[method-assign]
    store._ensure_sort_field = MagicMock()  # type: ignore[method-assign]
    store._has_sort_field = True
    store.setup()
    return store


def test_cluster_detection(store):
    """Test that store.cluster_mode is set correctly."""
    is_client_cluster = isinstance(store._redis, SyncRedisCluster)
    assert store.cluster_mode == is_client_cluster


def test_apply_ttl_to_keys_behavior(store):
    """Test _apply_ttl_to_keys behavior for cluster vs. non-cluster."""
    client = store._redis
    client.expire_calls.clear()
    client.pipeline_calls.clear()

    main_key = "main:key"
    related_keys = ["related:key1", "related:key2"]
    ttl_minutes = 10.0

    store._apply_ttl_to_keys(main_key, related_keys, ttl_minutes)

    if store.cluster_mode:
        assert len(client.expire_calls) == 3
        assert {"key": main_key, "ttl": int(ttl_minutes * 60)} in client.expire_calls
        assert {
            "key": related_keys[0],
            "ttl": int(ttl_minutes * 60),
        } in client.expire_calls
        assert {
            "key": related_keys[1],
            "ttl": int(ttl_minutes * 60),
        } in client.expire_calls
        client._pipeline.expire.assert_not_called()
    else:
        assert len(client.pipeline_calls) > 0
        assert client.pipeline_calls[0]["transaction"] is True
        client._pipeline.expire.assert_any_call(main_key, int(ttl_minutes * 60))
        client._pipeline.expire.assert_any_call(related_keys[0], int(ttl_minutes * 60))
        client._pipeline.expire.assert_any_call(related_keys[1], int(ttl_minutes * 60))
        assert len(client.expire_calls) == 0


def test_batch_get_ops_ttl_refresh(store):
    """Test TTL refresh in _batch_get_ops."""
    client = store._redis
    client.expire_calls.clear()
    client.pipeline_calls.clear()
    client.ttl_calls.clear()

    op_idx = 0
    doc_id = str(ULID())
    store_doc_id = f"{STORE_PREFIX}{REDIS_KEY_SEPARATOR}{doc_id}"

    # Mock store_index.search to return a document
    mock_doc_data = {
        "key": "test_key",
        "prefix": "test_ns",
        "value": {"data": "content"},
        "id": store_doc_id,
        "created_at": int(datetime.now(timezone.utc).timestamp() * 1_000_000),
        "updated_at": int(datetime.now(timezone.utc).timestamp() * 1_000_000),
    }
    # The get's query result: the document's JSON with its id
    store.store_index.query = MagicMock(return_value=[dict(mock_doc_data)])

    # Mock client.ttl to control TTL refresh logic
    client.ttl_calls.clear()
    client.ttl = lambda key: 3600

    store.ttl_config = {"default_ttl": 5.0}
    get_ops = [
        (op_idx, GetOp(namespace=("test_ns",), key="test_key", refresh_ttl=True))
    ]
    results = [None]

    store._batch_get_ops(get_ops, results)

    if store.cluster_mode:
        assert {
            "key": store_doc_id,
            "ttl": int(store.ttl_config["default_ttl"] * 60),
        } in client.expire_calls
    else:
        assert len(client.pipeline_calls) > 0
        client._pipeline.expire.assert_any_call(
            store_doc_id, int(store.ttl_config["default_ttl"] * 60)
        )
        assert len(client.expire_calls) == 0


def test_batch_put_ops_pre_delete_behavior(store):
    """Test pre-delete behavior in _batch_put_ops."""
    client = store._redis
    client.delete_calls.clear()
    client.pipeline_calls.clear()

    doc_id_to_delete = f"{STORE_PREFIX}{REDIS_KEY_SEPARATOR}{str(ULID())}"
    vector_doc_id_to_delete = f"{STORE_VECTOR_PREFIX}{REDIS_KEY_SEPARATOR}{str(ULID())}"

    # Mock store_index.search to return a document that needs to be deleted
    mock_store_doc = MagicMock(id=doc_id_to_delete, prefix="test_ns")
    store.store_index.search = MagicMock(
        return_value=MagicMock(docs=[mock_store_doc], total=1)
    )

    # Mock vector_index.search if index_config is present
    if store.index_config:
        mock_vector_doc = MagicMock(id=vector_doc_id_to_delete, prefix="test_ns")
        store.vector_index.search = MagicMock(
            return_value=MagicMock(docs=[mock_vector_doc], total=1)
        )
    else:
        store.vector_index.search = MagicMock(return_value=MagicMock(docs=[], total=0))

    put_ops = [
        (0, PutOp(namespace=("test_ns",), key="test_key", value={"data": "new_val"}))
    ]
    store._batch_put_ops(put_ops)

    if store.cluster_mode:
        assert {"key": doc_id_to_delete} in client.delete_calls
        if store.index_config:
            assert {"key": vector_doc_id_to_delete} in client.delete_calls
        client._pipeline.delete.assert_not_called()
    else:
        assert len(client.pipeline_calls) > 0
        client._pipeline.delete.assert_any_call(doc_id_to_delete)
        if store.index_config:
            client._pipeline.delete.assert_any_call(vector_doc_id_to_delete)
        assert len(client.delete_calls) == 0


def test_batch_search_ops_vector_fetch_behavior(store):
    """Test fetching store docs after vector search in _batch_search_ops."""
    client = store._redis
    client.pipeline_calls.clear()

    if not store.index_config:
        pytest.skip("Skipping vector search test as index_config is not set up for it.")

    store.embeddings = MagicMock()
    store.embeddings.embed_documents = MagicMock(return_value=[[0.1, 0.2]])

    mock_vector_doc_id = str(ULID())
    mock_vector_result_doc = MagicMock()
    mock_vector_result_doc.id = (
        f"{STORE_VECTOR_PREFIX}{REDIS_KEY_SEPARATOR}{mock_vector_doc_id}"
    )
    mock_vector_result_doc.vector_distance = 0.5
    mock_vector_result_doc.prefix = "test_ns"
    mock_vector_result_doc.key = "test_key"
    store.vector_index.query = MagicMock(return_value=[mock_vector_result_doc])

    expected_store_key = f"{STORE_PREFIX}{REDIS_KEY_SEPARATOR}{mock_vector_doc_id}"
    mock_store_data_search = {
        "prefix": "test_ns",
        "key": "test_key",
        "value": {"content": "data"},
        "created_at": int(datetime.now(timezone.utc).timestamp() * 1_000_000),
        "updated_at": int(datetime.now(timezone.utc).timestamp() * 1_000_000),
    }

    mock_json = MagicMock(get=MagicMock(return_value=mock_store_data_search))

    if store.cluster_mode:
        client.json = lambda: mock_json
    else:
        client._pipeline.json.return_value.get.return_value = mock_store_data_search
        client._pipeline.execute.return_value = [mock_store_data_search]

    search_ops = [
        (
            0,
            SearchOp(
                namespace_prefix=("test_ns",), query="some query", limit=1, filter={}
            ),
        )
    ]
    results = [None]

    store._batch_search_ops(search_ops, results)

    if store.cluster_mode:
        assert mock_json.get.call_count == 1
        mock_json.get.assert_called_with(expected_store_key)
        client._pipeline.json.return_value.get.assert_not_called()
    else:
        assert len(client.pipeline_calls) > 0
        client._pipeline.json.return_value.get.assert_called_once_with(
            expected_store_key
        )
        assert not client.json().get.called


def test_batch_list_namespaces_ops_behavior(store):
    """Test listing namespaces in _batch_list_namespaces_ops."""
    prefixes = [
        "test.documents.public",
        "test.documents.private",
        "test.images.public",
        "prod.documents.public",
    ]
    # paginate() output, split over two pages
    pages = [
        [{"id": f"store:{i}", "prefix": p} for i, p in enumerate(prefixes[:3])],
        [{"id": "store:3", "prefix": prefixes[3]}],
    ]
    store.store_index.paginate = MagicMock(return_value=pages)

    list_ops = [
        (
            0,
            ListNamespacesOp(match_conditions=None, max_depth=None, limit=10, offset=0),
        ),
        (1, ListNamespacesOp(match_conditions=None, max_depth=2, limit=10, offset=0)),
    ]
    results: list[Any] = [None, None]
    store._batch_list_namespaces_ops(list_ops, results)

    # Verify results for full depth
    assert len(results[0]) == 4
    assert ("test", "documents", "public") in results[0]
    assert ("test", "documents", "private") in results[0]
    assert ("test", "images", "public") in results[0]
    assert ("prod", "documents", "public") in results[0]

    # Verify results for depth 2
    assert len(results[1]) == 3
    assert all(len(ns) <= 2 for ns in results[1])
    assert ("test", "documents") in results[1]
    assert ("test", "images") in results[1]
    assert ("prod", "documents") in results[1]


@pytest.fixture(params=[False, True])
def checkpoint_saver(request):
    """Parameterized fixture for RedisSaver with regular or cluster client."""
    is_cluster = request.param
    client = MockRedisCluster() if is_cluster else MockRedis()

    saver = RedisSaver(redis_client=client)

    # Mock the search indices
    saver.checkpoints_index = MagicMock()
    saver.checkpoints_index.create = MagicMock()
    saver.checkpoints_index.search = MagicMock(return_value=MagicMock(docs=[]))
    saver.checkpoints_index.load = MagicMock()

    saver.checkpoint_writes_index = MagicMock()
    saver.checkpoint_writes_index.create = MagicMock()
    saver.checkpoint_writes_index.search = MagicMock(return_value=MagicMock(docs=[]))
    saver.checkpoint_writes_index.load = MagicMock()

    saver.setup()
    return saver


def test_checkpoint_saver_cluster_detection(checkpoint_saver):
    """Test that checkpoint saver cluster_mode is set correctly."""
    is_client_cluster = isinstance(checkpoint_saver._redis, SyncRedisCluster)
    assert checkpoint_saver.cluster_mode == is_client_cluster


def test_checkpoint_saver_ttl_behavior(checkpoint_saver):
    """Test TTL behavior for checkpoint saver in cluster vs. non-cluster mode."""
    client = checkpoint_saver._redis
    client.expire_calls.clear()
    client.pipeline_calls.clear()

    # Set up TTL config
    checkpoint_saver.ttl_config = {"default_ttl": 5.0}

    main_key = "checkpoint:test:key"
    blob_keys = ["blob:key1", "blob:key2"]

    checkpoint_saver._apply_ttl_to_keys(main_key, blob_keys)

    # Both cluster and non-cluster mode now use individual expire calls
    # (no pipeline) to avoid EXPIRE failures on Redis Enterprise proxy
    assert len(client.expire_calls) == 3
    assert {
        "key": main_key,
        "ttl": 300,
    } in client.expire_calls  # 5 minutes = 300 seconds
    assert {"key": "blob:key1", "ttl": 300} in client.expire_calls
    assert {"key": "blob:key2", "ttl": 300} in client.expire_calls
    # Pipeline should not be used for TTL operations
    assert len(client.pipeline_calls) == 0


def test_checkpoint_saver_delete_thread_behavior(checkpoint_saver):
    """Test delete_thread behavior for checkpoint saver in cluster vs. non-cluster mode."""
    client = checkpoint_saver._redis
    client.delete_calls.clear()
    client.pipeline_calls.clear()

    # Mock search results to simulate existing data
    mock_checkpoint_doc = MagicMock()
    mock_checkpoint_doc.checkpoint_ns = "test_ns"
    mock_checkpoint_doc.checkpoint_id = "test_checkpoint"

    mock_write_doc = MagicMock()
    mock_write_doc.checkpoint_ns = "test_ns"
    mock_write_doc.checkpoint_id = "test_checkpoint"
    mock_write_doc.task_id = "test_task"
    mock_write_doc.idx = 0

    checkpoint_saver.checkpoints_index.search.return_value = MagicMock(
        docs=[mock_checkpoint_doc]
    )
    checkpoint_saver.checkpoint_writes_index.search.return_value = MagicMock(
        docs=[mock_write_doc]
    )

    checkpoint_saver.delete_thread("test_thread")

    if checkpoint_saver.cluster_mode:
        # In cluster mode, delete operations should be called directly
        assert len(client.delete_calls) > 0
        # Pipeline should not be used for deletions
        assert not any(call.get("transaction") for call in client.pipeline_calls)
    else:
        # In non-cluster mode, pipeline should be used for deletions
        assert len(client.pipeline_calls) > 0
        client._pipeline.delete.assert_called()
        # Direct delete calls should not be made
        assert len(client.delete_calls) == 0


@pytest.fixture(scope="module")
def cursor_cluster():
    """Three primaries, with only client ports published outside their network."""
    with ExitStack() as stack:
        network = stack.enter_context(Network())
        clients, addresses, remap = [], [], {}
        for _ in range(3):
            container = stack.enter_context(
                RedisContainer("redis:8")
                .with_network(network)
                .with_command(
                    "redis-server --cluster-enabled yes "
                    "--cluster-bus-port-protected-mode no "
                    "--cluster-config-file nodes.conf --cluster-node-timeout 5000 "
                    '--appendonly no --save "" --bind 0.0.0.0 --protected-mode no'
                )
            )
            client = stack.enter_context(
                container.get_client(socket_connect_timeout=1, socket_timeout=5)
            )
            ip = container.get_wrapped_container().attrs["NetworkSettings"]["Networks"][
                network.name
            ]["IPAddress"]
            clients.append(client)
            addresses.append(ip)
            remap[(ip, 6379)] = (
                container.get_container_host_ip(),
                int(container.get_exposed_port(6379)),
            )
        for ip in addresses[1:]:
            clients[0].execute_command("CLUSTER", "MEET", ip, 6379)
        for i, client in enumerate(clients):
            client.execute_command(
                "CLUSTER", "ADDSLOTS", *range(i * 16384 // 3, (i + 1) * 16384 // 3)
            )
        deadline = time.monotonic() + 30
        while any(c.cluster("INFO")["cluster_state"] != "ok" for c in clients):
            if time.monotonic() >= deadline:
                pytest.fail("Disposable Redis cluster did not become ready")
            time.sleep(0.1)
        yield clients[0], lambda address: remap.get(tuple(address), tuple(address))


@pytest.fixture(
    params=[(False, 2), (True, 2), (False, 3), (True, 3)],
    ids=["sync-resp2", "async-resp2", "sync-resp3", "async-resp3"],
)
async def cluster_namespace_store(cursor_cluster, request):
    seed_client, remap = cursor_cluster
    use_async, protocol = request.param
    # A node-local Search index isolates client routing from distributed Search.
    # Every item key belongs to the default primary's slot range.
    tag = next(str(i) for i in range(1000) if key_slot(str(i).encode()) < 16384 // 3)
    prefix = f"cursor_{uuid4().hex}:{{{tag}}}"
    writer = RedisStore(seed_client, store_prefix=prefix)
    writer.setup()
    connection = seed_client.connection_pool.connection_kwargs
    options = dict(
        host=connection["host"],
        port=connection["port"],
        address_remap=remap,
        protocol=protocol,
        dynamic_startup_nodes=False,
    )
    async with AsyncExitStack() as stack:
        if use_async:
            client = await stack.enter_async_context(AsyncRedisCluster(**options))
            reader = await stack.enter_async_context(
                AsyncRedisStore(redis_client=client, store_prefix=prefix)
            )
        else:
            client = stack.enter_context(SyncRedisCluster(**options))
            reader = RedisStore(client, store_prefix=prefix)
        client.set_default_node(
            client.get_node(host=connection["host"], port=connection["port"])
        )
        if protocol == 3:
            # RedisVL 0.31 cannot parse cluster RESP3 FT.INFO. The RESP2
            # bootstrap validated the real index; exercise cursor replies here.
            reader._namespace_schema_ready = writer._namespace_schema_ready
            reader._has_sort_field = writer._has_sort_field
        try:
            yield reader, writer
        finally:
            seed_client.execute_command("FT.DROPINDEX", prefix, "DD")


@pytest.mark.parametrize("count", [1000, 1001])
async def test_namespace_cursors_stay_on_the_originating_cluster_node(
    cluster_namespace_store, count, monkeypatch
):
    reader, writer = cluster_namespace_store
    wanted = [("carol", label, "docs") for label in ("aa", "bb", "cc")]
    writer.batch(
        [
            PutOp(("carol", "noise", "other"), f"peer{i}", {"v": i})
            for i in range(count - 3)
        ]
        + [PutOp(ns, "wanted", {"v": "wanted"}) for ns in wanted]
    )
    client = reader._redis
    origin = client.get_default_node()
    other = next(node for node in client.get_nodes() if node.name != origin.name)
    select_node = reader._namespace_cursor_node

    def select_then_change_default():
        node = select_node()
        client.set_default_node(other)
        return node

    monkeypatch.setattr(reader, "_namespace_cursor_node", select_then_change_default)
    assert await reader.alist_namespaces(suffix=("docs",)) == wanted


@pytest.mark.parametrize(
    "cleanup_fails", [False, True], ids=["deleted", "delete-fails"]
)
async def test_namespace_cursor_cleanup_preserves_cluster_read_failure(
    cluster_namespace_store, cleanup_fails
):
    reader, writer = cluster_namespace_store
    writer.batch([PutOp(("carol", "docs"), f"k{i}", {"v": i}) for i in range(1001)])
    client = reader._redis
    cleanup_attempts = []

    def inject_failure(*args, **kwargs):
        if args[:2] == ("FT.CURSOR", "READ"):
            raise ResponseError("forced cursor read failure")
        if args[:2] == ("FT.CURSOR", "DEL"):
            cleanup_attempts.append(args[3])
            if cleanup_fails:
                raise RedisClusterException("forced cleanup failure")
        return DEFAULT

    with patch.object(
        client,
        "execute_command",
        wraps=client.execute_command,
        side_effect=inject_failure,
    ):
        with pytest.raises(ResponseError, match="forced cursor read failure"):
            await reader.alist_namespaces(suffix=("docs",))
    assert len(cleanup_attempts) == 1
    cursor_id = cleanup_attempts[0]
    if cleanup_fails:
        # Release the real cursor after the simulated deletion failure.
        writer._redis.execute_command(
            "FT.CURSOR", "DEL", writer.store_index.name, cursor_id
        )
    else:
        with pytest.raises(ResponseError, match="(?i)cursor.*not found"):
            writer._redis.execute_command(
                "FT.CURSOR", "READ", writer.store_index.name, cursor_id
            )
