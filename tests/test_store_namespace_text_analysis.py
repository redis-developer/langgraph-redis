"""Store namespaces whose labels RediSearch would otherwise analyse away.

The store indexes each item's namespace as the TEXT field ``prefix``. With the
index defaults, RediSearch drops default stopwords (``a``, ``the``, ``is``,
``of``, ...) both when indexing and when querying, and stems terms, so:

* an item in a stopword namespace such as ``("a",)`` is never indexed under
  its namespace, so ``get`` returns ``None``;
* the stopword clause vanishes from the query ``@prefix:(a) @key:{k}``, which
  becomes ``@key:{k}`` — the pre-delete in ``put``/``delete`` then removes the
  item with that key from *every* namespace;
* ``("running",)`` and ``("runs",)`` share the stem ``run`` and match each other.

The store index is now created with ``STOPWORDS 0`` and ``NOSTEM`` on ``prefix``,
and ``setup()`` rebuilds an index created without them, keeping its documents.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from typing import Any, AsyncIterator, Callable, Iterator
from unittest.mock import patch
from uuid import uuid4

import pytest
from langgraph.store.base import (
    GetOp,
    ListNamespacesOp,
    MatchCondition,
    PutOp,
    SearchOp,
)
from redis import Redis
from redis.asyncio import Redis as AsyncRedis
from redis.exceptions import ConnectionError as RedisConnectionError
from redisvl.exceptions import RedisSearchError
from redisvl.index import AsyncSearchIndex, SearchIndex
from testcontainers.redis import RedisContainer

from langgraph.store.redis import AsyncRedisStore, RedisStore
from langgraph.store.redis.base import STORE_SORT_FIELD, StoreSetupRequiredError
from tests.embed_test_utils import CharacterEmbeddings

NAMESPACE_FIELDS = ("namespace_exact", "namespace_prefixes")

STOPWORDS = ["a", "an", "the", "is", "of", "and", "to", "in"]


@pytest.fixture(scope="module")
def redis8_container() -> Iterator[RedisContainer]:
    """A Redis 8 container of this module's own.

    Named apart from the session-scoped ``redis_container``/``redis_url``
    fixtures: overriding those here would tear down the shared container for
    every module that runs after this one."""
    container = RedisContainer("redis:8")
    container.start()
    try:
        yield container
    finally:
        container.stop()


@pytest.fixture(scope="module")
def own_redis_url(redis8_container: RedisContainer) -> str:
    host = redis8_container.get_container_host_ip()
    port = redis8_container.get_exposed_port(6379)
    return f"redis://{host}:{port}"


@pytest.fixture(autouse=True)
def cleanup_client(own_redis_url: str) -> Iterator[Redis]:
    with Redis.from_url(own_redis_url) as client:
        client.flushall()
        yield client


@pytest.fixture
def store(own_redis_url: str) -> Iterator[RedisStore]:
    with RedisStore.from_conn_string(own_redis_url) as s:
        s.setup()
        yield s


@pytest.fixture
async def astore(own_redis_url: str) -> AsyncIterator[AsyncRedisStore]:
    async with AsyncRedisStore.from_conn_string(own_redis_url) as s:
        await s.setup()
        yield s


def _vector_index_config(dims: int = 4) -> dict[str, Any]:
    embeddings = CharacterEmbeddings(dims=dims)
    return {
        "dims": embeddings.dims,
        "embed": embeddings,
        "distance_type": "cosine",
        "fields": ["text"],
    }


def _create_legacy_store_index(own_redis_url: str) -> None:
    """Create the ``store`` index as releases before this fix did: default
    stopwords and stemming on ``prefix``."""
    SearchIndex.from_dict(
        {
            "index": {"name": "store", "prefix": "store:", "storage_type": "json"},
            "fields": [
                {"name": "prefix", "type": "text"},
                {"name": "key", "type": "tag"},
                {"name": "created_at", "type": "numeric"},
                {"name": "updated_at", "type": "numeric"},
                {"name": "ttl_minutes", "type": "numeric"},
                {"name": "expires_at", "type": "numeric"},
            ],
        },
        redis_url=own_redis_url,
    ).create(overwrite=True)


def _make_vector_index_legacy(own_redis_url: str, schema: dict[str, Any]) -> None:
    """Recreate the vector index from ``schema`` (a store's own vector schema)
    as releases before this fix did: default stopwords and stemming on
    ``prefix``. Stored vectors are kept."""
    schema = {**schema, "index": dict(schema["index"])}
    schema["index"].pop("stopwords", None)
    schema["fields"] = [
        {**f, "attrs": {k: v for k, v in f.get("attrs", {}).items() if k != "no_stem"}}
        for f in schema["fields"]
    ]
    client = Redis.from_url(own_redis_url)
    try:
        client.execute_command("FT.DROPINDEX", schema["index"]["name"])
    finally:
        client.close()
    SearchIndex.from_dict(schema, redis_url=own_redis_url).create()


def _drop_store_index_definition(own_redis_url: str) -> None:
    """FT.DROPINDEX without DD, as another process upgrading would."""
    client = Redis.from_url(own_redis_url)
    try:
        client.execute_command("FT.DROPINDEX", "store")
    finally:
        client.close()


def _store_index_info(own_redis_url: str) -> dict[str, Any]:
    client = Redis.from_url(own_redis_url, decode_responses=True)
    try:
        # Parsed by redis-py, as redisvl does; the raw reply's shape varies
        # across redis-py releases.
        return dict(client.ft("store").info())
    finally:
        client.close()


def _prefix_attribute(info: dict[str, Any]) -> list[str]:
    for attr in info["attributes"]:
        tokens = [str(a) for a in attr]
        if tokens[tokens.index("attribute") + 1] == "prefix":
            return tokens
    raise AssertionError("store index has no prefix attribute")


# --------------------------------------------------------------------------- sync


def _stored_values(client: Redis) -> dict[str, Any]:
    rows = client.json().mget(list(client.scan_iter("store:*")), ".")
    return {row["prefix"]: row["value"] for row in rows}


@pytest.mark.parametrize("label", STOPWORDS)
def test_get_returns_item_in_stopword_namespace(store: RedisStore, label: str) -> None:
    store.put((label,), "k0", {"i": 0})

    item = store.get((label,), "k0")
    assert item is not None
    assert item.value == {"i": 0}
    assert item.namespace == (label,)

    [batched] = store.batch([GetOp(namespace=(label,), key="k0")])
    assert batched is not None and batched.value == {"i": 0}


def test_put_in_stopword_namespace_keeps_same_key_in_other_namespaces(
    store: RedisStore,
) -> None:
    store.put(("users",), "k", {"owner": "users"})
    store.put(("docs", "v1"), "k", {"owner": "docs"})

    store.put(("a",), "k", {"owner": "a"})
    store.put(("the",), "k", {"owner": "the"})

    assert store.get(("users",), "k").value == {"owner": "users"}
    assert store.get(("docs", "v1"), "k").value == {"owner": "docs"}
    assert store.get(("a",), "k").value == {"owner": "a"}
    assert store.get(("the",), "k").value == {"owner": "the"}


def test_delete_in_stopword_namespace_removes_only_that_item(store: RedisStore) -> None:
    store.put(("users",), "k", {"owner": "users"})
    store.put(("a",), "k", {"owner": "a"})

    store.delete(("a",), "k")

    assert store.get(("a",), "k") is None
    assert store.get(("users",), "k").value == {"owner": "users"}


def test_overwrite_in_stopword_namespace_leaves_one_item(store: RedisStore) -> None:
    store.put(("the",), "k", {"v": 1})
    store.put(("the",), "k", {"v": 2})

    results = store.search(("the",))
    assert [(r.key, r.value) for r in results] == [("k", {"v": 2})]


def test_stemmed_namespace_labels_stay_distinct(store: RedisStore) -> None:
    store.put(("runs",), "k", {"ns": "runs"})
    store.put(("running",), "k", {"ns": "running"})

    assert store.get(("runs",), "k").value == {"ns": "runs"}
    assert store.get(("running",), "k").value == {"ns": "running"}
    assert store.get(("run",), "k") is None


def test_search_and_list_namespaces_match_stopword_labels(store: RedisStore) -> None:
    store.put(("the", "x"), "k1", {"v": 1})
    store.put(("user", "of"), "k2", {"v": 2})

    assert [r.key for r in store.search(("the",))] == ["k1"]
    assert store.list_namespaces(prefix=("the",)) == [("the", "x")]
    assert store.list_namespaces(suffix=("of",)) == [("user", "of")]


def test_vector_search_in_stopword_namespace(own_redis_url: str) -> None:
    with RedisStore.from_conn_string(own_redis_url, index=_vector_index_config()) as s:
        s.setup()
        s.put(("the",), "doc1", {"text": "hello world"})
        s.put(("other",), "doc2", {"text": "hello world"})

        results = s.search(("the",), query="hello")
        assert [(r.namespace, r.key) for r in results] == [(("the",), "doc1")]


def test_setup_migrates_legacy_index_and_keeps_documents(
    own_redis_url: str, cleanup_client: Redis
) -> None:
    _create_legacy_store_index(own_redis_url)
    with RedisStore.from_conn_string(own_redis_url) as s:
        # Writes before the upgrade must preserve peers even when a stopword
        # clause disappears from the legacy index's cleanup query.
        s.put(("users",), "k0", {"owner": "users"})
        s.put(("a",), "k0", {"owner": "a"})
        assert _stored_values(cleanup_client)["users"] == {"owner": "users"}
        s.delete(("a",), "k0")
        assert _stored_values(cleanup_client)["users"] == {"owner": "users"}
        s.put(("a",), "k0", {"owner": "a"})

        s.setup()

        assert s.get(("a",), "k0").value == {"owner": "a"}
        assert s.get(("users",), "k0").value == {"owner": "users"}

    info = _store_index_info(own_redis_url)
    assert info["stopwords_list"] == []
    assert "NOSTEM" in _prefix_attribute(info)
    assert int(info["num_docs"]) == 2


def test_setup_refuses_to_rebuild_vector_index_for_different_dims(
    own_redis_url: str,
) -> None:
    """Rebuilding a legacy vector index from a config with other dimensions
    would drop every stored vector from search, and a later setup() with the
    right config could not bring them back."""
    with RedisStore.from_conn_string(own_redis_url, index=_vector_index_config(4)) as s:
        s.setup()
        s.put(("docs",), "doc1", {"text": "hello world"})
        schema = s.vector_index.schema.to_dict()
    _make_vector_index_legacy(own_redis_url, schema)

    with RedisStore.from_conn_string(own_redis_url, index=_vector_index_config(8)) as s:
        with pytest.raises(ValueError, match="dims"):
            s.setup()
        info = s.vector_index.info()
        assert info.get("stopwords_list") != []  # left as it was, not dropped
        assert int(info["num_docs"]) == 1

    with RedisStore.from_conn_string(own_redis_url, index=_vector_index_config(4)) as s:
        s.setup()
        results = s.search(("docs",), query="hello")
        assert [(r.namespace, r.key) for r in results] == [(("docs",), "doc1")]


def test_setup_leaves_current_index_in_place(
    own_redis_url: str, caplog: pytest.LogCaptureFixture
) -> None:
    with RedisStore.from_conn_string(own_redis_url) as s:
        s.setup()
        s.put(("a",), "k0", {"i": 0})
        with (
            patch.object(s.store_index, "delete", wraps=s.store_index.delete) as delete,
            caplog.at_level(logging.WARNING),
        ):
            s.setup()
        delete.assert_not_called()
        assert "Rebuilding search index" not in caplog.text
        assert s.get(("a",), "k0").value == {"i": 0}


def test_setup_recovers_when_another_process_drops_the_legacy_index_first(
    own_redis_url: str,
) -> None:
    """Two processes upgrading at once both see the legacy index; the other one
    drops it between this one's check and its own FT.DROPINDEX, which then fails."""
    _create_legacy_store_index(own_redis_url)
    with RedisStore.from_conn_string(own_redis_url) as s:
        s.put(("a",), "k0", {"owner": "a"})
        real_delete = s.store_index.delete

        def dropped_by_other_process_first(drop: bool = True) -> None:
            _drop_store_index_definition(own_redis_url)
            real_delete(drop=drop)  # raises: the index is already gone

        with patch.object(
            s.store_index, "delete", side_effect=dropped_by_other_process_first
        ):
            s.setup()

        assert s.get(("a",), "k0").value == {"owner": "a"}
    assert _store_index_info(own_redis_url)["stopwords_list"] == []


def test_concurrent_setup_on_legacy_index_succeeds_in_every_worker(
    own_redis_url: str,
) -> None:
    _create_legacy_store_index(own_redis_url)
    with RedisStore.from_conn_string(own_redis_url) as seed:
        for i in range(200):
            seed.put(("a", str(i)), "k", {"i": i})

    all_started = threading.Barrier(4)

    def start_worker() -> None:
        with RedisStore.from_conn_string(own_redis_url) as worker:
            all_started.wait()
            worker.setup()
            # Every worker, not just the one that rebuilt, sees every item.
            assert int(_store_index_info(own_redis_url)["num_docs"]) == 200
            assert worker.get(("a", "199"), "k").value == {"i": 199}

    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in [pool.submit(start_worker) for _ in range(4)]:
            future.result()  # re-raises any setup() error

    info = _store_index_info(own_redis_url)
    assert info["stopwords_list"] == []
    assert int(info["num_docs"]) == 200


def test_resp3_client_reads_a_current_index_as_current(own_redis_url: str) -> None:
    """RESP3 returns FT.INFO attributes as maps rather than flat lists; a
    current index must still read as current, or every setup() rebuilds it."""
    with RedisStore.from_conn_string(own_redis_url) as s:
        s.setup()
    client = Redis.from_url(own_redis_url, protocol=3)
    try:
        s = RedisStore(client)
        info = s.store_index.info()
        assert isinstance(info["attributes"][0], dict)  # really the RESP3 shape
        assert s._index_outdated(s.store_index) is False
        assert s._index_has_field(info, "doc_id")
    finally:
        client.close()


def test_delayed_upgrader_does_not_drop_an_index_another_process_rebuilt(
    own_redis_url: str,
) -> None:
    """A process that read the legacy index before another process finished
    rebuilding it must not drop the rebuilt index."""
    _create_legacy_store_index(own_redis_url)
    with (
        RedisStore.from_conn_string(own_redis_url) as delayed,
        RedisStore.from_conn_string(own_redis_url) as other,
    ):
        delayed.put(("users",), "k0", {"i": 0})
        real_info = delayed.store_index.info
        stale_reads = []

        def info_then_let_other_finish() -> dict[str, Any]:
            info = real_info()
            if not stale_reads:
                stale_reads.append(info)
                other.setup()  # completes the upgrade before `delayed` acts
            return info

        with (
            patch.object(
                delayed.store_index, "info", side_effect=info_then_let_other_finish
            ),
            patch.object(
                delayed.store_index, "delete", wraps=delayed.store_index.delete
            ) as delete,
        ):
            delayed.setup()

        assert stale_reads, "the delayed process never read the legacy index"
        delete.assert_not_called()
        assert other.get(("users",), "k0").value == {"i": 0}


def test_setup_raises_connection_error_while_waiting_for_indexing(
    own_redis_url: str,
) -> None:
    """A Redis that becomes unreachable during setup() is reported, not mistaken
    for another process's rebuild and waited out."""
    with RedisStore.from_conn_string(own_redis_url) as s:
        lost = RedisSearchError("Error while fetching store index info")
        lost.__cause__ = RedisConnectionError("Connection refused")
        started = time.monotonic()
        with patch.object(s.store_index, "info", side_effect=lost):
            with pytest.raises(RedisConnectionError):
                s.setup()
        assert time.monotonic() - started < 5


# -------------------------------------------------------------------------- async


@pytest.mark.parametrize("label", STOPWORDS)
async def test_async_get_returns_item_in_stopword_namespace(
    astore: AsyncRedisStore, label: str
) -> None:
    await astore.aput((label,), "k0", {"i": 0})

    item = await astore.aget((label,), "k0")
    assert item is not None
    assert item.value == {"i": 0}
    assert item.namespace == (label,)

    [batched] = await astore.abatch([GetOp(namespace=(label,), key="k0")])
    assert batched is not None and batched.value == {"i": 0}


async def test_async_put_in_stopword_namespace_keeps_same_key_in_other_namespaces(
    astore: AsyncRedisStore,
) -> None:
    await astore.aput(("users",), "k", {"owner": "users"})
    await astore.aput(("docs", "v1"), "k", {"owner": "docs"})

    await astore.aput(("a",), "k", {"owner": "a"})
    await astore.aput(("the",), "k", {"owner": "the"})

    assert (await astore.aget(("users",), "k")).value == {"owner": "users"}
    assert (await astore.aget(("docs", "v1"), "k")).value == {"owner": "docs"}
    assert (await astore.aget(("a",), "k")).value == {"owner": "a"}
    assert (await astore.aget(("the",), "k")).value == {"owner": "the"}


async def test_async_delete_in_stopword_namespace_removes_only_that_item(
    astore: AsyncRedisStore,
) -> None:
    await astore.aput(("users",), "k", {"owner": "users"})
    await astore.aput(("a",), "k", {"owner": "a"})

    await astore.adelete(("a",), "k")

    assert await astore.aget(("a",), "k") is None
    assert (await astore.aget(("users",), "k")).value == {"owner": "users"}


async def test_async_overwrite_in_stopword_namespace_leaves_one_item(
    astore: AsyncRedisStore,
) -> None:
    await astore.aput(("the",), "k", {"v": 1})
    await astore.aput(("the",), "k", {"v": 2})

    results = await astore.asearch(("the",))
    assert [(r.key, r.value) for r in results] == [("k", {"v": 2})]


async def test_async_stemmed_namespace_labels_stay_distinct(
    astore: AsyncRedisStore,
) -> None:
    await astore.aput(("runs",), "k", {"ns": "runs"})
    await astore.aput(("running",), "k", {"ns": "running"})

    assert (await astore.aget(("runs",), "k")).value == {"ns": "runs"}
    assert (await astore.aget(("running",), "k")).value == {"ns": "running"}
    assert await astore.aget(("run",), "k") is None


async def test_async_search_and_list_namespaces_match_stopword_labels(
    astore: AsyncRedisStore,
) -> None:
    await astore.aput(("the", "x"), "k1", {"v": 1})
    await astore.aput(("user", "of"), "k2", {"v": 2})

    assert [r.key for r in await astore.asearch(("the",))] == ["k1"]
    assert await astore.alist_namespaces(prefix=("the",)) == [("the", "x")]
    assert await astore.alist_namespaces(suffix=("of",)) == [("user", "of")]


async def test_async_vector_search_in_stopword_namespace(own_redis_url: str) -> None:
    async with AsyncRedisStore.from_conn_string(
        own_redis_url, index=_vector_index_config()
    ) as s:
        await s.setup()
        await s.aput(("the",), "doc1", {"text": "hello world"})
        await s.aput(("other",), "doc2", {"text": "hello world"})

        results = await s.asearch(("the",), query="hello")
        assert [(r.namespace, r.key) for r in results] == [(("the",), "doc1")]


async def test_async_setup_migrates_legacy_index_and_keeps_documents(
    own_redis_url: str,
    cleanup_client: Redis,
) -> None:
    _create_legacy_store_index(own_redis_url)
    # Not from_conn_string(): that runs setup() on entry.
    async with AsyncRedisStore(own_redis_url) as s:
        await s.aput(("users",), "k0", {"owner": "users"})
        await s.aput(("a",), "k0", {"owner": "a"})
        assert _stored_values(cleanup_client)["users"] == {"owner": "users"}
        await s.adelete(("a",), "k0")
        assert _stored_values(cleanup_client)["users"] == {"owner": "users"}
        await s.aput(("a",), "k0", {"owner": "a"})

        await s.setup()

        assert (await s.aget(("a",), "k0")).value == {"owner": "a"}
        assert (await s.aget(("users",), "k0")).value == {"owner": "users"}

    info = _store_index_info(own_redis_url)
    assert info["stopwords_list"] == []
    assert "NOSTEM" in _prefix_attribute(info)
    assert int(info["num_docs"]) == 2


async def test_async_setup_refuses_to_rebuild_vector_index_for_different_dims(
    own_redis_url: str,
) -> None:
    async with AsyncRedisStore(own_redis_url, index=_vector_index_config(4)) as s:
        await s.setup()
        await s.aput(("docs",), "doc1", {"text": "hello world"})
        schema = s.vector_index.schema.to_dict()
    _make_vector_index_legacy(own_redis_url, schema)

    async with AsyncRedisStore(own_redis_url, index=_vector_index_config(8)) as s:
        with pytest.raises(ValueError, match="dims"):
            await s.setup()
        info = await s.vector_index.info()
        assert info.get("stopwords_list") != []
        assert int(info["num_docs"]) == 1

    async with AsyncRedisStore(own_redis_url, index=_vector_index_config(4)) as s:
        await s.setup()
        results = await s.asearch(("docs",), query="hello")
        assert [(r.namespace, r.key) for r in results] == [(("docs",), "doc1")]


async def test_async_setup_leaves_current_index_in_place(
    own_redis_url: str, caplog: pytest.LogCaptureFixture
) -> None:
    async with AsyncRedisStore.from_conn_string(own_redis_url) as s:
        await s.aput(("a",), "k0", {"i": 0})
        with (
            patch.object(s.store_index, "delete", wraps=s.store_index.delete) as delete,
            caplog.at_level(logging.WARNING),
        ):
            await s.setup()
        delete.assert_not_called()
        assert "Rebuilding search index" not in caplog.text
        assert (await s.aget(("a",), "k0")).value == {"i": 0}


async def test_async_setup_recovers_when_another_process_drops_the_legacy_index_first(
    own_redis_url: str,
) -> None:
    _create_legacy_store_index(own_redis_url)
    async with AsyncRedisStore(own_redis_url) as s:
        await s.aput(("a",), "k0", {"owner": "a"})
        real_delete = s.store_index.delete

        async def dropped_by_other_process_first(drop: bool = True) -> None:
            _drop_store_index_definition(own_redis_url)
            await real_delete(drop=drop)  # raises: the index is already gone

        with patch.object(
            s.store_index, "delete", side_effect=dropped_by_other_process_first
        ):
            await s.setup()

        assert (await s.aget(("a",), "k0")).value == {"owner": "a"}
    assert _store_index_info(own_redis_url)["stopwords_list"] == []


async def test_async_concurrent_setup_on_legacy_index_succeeds_in_every_worker(
    own_redis_url: str,
) -> None:
    _create_legacy_store_index(own_redis_url)
    async with AsyncRedisStore(own_redis_url) as seed:
        for i in range(200):
            await seed.aput(("a", str(i)), "k", {"i": i})

    async def start_worker() -> None:
        async with AsyncRedisStore(own_redis_url) as worker:
            await worker.setup()
            # Every worker, not just the one that rebuilt, sees every item.
            assert int(_store_index_info(own_redis_url)["num_docs"]) == 200
            assert (await worker.aget(("a", "199"), "k")).value == {"i": 199}

    await asyncio.gather(*(start_worker() for _ in range(4)))

    info = _store_index_info(own_redis_url)
    assert info["stopwords_list"] == []
    assert int(info["num_docs"]) == 200


async def test_async_setup_raises_connection_error_while_waiting_for_indexing(
    own_redis_url: str,
) -> None:
    async with AsyncRedisStore(own_redis_url) as s:
        lost = RedisSearchError("Error while fetching store index info")
        lost.__cause__ = RedisConnectionError("Connection refused")
        started = time.monotonic()
        with patch.object(s.store_index, "info", side_effect=lost):
            with pytest.raises(RedisConnectionError):
                await s.setup()
        assert time.monotonic() - started < 5


async def test_async_resp3_client_reads_a_current_index_as_current(
    own_redis_url: str,
) -> None:
    async with AsyncRedisStore(own_redis_url) as s:
        await s.setup()
    client = AsyncRedis.from_url(own_redis_url, protocol=3)
    try:
        s = AsyncRedisStore(redis_client=client)
        info = await s.store_index.info()
        assert isinstance(info["attributes"][0], dict)
        assert await s._index_outdated(s.store_index) is False
        assert s._index_has_field(info, "doc_id")
    finally:
        await client.aclose()


async def test_async_delayed_upgrader_does_not_drop_an_index_another_process_rebuilt(
    own_redis_url: str,
) -> None:
    _create_legacy_store_index(own_redis_url)
    delayed = AsyncRedisStore(own_redis_url)
    other = AsyncRedisStore(own_redis_url)
    async with delayed, other:
        await delayed.aput(("users",), "k0", {"i": 0})
        real_info = delayed.store_index.info
        stale_reads = []

        async def info_then_let_other_finish() -> dict[str, Any]:
            info = await real_info()
            if not stale_reads:
                stale_reads.append(info)
                await other.setup()
            return info

        with (
            patch.object(
                delayed.store_index, "info", side_effect=info_then_let_other_finish
            ),
            patch.object(
                delayed.store_index, "delete", wraps=delayed.store_index.delete
            ) as delete,
        ):
            await delayed.setup()

        assert stale_reads, "the delayed process never read the legacy index"
        delete.assert_not_called()
        assert (await other.aget(("users",), "k0")).value == {"i": 0}


@pytest.fixture
def redis_protocol() -> int:
    return 2


@pytest.fixture
def search_result_limit(cleanup_client: Redis) -> Iterator[Callable[[int], None]]:
    search = cleanup_client.ft()
    previous = next(iter(search.config_get("MAXSEARCHRESULTS").values()))

    def set_limit(limit: int) -> None:
        search.config_set("MAXSEARCHRESULTS", limit)

    try:
        yield set_limit
    finally:
        search.config_set("MAXSEARCHRESULTS", previous)


@pytest.fixture(
    params=[
        (RedisStore, None),
        (RedisStore, "json"),
        (AsyncRedisStore, None),
        (AsyncRedisStore, "json"),
    ],
    ids=["sync-plain", "sync-vector", "async-plain", "async-vector"],
)
async def namespace_store(
    request: pytest.FixtureRequest,
    own_redis_url: str,
    redis_protocol: int,
) -> AsyncIterator[RedisStore | AsyncRedisStore]:
    store_type, storage = request.param
    config = (
        {"index": {**_vector_index_config(), "vector_storage_type": storage}}
        if storage
        else {}
    )
    if redis_protocol == 3:
        # Existing RESP3 setup uses a separate, unsupported legacy aggregate
        # path. Prepare indexes through RESP2, then exercise RESP3 reads.
        with RedisStore.from_conn_string(own_redis_url, **config) as bootstrap:
            bootstrap.setup()
    # RedisStore's async API delegates to its synchronous batch implementation.
    if store_type is RedisStore:
        with Redis.from_url(own_redis_url, protocol=redis_protocol) as client:
            s = RedisStore(client, **config)
            if redis_protocol == 2:
                s.setup()
            yield s
    else:
        async with AsyncRedis.from_url(
            own_redis_url, protocol=redis_protocol
        ) as client:
            async with AsyncRedisStore(redis_client=client, **config) as s:
                if redis_protocol == 2:
                    await s.setup()
                yield s


@pytest.fixture
async def namespace_reader(
    namespace_store: RedisStore | AsyncRedisStore,
) -> AsyncIterator[RedisStore | AsyncRedisStore]:
    """A fresh reader over existing indexes, without calling setup()."""
    s = namespace_store
    if isinstance(s, RedisStore):
        yield RedisStore(s._redis, index=s.index_config)
    else:
        async with AsyncRedisStore(
            redis_client=s._redis, index=s.index_config
        ) as reader:
            yield reader


def _cleanup_keys(
    client: Redis, store: RedisStore | AsyncRedisStore
) -> dict[str, list[Any]]:
    prefixes = [store.store_prefix]
    if store.index_config:
        prefixes.append(store.vector_prefix)
    return {prefix: list(client.scan_iter(prefix + ":*")) for prefix in prefixes}


def _read_document(client: Redis, key: str | bytes) -> dict[str, Any]:
    """Normalize HASH field names while preserving binary vector values."""
    if client.type(key) == b"hash":
        return {field.decode(): value for field, value in client.hgetall(key).items()}
    return client.json().get(key)


@pytest.mark.parametrize(
    ("existing", "delete"),
    [
        pytest.param(False, False, id="put"),
        pytest.param(True, False, id="update"),
        pytest.param(False, True, id="delete-missing"),
        pytest.param(True, True, id="delete-existing"),
    ],
)
async def test_cleanup_preserves_case_distinct_namespaces(
    namespace_store: RedisStore | AsyncRedisStore,
    cleanup_client: Redis,
    existing: bool,
    delete: bool,
) -> None:
    s = namespace_store
    expected = {"Alice": {"text": "control"}}
    ops = [PutOp(("Alice",), "shared", expected["Alice"])]
    if existing:
        ops.append(PutOp(("alice",), "shared", {"text": "old"}))
    # Seed the peers together so this also reproduces against the old cleanup.
    await s.abatch(ops)
    if delete:
        await s.adelete(("alice",), "shared")
    else:
        expected["alice"] = {"text": "new"}
        await s.aput(("alice",), "shared", expected["alice"])

    keys = _cleanup_keys(cleanup_client, s)
    assert all(len(group) == len(expected) for group in keys.values())
    # Inspect stored data directly to verify cleanup independently of reads.
    rows = cleanup_client.json().mget(keys[s.store_prefix], ".")
    assert {row["prefix"]: row["value"] for row in rows} == expected


@pytest.mark.parametrize("delete", [False, True], ids=["update", "delete"])
async def test_cleanup_removes_all_stale_duplicates(
    namespace_store: RedisStore | AsyncRedisStore,
    cleanup_client: Redis,
    delete: bool,
) -> None:
    s = namespace_store
    await s.aput(("duplicates",), "shared", {"text": "old"})
    # Twenty-five documents exceed both of the old 10-hit cleanup passes.
    for prefix, keys in _cleanup_keys(cleanup_client, s).items():
        document = cleanup_client.json().get(keys[0])
        for _ in range(24):
            doc_id = uuid4().hex
            if prefix == s.store_prefix:
                document[STORE_SORT_FIELD] = doc_id
            cleanup_client.json().set(prefix + ":" + doc_id, "$", document)

    if delete:
        await s.adelete(("duplicates",), "shared")
    else:
        await s.aput(("duplicates",), "shared", {"text": "new"})
    assert all(
        len(keys) == (0 if delete else 1)
        for keys in _cleanup_keys(cleanup_client, s).values()
    )


@pytest.mark.parametrize(
    ("existing", "peer_count"), [(False, 24), (True, 128)], ids=["missing", "present"]
)
async def test_get_checks_namespace_after_case_collisions(
    namespace_store: RedisStore | AsyncRedisStore,
    existing: bool,
    peer_count: int,
) -> None:
    # More than ten peers precede the requested namespace in the search results.
    peers = [
        "".join(
            char.upper() if bits & (1 << i) else char
            for i, char in enumerate("caroline")
        )
        for bits in range(1, peer_count + 1)
    ]
    ops = [PutOp((label,), "shared", {"text": label}) for label in peers]
    if existing:
        ops.append(PutOp(("caroline",), "shared", {"text": "target"}))
    await namespace_store.abatch(ops)

    namespaces = [("caroline",), ("Caroline",), ("CAROLINE",), ("caroline",)]
    items = await namespace_store.abatch([GetOp(ns, "shared") for ns in namespaces])
    expected = [{"text": "target"} if existing else None, {"text": "Caroline"}, None]
    assert [item.value if item else None for item in items] == expected + expected[:1]
    assert all(
        item is None or item.namespace == ns for item, ns in zip(items, namespaces)
    )
    item = await namespace_store.aget(("caroline",), "shared")
    assert (item.value if item else None) == expected[0]


@pytest.mark.parametrize(
    ("query", "value_filter"),
    [(None, None), (None, {"keep": True}), ("hello", None)],
    ids=["regular", "filtered", "semantic"],
)
async def test_search_filters_namespace_before_pagination(
    namespace_store: RedisStore | AsyncRedisStore,
    query: str | None,
    value_filter: dict[str, Any] | None,
) -> None:
    s = namespace_store
    if query and not s.index_config:
        pytest.skip("Semantic search requires a vector index")
    ops = [
        PutOp(("Carol", "docs"), f"peer{i:02d}", {"text": "hello", "keep": True})
        for i in range(24)
    ]
    ops.append(PutOp(("carolExtra", "docs"), "other", {"text": "hello", "keep": True}))
    ops.extend(
        PutOp(("carol", "docs"), f"valid{i}", {"text": text, "keep": i != 0})
        for i, text in enumerate(["hello alpha", "hello beta", "hello gamma"])
    )
    await s.abatch(ops)

    options = {"query": query, "filter": value_filter}
    full = await s.asearch(("carol",), limit=100, **options)
    expected = {"valid1", "valid2"} if value_filter else {"valid0", "valid1", "valid2"}
    assert {item.key for item in full} == expected
    assert all(item.namespace == ("carol", "docs") for item in full)
    page = await s.asearch(("carol",), offset=1, limit=2, **options)
    assert [item.key for item in page] == [item.key for item in full][1:3]
    assert await s.asearch(("CAROL",), **options) == []
    assert await s.asearch(("carol",), offset=100, limit=2, **options) == []
    assert await s.asearch(("carol",), limit=0, **options) == []


@pytest.mark.parametrize(
    "conditions",
    [
        pytest.param({"prefix": ("carol",)}, id="prefix"),
        pytest.param({"suffix": ("docs",)}, id="suffix"),
        pytest.param({"prefix": ("carol",), "suffix": ("docs",)}, id="both"),
        pytest.param({"prefix": ("carol", "*")}, id="wildcard"),
        pytest.param(
            {"prefix": ("*", "*"), "suffix": ("docs",)}, id="leading-wildcards"
        ),
        pytest.param({"suffix": ("*", "docs")}, id="suffix-wildcard"),
    ],
)
async def test_list_namespaces_matches_case_before_depth_and_pagination(
    namespace_store: RedisStore | AsyncRedisStore,
    conditions: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Force several RedisVL pages, including pages without valid namespaces.
    monkeypatch.setattr("langgraph.store.redis.STORE_SEARCH_PAGE_SIZE", 2)
    monkeypatch.setattr("langgraph.store.redis.aio.STORE_SEARCH_PAGE_SIZE", 2)
    s = namespace_store
    wanted = [("carol", label, "docs") for label in ("aa", "bb", "cc")]
    peers = [("Carol", label, "Docs") for label in ("aa", "bb", "cc")]
    await s.abatch([PutOp(ns, "shared", {"text": "hello"}) for ns in peers + wanted])
    assert await s.alist_namespaces(**conditions) == wanted
    assert await s.alist_namespaces(offset=1, limit=1, **conditions) == wanted[1:2]
    assert await s.alist_namespaces(max_depth=1, **conditions) == [("carol",)]


@pytest.mark.parametrize(
    "namespace_store",
    [(RedisStore, None), (AsyncRedisStore, None)],
    indirect=True,
    ids=["sync", "async"],
)
@pytest.mark.parametrize("redis_protocol", [2, 3], ids=["resp2", "resp3"])
async def test_list_namespaces_filters_past_the_search_result_cap(
    namespace_store: RedisStore | AsyncRedisStore,
    own_redis_url: str,
    search_result_limit: Callable[[int], None],
    subtests: pytest.Subtests,
) -> None:
    s = namespace_store
    conditions = {
        "suffix": {"suffix": ("docs",)},
        "leading-wildcard": {"prefix": ("*", "*", "docs")},
        "middle-wildcard": {"prefix": ("carol", "*", "docs")},
        "prefix-and-suffix": {"prefix": ("carol",), "suffix": ("docs",)},
    }
    for name, condition in conditions.items():
        with subtests.test(condition=name, phase="empty"):
            assert await s.alist_namespaces(**condition) == []
    # These candidates fill the first search page, including under a literal
    # "carol" prefix, but none satisfy the full namespace condition.
    wanted = [("carol", label, "docs") for label in ("aa", "bb", "cc")]
    # RedisVL 0.31 does not normalize RESP3 search replies used during writes.
    with Redis.from_url(own_redis_url, protocol=2) as client:
        writer = RedisStore(client)
        writer.batch(
            [
                PutOp(("carol", "noise", "other"), f"peer{i:04d}", {"text": "peer"})
                for i in range(1000)
            ]
        )
        for ns in [("carol", "cc", "Docs"), *wanted]:
            writer.put(ns, "shared", {"text": "wanted"})
    # A cap below a search page used to raise; a cap equal to a page silently
    # hid the matches. Cursor traversal must handle both.
    for cap in (100, 1000):
        search_result_limit(cap)
        for name, condition in conditions.items():
            with subtests.test(condition=name, cap=cap):
                assert await s.alist_namespaces(**condition) == wanted
                assert (
                    await s.alist_namespaces(offset=1, limit=1, **condition)
                    == wanted[1:2]
                )
                assert await s.alist_namespaces(max_depth=1, **condition) == [
                    ("carol",)
                ]


@pytest.mark.parametrize("operation", ["get", "search"])
async def test_wrong_namespace_read_does_not_refresh_ttl(
    namespace_store: RedisStore | AsyncRedisStore,
    cleanup_client: Redis,
    operation: str,
) -> None:
    s = namespace_store
    s.ttl_config = {"default_ttl": 5}
    await s.aput(("Carol",), "shared", {"text": "hello"})
    keys = [key for group in _cleanup_keys(cleanup_client, s).values() for key in group]
    for key in keys:
        cleanup_client.pexpire(key, 10_000)
    if operation == "get":
        assert await s.aget(("carol",), "shared", refresh_ttl=True) is None
    else:
        assert await s.asearch(("carol",), refresh_ttl=True) == []
    assert all(0 < cleanup_client.pttl(key) <= 10_000 for key in keys)


async def test_vector_namespace_filter_does_not_overshoot_server_limit(
    namespace_store: RedisStore | AsyncRedisStore,
    search_result_limit: Callable[[int], None],
) -> None:
    s = namespace_store
    if not s.index_config:
        pytest.skip("Semantic search requires a vector index")
    await s.abatch(
        [PutOp(("Carol",), f"peer{i}", {"text": "hello"}) for i in range(24)]
        + [PutOp(("carol",), "target", {"text": "hello alpha"})]
    )
    search_result_limit(30)
    found = await s.asearch(("carol",), query="hello", limit=1)
    assert [item.key for item in found] == ["target"]
    assert await s.asearch(("CAROL",), query="hello", limit=1) == []


@pytest.mark.parametrize("label", ['  A, "quoted" \\ user  ', "Café 🦊", "X"])
async def test_namespace_fields_preserve_labels_and_wildcard_positions(
    namespace_store: RedisStore | AsyncRedisStore,
    label: str,
) -> None:
    s = namespace_store
    target = (label, "one", "leaf")
    peers = [
        (label.lower(), "one", "leaf"),
        (label, "one", "two", "leaf"),
        (label, "leaf"),
        (label + "Extra", "one", "leaf"),
    ]
    await s.abatch(
        [
            PutOp(ns, "shared", {"text": "hello", "owner": list(ns)})
            for ns in peers + [target]
        ]
    )
    item = await s.aget(target, "shared")
    assert item.namespace == target
    assert item.value["owner"] == list(target)
    assert await s.aget((label,), "shared") is None
    assert {item.namespace for item in await s.asearch((label,))} == set(
        peers[1:3] + [target]
    )
    assert await s.alist_namespaces(prefix=(label, "*", "leaf")) == [target]
    assert await s.alist_namespaces(suffix=("one", "*", "leaf")) == [peers[1]]
    assert await s.alist_namespaces(suffix=("*", "leaf"), prefix=(label,)) == sorted(
        peers[1:3] + [target]
    )
    assert await s.alist_namespaces(suffix=("one", "leaf")) == sorted(
        [peers[0], peers[3], target]
    )


def _recreate_index_without_fields(
    client: Redis,
    index: SearchIndex | AsyncSearchIndex,
    missing_fields: tuple[str, ...],
    *,
    recreate: bool = True,
) -> None:
    schema = index.schema.to_dict()
    schema["fields"] = [
        field for field in schema["fields"] if field["name"] not in missing_fields
    ]
    client.execute_command("FT.DROPINDEX", index.name)
    if recreate:
        SearchIndex.from_dict(schema, redis_client=client).create()


@pytest.mark.parametrize(
    ("index_kind", "missing_fields"),
    [
        ("store", NAMESPACE_FIELDS),
        ("store", NAMESPACE_FIELDS[:1]),
        ("store", NAMESPACE_FIELDS[1:]),
        ("vector", NAMESPACE_FIELDS),
    ],
    ids=["legacy-store", "missing-exact", "missing-prefixes", "legacy-vector"],
)
async def test_namespace_reads_require_setup_on_legacy_index(
    namespace_reader: RedisStore | AsyncRedisStore,
    cleanup_client: Redis,
    index_kind: str,
    missing_fields: tuple[str, ...],
) -> None:
    reader = namespace_reader
    if index_kind == "vector" and not reader.index_config:
        pytest.skip("Requires a vector index")
    ns = ("users", "docs")
    await reader.aput(ns, "k", {"text": "hello"})
    index = reader.store_index if index_kind == "store" else reader.vector_index
    _recreate_index_without_fields(cleanup_client, index, missing_fields)

    reads = [
        GetOp(ns, "k"),
        SearchOp(("users",)),
        ListNamespacesOp(match_conditions=(MatchCondition("prefix", ("users",)),)),
    ]
    if reader.index_config:
        reads.append(SearchOp(("users",), query="hello"))
    for op in reads:
        with pytest.raises(StoreSetupRequiredError, match=r"call setup\(\)") as exc:
            await reader.abatch([op])
        assert index.name in str(exc.value)
        assert all(field in str(exc.value) for field in missing_fields)

    if isinstance(reader, RedisStore):
        reader.setup()
    else:
        await reader.setup()
    results = await reader.abatch(reads)
    assert results[0].value == {"text": "hello"}
    assert [item.namespace for item in results[1]] == [ns]
    assert results[2] == [ns]
    if reader.index_config:
        assert [item.namespace for item in results[3]] == [ns]


async def test_namespace_schema_is_checked_once_on_existing_index(
    namespace_reader: RedisStore | AsyncRedisStore,
) -> None:
    reader = namespace_reader
    ns = ("users", "docs")
    await reader.aput(ns, "k", {"text": "hello"})
    indexes = [reader.store_index]
    if reader.index_config:
        indexes.append(reader.vector_index)
    with ExitStack() as stack:
        infos = [
            stack.enter_context(patch.object(index, "info", wraps=index.info))
            for index in indexes
        ]
        assert (await reader.aget(ns, "k")).value == {"text": "hello"}
        assert [item.namespace for item in await reader.asearch(ns)] == [ns]
        assert (await reader.aget(ns, "k")).namespace == ns
        for info in infos:
            info.assert_called_once()


@pytest.mark.parametrize(
    "namespace_store",
    [(RedisStore, "json"), (RedisStore, "hash"), (AsyncRedisStore, "json")],
    indirect=True,
    ids=["sync-json", "sync-hash", "async-json"],
)
@pytest.mark.parametrize(
    ("recreate_legacy", "missing_fields"),
    [
        (True, NAMESPACE_FIELDS),
        (True, NAMESPACE_FIELDS[:1]),
        (True, NAMESPACE_FIELDS[1:]),
        (False, NAMESPACE_FIELDS),
    ],
    ids=["legacy-index", "missing-exact", "missing-prefixes", "missing-index"],
)
async def test_setup_backfills_namespace_fields_without_changing_data_or_ttl(
    namespace_store: RedisStore | AsyncRedisStore,
    cleanup_client: Redis,
    recreate_legacy: bool,
    missing_fields: tuple[str, ...],
) -> None:
    s = namespace_store
    await s.abatch(
        [
            PutOp((label, "docs"), "shared", {"text": "hello"})
            for label in ("Carol", "carol")
        ]
    )
    keys = [key for group in _cleanup_keys(cleanup_client, s).values() for key in group]
    original = {}
    for key in keys:
        if cleanup_client.type(key) == b"hash":
            cleanup_client.hdel(key, *missing_fields)
        else:
            for field in missing_fields:
                cleanup_client.json().delete(key, f"$.{field}")
        original[key] = _read_document(cleanup_client, key)
        for field in NAMESPACE_FIELDS:
            original[key].pop(field, None)
        cleanup_client.pexpire(key, 120_000)
    indexes = [s.store_index] + ([s.vector_index] if s.index_config else [])
    unrelated = [f"{index.schema.index.prefix}non-document" for index in indexes]
    for key in unrelated:
        cleanup_client.set(key, "untouched")
    for index in indexes:
        _recreate_index_without_fields(
            cleanup_client, index, missing_fields, recreate=recreate_legacy
        )
    for _ in range(2):
        if isinstance(s, RedisStore):
            s.setup()
        else:
            await s.setup()
    assert cleanup_client.mget(unrelated) == [b"untouched"] * len(unrelated)
    for key in keys:
        data = _read_document(cleanup_client, key)
        for field in NAMESPACE_FIELDS:
            assert data.pop(field)
        assert data == original[key]
        assert 0 < cleanup_client.pttl(key) <= 120_000
    assert (await s.aget(("carol", "docs"), "shared")).namespace == ("carol", "docs")
    assert await s.aget(("CAROL", "docs"), "shared") is None
    assert await s.alist_namespaces(prefix=("carol",)) == [("carol", "docs")]
    if s.index_config:
        assert [
            item.namespace for item in await s.asearch(("carol",), query="hello")
        ] == [("carol", "docs")]
