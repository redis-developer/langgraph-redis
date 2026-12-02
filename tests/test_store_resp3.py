"""The store on clients that speak RESP3.

On a client created with ``protocol=3``, redis-py hands back FT.SEARCH and
FT.AGGREGATE replies as the maps Redis sends (``{"results": [...],
"total_results": n, ...}``, and ``[map, cursor_id]`` for a cursored aggregate)
instead of parsing them into ``Result`` and ``AggregateResult``. The store read
``.docs``, ``.rows`` and ``.cursor`` off those replies, so ``setup()`` failed in
the sort-field backfill and every put, get, search, delete and list_namespaces
failed after it. redisvl parses FT.SEARCH replies from 0.32.0; the store parses
FT.AGGREGATE replies itself until a redisvl release does.

Each test runs on every client setting in ``RESP3_CLIENTS``.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Iterator

import pytest
from redis import Redis
from redis.asyncio import Redis as AsyncRedis
from redis.commands.search.query import Query
from redisvl.exceptions import RedisSearchError
from redisvl.query import CountQuery
from testcontainers.redis import RedisContainer

import langgraph.store.redis as store_sync
import langgraph.store.redis.aio as store_async
import langgraph.store.redis.base as store_base
from langgraph.store.redis import AsyncRedisStore, RedisStore
from tests.embed_test_utils import CharacterEmbeddings
from tests.resp3_test_utils import RESP3_CLIENTS


@pytest.fixture(scope="module")
def resp3_redis_container() -> Iterator[RedisContainer]:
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
def resp3_redis_url(resp3_redis_container: RedisContainer) -> str:
    host = resp3_redis_container.get_container_host_ip()
    port = resp3_redis_container.get_exposed_port(6379)
    return f"redis://{host}:{port}"


@pytest.fixture(autouse=True)
def _clean_redis(resp3_redis_url: str) -> Iterator[None]:
    client = Redis.from_url(resp3_redis_url)
    client.flushall()
    yield
    client.close()


@pytest.fixture(params=RESP3_CLIENTS)
def resp3_client(
    request: pytest.FixtureRequest, resp3_redis_url: str
) -> Iterator[Redis]:
    client = Redis.from_url(resp3_redis_url, **request.param)
    yield client
    client.close()


@pytest.fixture(params=RESP3_CLIENTS)
async def aresp3_client(
    request: pytest.FixtureRequest, resp3_redis_url: str
) -> AsyncIterator[AsyncRedis]:
    client = AsyncRedis.from_url(resp3_redis_url, **request.param)
    yield client
    await client.aclose()


def _vector_index_config() -> dict[str, Any]:
    embeddings = CharacterEmbeddings(dims=4)
    return {
        "dims": embeddings.dims,
        "embed": embeddings,
        "distance_type": "cosine",
        "fields": ["text"],
    }


def _strip_sort_field(resp3_redis_url: str) -> None:
    """Remove the sort field from every store document, as documents written
    by releases before it existed lack it."""
    client = Redis.from_url(resp3_redis_url)
    try:
        for key in client.scan_iter("store:*"):
            client.json().delete(key, f"$.{store_base.STORE_SORT_FIELD}")
    finally:
        client.close()


def _open_cursors(resp3_redis_url: str) -> int:
    """Cursors still open on the store index, from FT.INFO's cursor_stats."""
    client = Redis.from_url(resp3_redis_url, decode_responses=True)
    try:
        stats = client.ft("store").info()["cursor_stats"]
    finally:
        client.close()
    # A flat [name, value, ...] list on RESP2, a map on RESP3
    if not isinstance(stats, dict):
        stats = dict(zip(stats[::2], stats[1::2]))
    return int(stats["global_total"])


def _with_expired_row(module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Add the empty row Redis returns for a document that expires while a
    query runs to every aggregate page ``module`` reads. The race itself can't
    be set up on demand: Redis drops a key that has already expired."""
    convert = module._to_aggregate_result

    def with_expired_row(reply: Any, request: Any = None) -> Any:
        result = convert(reply, request)
        result.rows.insert(0, [])
        return result

    monkeypatch.setattr(module, "_to_aggregate_result", with_expired_row)


def _skip_unless_raw_aggregate_replies(client: Any) -> None:
    """Only a protocol=3 client sees aggregate replies before redis-py parses
    them, so only there can a reply arrive without its cursor id."""
    if client.connection_pool.connection_kwargs.get("protocol") not in (3, "3"):
        pytest.skip("redis-py parses this client's aggregate replies itself")


def _drop_cursor_ids(index: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``index.aggregate`` return a cursored reply as a bare map, without
    its cursor id."""
    aggregate = index.aggregate

    def without_cursor_id(*args: Any, **kwargs: Any) -> Any:
        return aggregate(*args, **kwargs)[0]

    monkeypatch.setattr(index, "aggregate", without_cursor_id)


def _adrop_cursor_ids(index: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    aggregate = index.aggregate

    async def without_cursor_id(*args: Any, **kwargs: Any) -> Any:
        return (await aggregate(*args, **kwargs))[0]

    monkeypatch.setattr(index, "aggregate", without_cursor_id)


# --- sync -------------------------------------------------------------------


def test_resp3_setup_put_get_search_list_and_delete(resp3_client: Redis) -> None:
    store = RedisStore(resp3_client)
    store.setup()

    store.put(("users", "alice"), "prefs", {"theme": "dark", "n": 1})
    store.put(("users", "bob"), "prefs", {"theme": "light", "n": 2})
    store.put(("docs",), "readme", {"title": "hello"})

    item = store.get(("users", "alice"), "prefs")
    assert item is not None
    assert item.value == {"theme": "dark", "n": 1}
    assert store.get(("users", "alice"), "missing") is None

    found = store.search(("users",))
    assert sorted(r.namespace for r in found) == [
        ("users", "alice"),
        ("users", "bob"),
    ]
    filtered = store.search(("users",), filter={"theme": "light"})
    assert [(r.namespace, r.value) for r in filtered] == [
        (("users", "bob"), {"theme": "light", "n": 2})
    ]
    ranged = store.search(("users",), filter={"n": {"$gte": 2}})
    assert [r.key for r in ranged] == ["prefs"]
    assert ranged[0].namespace == ("users", "bob")

    assert store.list_namespaces() == [
        ("docs",),
        ("users", "alice"),
        ("users", "bob"),
    ]
    assert store.list_namespaces(prefix=("users",), max_depth=1) == [("users",)]

    # An overwrite replaces the item rather than adding a second one
    store.put(("users", "alice"), "prefs", {"theme": "solarized", "n": 3})
    assert store.get(("users", "alice"), "prefs").value["theme"] == "solarized"
    assert len(store.search(("users", "alice"))) == 1

    store.delete(("users", "alice"), "prefs")
    assert store.get(("users", "alice"), "prefs") is None
    assert store.list_namespaces() == [("docs",), ("users", "bob")]


def test_resp3_setup_backfills_documents_missing_the_sort_field(
    resp3_client: Redis, resp3_redis_url: str
) -> None:
    store = RedisStore(resp3_client)
    store.setup()
    for i in range(5):
        store.put(("ns", str(i)), "k", {"i": i})
    _strip_sort_field(resp3_redis_url)

    RedisStore(resp3_client).setup()

    raw = Redis.from_url(resp3_redis_url, decode_responses=True)
    try:
        keys = list(raw.scan_iter("store:*"))
        assert len(keys) == 5
        for key in keys:
            doc_id = raw.json().get(key, f"$.{store_base.STORE_SORT_FIELD}")
            assert doc_id == [key.split(":", 1)[1]]
    finally:
        raw.close()
    assert RedisStore(resp3_client).list_namespaces() == [
        ("ns", str(i)) for i in range(5)
    ]


def test_resp3_filtered_search_reads_past_the_first_cursor_page(
    resp3_client: Redis, resp3_redis_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each cursor read returns offset + limit documents, here 3 of the 6, so
    # finding all three even items takes more than one read.
    monkeypatch.setattr(store_base, "FILTER_READ_SIZE", 1)
    store = RedisStore(resp3_client)
    store.setup()
    for i in range(6):
        store.put(("items",), f"k{i}", {"even": i % 2 == 0, "i": i})

    results = store.search(("items",), filter={"even": True}, limit=3)
    assert sorted(r.value["i"] for r in results) == [0, 2, 4]

    # Stopping early, with documents left to read, closes the cursor
    page = store.search(("items",), filter={"even": False}, offset=1, limit=1)
    assert len(page) == 1 and page[0].value["even"] is False
    assert _open_cursors(resp3_redis_url) == 0


def test_resp3_store_index_reads_scored_and_contentless_searches(
    resp3_client: Redis,
) -> None:
    """The store's own queries never ask for scores or skip content, but
    store_index is public and redisvl's CountQuery and TextQuery do."""
    store = RedisStore(resp3_client)
    store.setup()
    store.put(("a",), "k1", {"x": 1})
    store.put(("b",), "k2", {"x": 2})

    assert store.store_index.query(CountQuery("*")) == 2

    contentless = store.store_index.search(Query("*").no_content())
    assert contentless.total == 2
    assert all(doc.id.startswith("store:") for doc in contentless.docs)

    scored = store.store_index.search(Query("@prefix:a").with_scores())
    assert scored.total == 1
    [doc] = scored.docs
    assert doc.score is not None and doc.score > 0
    assert doc.json is not None and '"key":"k1"' in doc.json


def test_filtered_search_skips_documents_that_expire_mid_query(
    resp3_client: Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RedisStore(resp3_client)
    store.setup()
    for i in range(3):
        store.put(("items",), f"k{i}", {"i": i})
    _with_expired_row(store_sync, monkeypatch)

    results = store.search(("items",), filter={"i": {"$gte": 0}})
    assert sorted(r.key for r in results) == ["k0", "k1", "k2"]


def test_filtered_search_raises_when_a_cursored_reply_has_no_cursor(
    resp3_client: Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    _skip_unless_raw_aggregate_replies(resp3_client)
    store = RedisStore(resp3_client)
    store.setup()
    store.put(("items",), "k0", {"i": 0})
    _drop_cursor_ids(store.store_index, monkeypatch)

    with pytest.raises(RedisSearchError, match="no cursor id"):
        store.search(("items",), filter={"i": 0})


def test_resp3_vector_search(resp3_client: Redis) -> None:
    store = RedisStore(resp3_client, index=_vector_index_config())
    store.setup()
    store.put(("docs",), "a", {"text": "hello world"})
    store.put(("docs",), "b", {"text": "goodbye moon"})
    store.put(("other",), "c", {"text": "hello world"})

    results = store.search(("docs",), query="hello world")
    assert [r.key for r in results][0] == "a"
    assert {r.key for r in results} == {"a", "b"}
    assert all(r.score is not None for r in results)

    store.put(("docs",), "a", {"text": "goodbye moon"})
    assert len(store.search(("docs",), query="hello")) == 2


# --- async ------------------------------------------------------------------


async def test_async_resp3_setup_put_get_search_list_and_delete(
    aresp3_client: AsyncRedis,
) -> None:
    store = AsyncRedisStore(redis_client=aresp3_client)
    await store.setup()

    await store.aput(("users", "alice"), "prefs", {"theme": "dark", "n": 1})
    await store.aput(("users", "bob"), "prefs", {"theme": "light", "n": 2})
    await store.aput(("docs",), "readme", {"title": "hello"})

    item = await store.aget(("users", "alice"), "prefs")
    assert item is not None
    assert item.value == {"theme": "dark", "n": 1}
    assert await store.aget(("users", "alice"), "missing") is None

    found = await store.asearch(("users",))
    assert sorted(r.namespace for r in found) == [
        ("users", "alice"),
        ("users", "bob"),
    ]
    filtered = await store.asearch(("users",), filter={"theme": "light"})
    assert [(r.namespace, r.value) for r in filtered] == [
        (("users", "bob"), {"theme": "light", "n": 2})
    ]
    ranged = await store.asearch(("users",), filter={"n": {"$gte": 2}})
    assert [r.namespace for r in ranged] == [("users", "bob")]

    assert await store.alist_namespaces() == [
        ("docs",),
        ("users", "alice"),
        ("users", "bob"),
    ]
    assert await store.alist_namespaces(prefix=("users",), max_depth=1) == [("users",)]

    await store.aput(("users", "alice"), "prefs", {"theme": "solarized", "n": 3})
    updated = await store.aget(("users", "alice"), "prefs")
    assert updated is not None and updated.value["theme"] == "solarized"
    assert len(await store.asearch(("users", "alice"))) == 1

    await store.adelete(("users", "alice"), "prefs")
    assert await store.aget(("users", "alice"), "prefs") is None
    assert await store.alist_namespaces() == [("docs",), ("users", "bob")]


async def test_async_resp3_setup_backfills_documents_missing_the_sort_field(
    aresp3_client: AsyncRedis, resp3_redis_url: str
) -> None:
    store = AsyncRedisStore(redis_client=aresp3_client)
    await store.setup()
    for i in range(5):
        await store.aput(("ns", str(i)), "k", {"i": i})
    _strip_sort_field(resp3_redis_url)

    await AsyncRedisStore(redis_client=aresp3_client).setup()

    raw = Redis.from_url(resp3_redis_url, decode_responses=True)
    try:
        keys = list(raw.scan_iter("store:*"))
        assert len(keys) == 5
        for key in keys:
            doc_id = raw.json().get(key, f"$.{store_base.STORE_SORT_FIELD}")
            assert doc_id == [key.split(":", 1)[1]]
    finally:
        raw.close()
    assert await AsyncRedisStore(redis_client=aresp3_client).alist_namespaces() == [
        ("ns", str(i)) for i in range(5)
    ]


async def test_async_resp3_filtered_search_reads_past_the_first_cursor_page(
    aresp3_client: AsyncRedis, resp3_redis_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_base, "FILTER_READ_SIZE", 1)
    store = AsyncRedisStore(redis_client=aresp3_client)
    await store.setup()
    for i in range(6):
        await store.aput(("items",), f"k{i}", {"even": i % 2 == 0, "i": i})

    results = await store.asearch(("items",), filter={"even": True}, limit=3)
    assert sorted(r.value["i"] for r in results) == [0, 2, 4]

    page = await store.asearch(("items",), filter={"even": False}, offset=1, limit=1)
    assert len(page) == 1 and page[0].value["even"] is False
    assert _open_cursors(resp3_redis_url) == 0


async def test_async_filtered_search_skips_documents_that_expire_mid_query(
    aresp3_client: AsyncRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AsyncRedisStore(redis_client=aresp3_client)
    await store.setup()
    for i in range(3):
        await store.aput(("items",), f"k{i}", {"i": i})
    _with_expired_row(store_async, monkeypatch)

    results = await store.asearch(("items",), filter={"i": {"$gte": 0}})
    assert sorted(r.key for r in results) == ["k0", "k1", "k2"]


async def test_async_filtered_search_raises_when_a_cursored_reply_has_no_cursor(
    aresp3_client: AsyncRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    _skip_unless_raw_aggregate_replies(aresp3_client)
    store = AsyncRedisStore(redis_client=aresp3_client)
    await store.setup()
    await store.aput(("items",), "k0", {"i": 0})
    _adrop_cursor_ids(store.store_index, monkeypatch)

    with pytest.raises(RedisSearchError, match="no cursor id"):
        await store.asearch(("items",), filter={"i": 0})


async def test_async_resp3_vector_search(aresp3_client: AsyncRedis) -> None:
    store = AsyncRedisStore(redis_client=aresp3_client, index=_vector_index_config())
    await store.setup()
    await store.aput(("docs",), "a", {"text": "hello world"})
    await store.aput(("docs",), "b", {"text": "goodbye moon"})
    await store.aput(("other",), "c", {"text": "hello world"})

    results = await store.asearch(("docs",), query="hello world")
    assert [r.key for r in results][0] == "a"
    assert {r.key for r in results} == {"a", "b"}
    assert all(r.score is not None for r in results)

    await store.aput(("docs",), "a", {"text": "goodbye moon"})
    assert len(await store.asearch(("docs",), query="hello")) == 2
