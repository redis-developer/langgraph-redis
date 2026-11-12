"""Integration tests: store reads must not be truncated by RediSearch's default
``LIMIT 0 10``.

FT.SEARCH returns at most 10 documents unless the query sets a limit. Store
operations that need every matching document (batched GETs, namespace
listing) must therefore ask for all of them.
"""

from typing import AsyncIterator, Iterator

import pytest
from langgraph.store.base import GetOp
from redis import Redis
from testcontainers.redis import RedisContainer

from langgraph.store.redis import AsyncRedisStore, RedisStore

# Comfortably more than RediSearch's default page size of 10.
N = 25


@pytest.fixture(scope="module")
def paging_redis_url() -> Iterator[str]:
    """A Redis 8 container owned by this module."""
    container = RedisContainer("redis:8")
    container.start()
    try:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(6379)
        yield f"redis://{host}:{port}"
    finally:
        container.stop()


@pytest.fixture
def clean_redis_url(paging_redis_url: str) -> str:
    """Give every test an empty database so namespace listings are exact."""
    client = Redis.from_url(paging_redis_url)
    try:
        client.flushall()
    finally:
        client.close()
    return paging_redis_url


@pytest.fixture
def sync_store(clean_redis_url: str) -> Iterator[RedisStore]:
    with RedisStore.from_conn_string(clean_redis_url) as store:
        store.setup()
        yield store


@pytest.fixture
async def async_store(clean_redis_url: str) -> AsyncIterator[AsyncRedisStore]:
    async with AsyncRedisStore.from_conn_string(clean_redis_url) as store:
        await store.setup()
        yield store


def test_batch_get_returns_every_key_in_one_namespace(sync_store: RedisStore) -> None:
    ns = ("users", "alice")
    for i in range(N):
        sync_store.put(ns, f"k{i}", {"i": i})

    results = sync_store.batch([GetOp(ns, f"k{i}") for i in range(N)])

    assert [r.value["i"] if r else None for r in results] == list(range(N))
    assert all(r is not None and r.key == f"k{i}" for i, r in enumerate(results))


def test_batch_get_with_ttl_refresh_returns_every_key(clean_redis_url: str) -> None:
    ttl = {"default_ttl": 10, "refresh_on_read": True}
    with RedisStore.from_conn_string(clean_redis_url, ttl=ttl) as store:
        store.setup()
        ns = ("ttl",)
        for i in range(N):
            store.put(ns, f"k{i}", {"i": i})

        results = store.batch([GetOp(ns, f"k{i}", refresh_ttl=True) for i in range(N)])

        assert [r.value["i"] if r else None for r in results] == list(range(N))


def test_batch_get_across_namespaces_returns_every_key(
    sync_store: RedisStore,
) -> None:
    namespaces = [("alpha",), ("beta", "gamma")]
    for ns in namespaces:
        for i in range(N):
            sync_store.put(ns, f"k{i}", {"ns": list(ns), "i": i})

    ops = [GetOp(ns, f"k{i}") for ns in namespaces for i in range(N)]
    results = sync_store.batch(ops)

    assert all(r is not None for r in results)
    for op, r in zip(ops, results):
        assert r is not None
        assert r.namespace == op.namespace
        assert r.key == op.key
        assert tuple(r.value["ns"]) == op.namespace


def test_batch_get_missing_keys_still_return_none(sync_store: RedisStore) -> None:
    ns = ("sparse",)
    for i in range(0, N, 2):
        sync_store.put(ns, f"k{i}", {"i": i})

    results = sync_store.batch([GetOp(ns, f"k{i}") for i in range(N)])

    for i, r in enumerate(results):
        if i % 2 == 0:
            assert r is not None and r.value == {"i": i}
        else:
            assert r is None


def test_list_namespaces_sees_every_namespace(sync_store: RedisStore) -> None:
    expected = [("org", f"team{i:02d}") for i in range(N)]
    for ns in expected:
        sync_store.put(ns, "doc", {"v": 1})

    assert sync_store.list_namespaces() == expected
    assert sync_store.list_namespaces(prefix=("org",)) == expected


def test_list_namespaces_not_hidden_by_crowded_namespace(
    sync_store: RedisStore,
) -> None:
    """A namespace with many items must not crowd others out of the listing."""
    for i in range(N):
        sync_store.put(("crowded",), f"k{i}", {"i": i})
    sync_store.put(("quiet",), "only", {"v": 1})

    assert sync_store.list_namespaces() == [("crowded",), ("quiet",)]


def test_list_namespaces_paginates_over_all_namespaces(
    sync_store: RedisStore,
) -> None:
    expected = [(f"ns{i:02d}",) for i in range(N)]
    for ns in expected:
        sync_store.put(ns, "doc", {"v": 1})

    assert sync_store.list_namespaces(limit=5, offset=20) == expected[20:25]


async def test_async_batch_get_returns_every_key_in_one_namespace(
    async_store: AsyncRedisStore,
) -> None:
    ns = ("users", "alice")
    for i in range(N):
        await async_store.aput(ns, f"k{i}", {"i": i})

    results = await async_store.abatch([GetOp(ns, f"k{i}") for i in range(N)])

    assert [r.value["i"] if r else None for r in results] == list(range(N))


async def test_async_batch_get_with_ttl_refresh_returns_every_key(
    clean_redis_url: str,
) -> None:
    ttl = {"default_ttl": 10, "refresh_on_read": True}
    async with AsyncRedisStore.from_conn_string(clean_redis_url, ttl=ttl) as store:
        await store.setup()
        ns = ("ttl",)
        for i in range(N):
            await store.aput(ns, f"k{i}", {"i": i})

        results = await store.abatch(
            [GetOp(ns, f"k{i}", refresh_ttl=True) for i in range(N)]
        )

        assert [r.value["i"] if r else None for r in results] == list(range(N))


async def test_async_batch_get_across_namespaces_returns_every_key(
    async_store: AsyncRedisStore,
) -> None:
    namespaces = [("alpha",), ("beta", "gamma")]
    for ns in namespaces:
        for i in range(N):
            await async_store.aput(ns, f"k{i}", {"ns": list(ns), "i": i})

    ops = [GetOp(ns, f"k{i}") for ns in namespaces for i in range(N)]
    results = await async_store.abatch(ops)

    for op, r in zip(ops, results):
        assert r is not None
        assert r.namespace == op.namespace
        assert r.key == op.key


async def test_async_list_namespaces_sees_every_namespace(
    async_store: AsyncRedisStore,
) -> None:
    expected = [("org", f"team{i:02d}") for i in range(N)]
    for ns in expected:
        await async_store.aput(ns, "doc", {"v": 1})

    assert await async_store.alist_namespaces() == expected
    assert await async_store.alist_namespaces(prefix=("org",)) == expected


async def test_async_list_namespaces_not_hidden_by_crowded_namespace(
    async_store: AsyncRedisStore,
) -> None:
    for i in range(N):
        await async_store.aput(("crowded",), f"k{i}", {"i": i})
    await async_store.aput(("quiet",), "only", {"v": 1})

    assert await async_store.alist_namespaces() == [("crowded",), ("quiet",)]


def _crowd_out_with_duplicates(client: Redis, ns: tuple[str, ...]) -> None:
    """Write duplicate store documents directly so a GET over-matches.

    Each item gets one copy and ``k0`` gets N more. A batched GET for
    ``k0``..``k{N-1}`` then matches about 3N documents for N keys. FT.SEARCH
    scores a key matched by many documents lower, so the copies of
    ``k1``..``k{N-1}`` fill a page sized to the number of keys and ``k0``
    falls off it unless the store fetches every match.
    """
    prefix = ".".join(ns)
    docs = {}
    for raw_key in client.scan_iter(match="store:*"):
        doc = client.json().get(raw_key)
        if doc and doc.get("prefix") == prefix:
            docs[doc["key"]] = doc
    assert len(docs) == N
    for key, doc in docs.items():
        client.json().set(f"store:dup-{key}", "$", doc)
    for i in range(N):
        client.json().set(f"store:dup-k0-{i}", "$", docs["k0"])


def test_batch_get_survives_more_matches_than_requested_keys(
    sync_store: RedisStore, clean_redis_url: str
) -> None:
    """Every requested key is returned even when extra documents match.

    Duplicate documents for one key can exist, for example after concurrent
    puts. They must not push other keys out of the result.
    """
    ns = ("dupes",)
    for i in range(N):
        sync_store.put(ns, f"k{i}", {"i": i})
    client = Redis.from_url(clean_redis_url)
    try:
        _crowd_out_with_duplicates(client, ns)
    finally:
        client.close()

    results = sync_store.batch([GetOp(ns, f"k{i}") for i in range(N)])

    assert [r.value["i"] if r else None for r in results] == list(range(N))


async def test_async_batch_get_survives_more_matches_than_requested_keys(
    async_store: AsyncRedisStore, clean_redis_url: str
) -> None:
    ns = ("dupes",)
    for i in range(N):
        await async_store.aput(ns, f"k{i}", {"i": i})
    client = Redis.from_url(clean_redis_url)
    try:
        _crowd_out_with_duplicates(client, ns)
    finally:
        client.close()

    results = await async_store.abatch([GetOp(ns, f"k{i}") for i in range(N)])

    assert [r.value["i"] if r else None for r in results] == list(range(N))


@pytest.fixture
def low_search_result_cap(clean_redis_url: str) -> Iterator[None]:
    """Lower search-max-search-results to 10 for one test, then restore it.

    10 is the lowest cap at which puts still work, since their lookups use
    FT.SEARCH's default LIMIT of 10.
    """
    client = Redis.from_url(clean_redis_url)
    try:
        original = client.config_get("search-max-search-results")[
            "search-max-search-results"
        ]
        client.config_set("search-max-search-results", 10)
        yield
    finally:
        client.config_set("search-max-search-results", original)
        client.close()


@pytest.mark.usefixtures("low_search_result_cap")
def test_list_namespaces_not_bound_by_search_result_cap(
    sync_store: RedisStore,
) -> None:
    """Listing more namespaces than search-max-search-results still works."""
    expected = [(f"ns{i:02d}",) for i in range(N)]
    for ns in expected:
        sync_store.put(ns, "doc", {"v": 1})

    assert sync_store.list_namespaces() == expected


@pytest.mark.usefixtures("low_search_result_cap")
async def test_async_list_namespaces_not_bound_by_search_result_cap(
    async_store: AsyncRedisStore,
) -> None:
    expected = [(f"ns{i:02d}",) for i in range(N)]
    for ns in expected:
        await async_store.aput(ns, "doc", {"v": 1})

    assert await async_store.alist_namespaces() == expected


async def test_async_list_namespaces_paginates_over_all_namespaces(
    async_store: AsyncRedisStore,
) -> None:
    expected = [(f"ns{i:02d}",) for i in range(N)]
    for ns in expected:
        await async_store.aput(ns, "doc", {"v": 1})

    assert await async_store.alist_namespaces(limit=5, offset=20) == expected[20:25]


async def test_async_batch_get_missing_keys_still_return_none(
    async_store: AsyncRedisStore,
) -> None:
    ns = ("sparse",)
    for i in range(0, N, 2):
        await async_store.aput(ns, f"k{i}", {"i": i})

    results = await async_store.abatch([GetOp(ns, f"k{i}") for i in range(N)])

    for i, r in enumerate(results):
        if i % 2 == 0:
            assert r is not None and r.value == {"i": i}
        else:
            assert r is None
