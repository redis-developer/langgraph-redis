"""Items with several embedded texts: a list of fields, or a field like ``tags[*]``."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.embeddings import Embeddings
from langgraph.store.memory import InMemoryStore
from redis import Redis

from langgraph.store.redis import AsyncRedisStore, RedisStore

NAMESPACE = ("docs",)
WORDS = ("red", "blue", "cat", "dog", "fish")
ITEMS: dict[str, dict[str, Any]] = {
    "a": {"title": "red cat", "body": "fish", "tags": ["blue", "dog", "red fish"]},
    "b": {"title": "dog", "body": "blue dog", "tags": ["blue"]},
    "c": {"title": "fish fish cat", "body": "red", "tags": []},
}


class WordEmbeddings(Embeddings):
    """Counts of a few words, so that equal texts have similarity 1."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[text.split().count(word) + 0.01 for word in WORDS] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def _index(*fields: str) -> dict[str, Any]:
    return {"dims": len(WORDS), "embed": WordEmbeddings(), "fields": list(fields)}


def _hits(items: Any) -> dict[str, Any]:
    return {item.key: pytest.approx(item.score, abs=1e-4) for item in items}


@pytest.mark.parametrize("cluster_mode", [False, True])
@pytest.mark.parametrize("storage", ["json", "hash"])
@pytest.mark.parametrize("query", ["red cat", "fish", "blue dog", "dog", "red fish"])
def test_every_text_is_searchable(
    redis_url: str, query: str, storage: str, cluster_mode: bool
) -> None:
    index = _index("title", "body", "tags[*]")
    expected = InMemoryStore(index=index)
    index["vector_storage_type"] = storage
    with RedisStore.from_conn_string(redis_url, index=index) as store:
        store.setup()
        store.cluster_mode = cluster_mode
        for key, value in ITEMS.items():
            store.put(NAMESPACE, key, value)
            expected.put(NAMESPACE, key, value)

        hits = store.search(NAMESPACE, query=query)

        assert _hits(hits) == {
            item.key: item.score for item in expected.search(NAMESPACE, query=query)
        }
        assert [hit.score for hit in hits] == sorted(
            (hit.score for hit in hits), reverse=True
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("cluster_mode", [False, True])
@pytest.mark.parametrize("query", ["red cat", "fish", "blue dog", "dog", "red fish"])
async def test_async_every_text_is_searchable(
    redis_url: str, query: str, cluster_mode: bool
) -> None:
    index = _index("title", "body", "tags[*]")
    expected = InMemoryStore(index=index)
    async with AsyncRedisStore.from_conn_string(redis_url, index=index) as store:
        await store.setup()
        store.cluster_mode = cluster_mode
        for key, value in ITEMS.items():
            await store.aput(NAMESPACE, key, value)
            expected.put(NAMESPACE, key, value)

        hits = await store.asearch(NAMESPACE, query=query)

        assert _hits(hits) == {
            item.key: item.score for item in expected.search(NAMESPACE, query=query)
        }


def _many_tags(number: int) -> dict[str, Any]:
    """The lower the number, the closer the item's tags are to "red"."""
    return {"tags": ["red" + " cat" * number] * 20}


def test_limit_and_offset_count_items(redis_url: str) -> None:
    with RedisStore.from_conn_string(redis_url, index=_index("tags[*]")) as store:
        store.setup()
        for number in range(6):
            store.put(NAMESPACE, str(number), _many_tags(number))

        def search(limit: int, offset: int) -> list[str]:
            hits = store.search(NAMESPACE, query="red", limit=limit, offset=offset)
            return [hit.key for hit in hits]

        assert search(4, 0) == ["0", "1", "2", "3"]
        assert search(2, 3) == ["3", "4"]
        assert search(10, 4) == ["4", "5"]


@pytest.mark.asyncio
async def test_async_limit_and_offset_count_items(redis_url: str) -> None:
    async with AsyncRedisStore.from_conn_string(
        redis_url, index=_index("tags[*]")
    ) as store:
        await store.setup()
        for number in range(6):
            await store.aput(NAMESPACE, str(number), _many_tags(number))

        async def search(limit: int, offset: int) -> list[str]:
            hits = await store.asearch(
                NAMESPACE, query="red", limit=limit, offset=offset
            )
            return [hit.key for hit in hits]

        assert await search(4, 0) == ["0", "1", "2", "3"]
        assert await search(2, 3) == ["3", "4"]
        assert await search(10, 4) == ["4", "5"]


def _expire_soon(client: Redis) -> None:
    for key in client.scan_iter("store*:*"):
        client.expire(key, 30)


def _ttls(client: Redis) -> list[int]:
    return [client.ttl(key) for key in client.scan_iter("store*:*")]


READS = ["get", "search", "vector_search"]


@pytest.mark.parametrize("cluster_mode", [False, True])
@pytest.mark.parametrize("read", READS)
def test_vectors_live_as_long_as_their_item(
    redis_url: str, client: Redis, read: str, cluster_mode: bool
) -> None:
    with RedisStore.from_conn_string(
        redis_url,
        index=_index("title", "tags[*]"),
        ttl={"default_ttl": 10, "refresh_on_read": True},
    ) as store:
        store.setup()
        store.cluster_mode = cluster_mode
        store.put(NAMESPACE, "a", ITEMS["a"])
        assert len(_ttls(client)) == 5  # The item, its title and three tags
        assert min(_ttls(client)) > 500

        _expire_soon(client)
        if read == "get":
            store.get(NAMESPACE, "a")
        else:
            store.search(NAMESPACE, query="red" if read == "vector_search" else None)
        assert min(_ttls(client)) > 500

        store.put(NAMESPACE, "a", {"title": "dog", "tags": []})
        assert len(_ttls(client)) == 2
        store.put(NAMESPACE, "a", ITEMS["a"])
        store.delete(NAMESPACE, "a")
        assert _ttls(client) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("cluster_mode", [False, True])
@pytest.mark.parametrize("read", READS)
async def test_async_vectors_live_as_long_as_their_item(
    redis_url: str, client: Redis, read: str, cluster_mode: bool
) -> None:
    async with AsyncRedisStore.from_conn_string(
        redis_url,
        index=_index("title", "tags[*]"),
        ttl={"default_ttl": 10, "refresh_on_read": True},
    ) as store:
        await store.setup()
        store.cluster_mode = cluster_mode
        await store.aput(NAMESPACE, "a", ITEMS["a"])
        assert len(_ttls(client)) == 5  # The item, its title and three tags
        assert min(_ttls(client)) > 500

        _expire_soon(client)
        if read == "get":
            await store.aget(NAMESPACE, "a")
        else:
            query = "red" if read == "vector_search" else None
            await store.asearch(NAMESPACE, query=query)
        assert min(_ttls(client)) > 500

        await store.aput(NAMESPACE, "a", {"title": "dog", "tags": []})
        assert len(_ttls(client)) == 2
        await store.aput(NAMESPACE, "a", ITEMS["a"])
        await store.adelete(NAMESPACE, "a")
        assert _ttls(client) == []
