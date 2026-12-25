"""A put whose embedding call fails leaves the stored item as it was."""

from __future__ import annotations

from typing import Any

import pytest
from redis import Redis

from langgraph.store.redis import AsyncRedisStore, RedisStore
from tests.embed_test_utils import CharacterEmbeddings

NAMESPACE = ("docs",)
OLD = {"text": "old"}
NEW = {"text": "new"}


class FlakyEmbeddings(CharacterEmbeddings):
    """Embeddings from a service that can be down."""

    down = False

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.down:
            raise ConnectionError("embedding service is down")
        return super().embed_documents(texts)


def _index(embeddings: FlakyEmbeddings) -> dict[str, Any]:
    return {"dims": embeddings.dims, "embed": embeddings, "fields": ["text"]}


def _ttls(client: Redis) -> list[int]:
    """The remaining seconds of every item and vector, -1 for one that never expires."""
    return [client.ttl(key) for key in sorted(client.scan_iter("store*:*"))]


@pytest.mark.parametrize("cluster_mode", [False, True])
def test_failed_embedding_keeps_the_item(
    redis_url: str, client: Redis, cluster_mode: bool
) -> None:
    embeddings = FlakyEmbeddings(dims=4)
    with RedisStore.from_conn_string(redis_url, index=_index(embeddings)) as store:
        store.setup()
        store.cluster_mode = cluster_mode
        store.put(NAMESPACE, "a", OLD, ttl=5)
        before = store.get(NAMESPACE, "a")

        embeddings.down = True
        with pytest.raises(ConnectionError):
            store.put(NAMESPACE, "a", NEW, ttl=5)
        with pytest.raises(ConnectionError):
            store.put(NAMESPACE, "b", NEW, ttl=5)
        embeddings.down = False

        assert store.get(NAMESPACE, "a") == before
        assert store.get(NAMESPACE, "b") is None
        hits = store.search(NAMESPACE, query="old")
        assert [(hit.key, hit.value) for hit in hits] == [("a", OLD)]
        assert len(_ttls(client)) == 2
        assert all(0 < ttl <= 300 for ttl in _ttls(client))


@pytest.mark.asyncio
@pytest.mark.parametrize("cluster_mode", [False, True])
async def test_async_failed_embedding_keeps_the_item(
    redis_url: str, client: Redis, cluster_mode: bool
) -> None:
    embeddings = FlakyEmbeddings(dims=4)
    async with AsyncRedisStore.from_conn_string(
        redis_url, index=_index(embeddings)
    ) as store:
        await store.setup()
        store.cluster_mode = cluster_mode
        await store.aput(NAMESPACE, "a", OLD, ttl=5)
        before = await store.aget(NAMESPACE, "a")

        embeddings.down = True
        with pytest.raises(ConnectionError):
            await store.aput(NAMESPACE, "a", NEW, ttl=5)
        with pytest.raises(ConnectionError):
            await store.aput(NAMESPACE, "b", NEW, ttl=5)
        embeddings.down = False

        assert await store.aget(NAMESPACE, "a") == before
        assert await store.aget(NAMESPACE, "b") is None
        hits = await store.asearch(NAMESPACE, query="old")
        assert [(hit.key, hit.value) for hit in hits] == [("a", OLD)]
        assert len(_ttls(client)) == 2
        assert all(0 < ttl <= 300 for ttl in _ttls(client))
