"""Custom vector prefixes may span several Redis key components."""

import pytest

from langgraph.store.redis import AsyncRedisStore, RedisStore
from tests.embed_test_utils import CharacterEmbeddings


@pytest.mark.parametrize("prefix", ["vectors", "app:tenant:vectors"])
@pytest.mark.parametrize("cluster_mode", [False, True])
def test_vector_search_with_custom_prefix(
    redis_url: str, prefix: str, cluster_mode: bool
) -> None:
    index = {"dims": 16, "embed": CharacterEmbeddings(dims=16), "fields": ["text"]}
    with RedisStore.from_conn_string(
        redis_url, index=index, store_prefix="app:records", vector_prefix=prefix
    ) as store:
        store.setup()
        store.put(("memories",), "preference", {"text": "tea"})
        assert store.get(("memories",), "preference") is not None

        # Exercise both the direct and the pipelined document lookup.
        store.cluster_mode = cluster_mode
        hits = store.search(("memories",), query="tea")
        assert [(hit.key, hit.value) for hit in hits] == [
            ("preference", {"text": "tea"})
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["vectors", "app:tenant:vectors"])
@pytest.mark.parametrize("cluster_mode", [False, True])
async def test_async_vector_search_with_custom_prefix(
    redis_url: str, prefix: str, cluster_mode: bool
) -> None:
    index = {"dims": 16, "embed": CharacterEmbeddings(dims=16), "fields": ["text"]}
    async with AsyncRedisStore.from_conn_string(
        redis_url, index=index, store_prefix="app:records", vector_prefix=prefix
    ) as store:
        await store.aput(("memories",), "preference", {"text": "tea"})
        assert await store.aget(("memories",), "preference") is not None

        store.cluster_mode = cluster_mode
        hits = await store.asearch(("memories",), query="tea")
        assert [(hit.key, hit.value) for hit in hits] == [
            ("preference", {"text": "tea"})
        ]
