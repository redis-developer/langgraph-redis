"""Static checks for Redis factories and context managers (run with mypy)."""

from typing import TYPE_CHECKING, assert_type

if TYPE_CHECKING:
    from redis import Redis
    from redis.asyncio import Redis as AsyncRedis

    from langgraph.checkpoint.redis import RedisSaver
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver
    from langgraph.checkpoint.redis.ashallow import AsyncShallowRedisSaver
    from langgraph.checkpoint.redis.shallow import ShallowRedisSaver
    from langgraph.middleware.redis.aio import AsyncRedisMiddleware
    from langgraph.middleware.redis.base import BaseRedisMiddleware
    from langgraph.middleware.redis.composition import MiddlewareStack
    from langgraph.store.redis import RedisStore
    from langgraph.store.redis.aio import AsyncRedisStore

    class CustomShallow(ShallowRedisSaver):
        pass

    class CustomAsyncShallow(AsyncShallowRedisSaver):
        pass

    class CustomMiddleware(BaseRedisMiddleware[Redis]):
        pass

    class CustomAsyncMiddleware(AsyncRedisMiddleware[AsyncRedis]):
        pass

    class CustomStack(MiddlewareStack):
        pass

    async def check_middleware_types(
        sync: CustomMiddleware, asynchronous: CustomAsyncMiddleware, stack: CustomStack
    ) -> None:
        with sync as middleware:
            assert_type(middleware, CustomMiddleware)
        async with asynchronous as async_middleware:
            assert_type(async_middleware, CustomAsyncMiddleware)
        async with stack as entered:
            assert_type(entered, CustomStack)

    class CustomSaver(RedisSaver):
        pass

    class CustomAsyncSaver(AsyncRedisSaver):
        pass

    class CustomStore(RedisStore):
        pass

    class CustomAsyncStore(AsyncRedisStore):
        pass

    async def check_subclass_types(url: str) -> None:
        with CustomSaver.from_conn_string(url) as saver:
            assert_type(saver, CustomSaver)
        with CustomStore.from_conn_string(url) as store:
            assert_type(store, CustomStore)
        async with CustomAsyncSaver.from_conn_string(url) as async_saver:
            assert_type(async_saver, CustomAsyncSaver)
            assert_type(await async_saver.__aenter__(), CustomAsyncSaver)
        async with CustomAsyncStore.from_conn_string(url) as async_store:
            assert_type(async_store, CustomAsyncStore)
            assert_type(await async_store.__aenter__(), CustomAsyncStore)
        with CustomShallow.from_conn_string(url) as shallow:
            assert_type(shallow, CustomShallow)
        async with CustomAsyncShallow.from_conn_string(url) as async_shallow:
            assert_type(async_shallow, CustomAsyncShallow)
            assert_type(await async_shallow.__aenter__(), CustomAsyncShallow)
