from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import TracebackType
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Iterable,
    Literal,
    Optional,
    Sequence,
    cast,
)

from langgraph.store.base import (
    NOT_PROVIDED,
    GetOp,
    IndexConfig,
    Item,
    ListNamespacesOp,
    NamespacePath,
    NotProvided,
    Op,
    PutOp,
    Result,
    SearchItem,
    SearchOp,
    TTLConfig,
    ensure_embeddings,
)
from langgraph.store.base.batch import AsyncBatchedBaseStore
from redis.asyncio import Redis as AsyncRedis
from redis.asyncio.cluster import RedisCluster as AsyncRedisCluster
from redis.commands.search.aggregation import AggregateRequest, Cursor
from redis.commands.search.query import Query
from redis.exceptions import RedisClusterException, RedisError, ResponseError
from redisvl.exceptions import RedisSearchError
from redisvl.index import AsyncSearchIndex
from redisvl.query import FilterQuery, VectorQuery
from redisvl.redis.connection import RedisConnectionFactory
from redisvl.schema import StorageType
from ulid import ULID

from langgraph.checkpoint.redis.util import unwrap_connection_errors
from langgraph.store.redis.base import (
    _BACKFILL_HASH_NAMESPACE,
    REBUILD_LOCK_SECONDS,
    REBUILD_WARNING,
    REDIS_KEY_SEPARATOR,
    REINDEX_WAIT_SECONDS,
    STORE_PREFIX,
    STORE_SEARCH_PAGE_SIZE,
    STORE_SORT_FIELD,
    STORE_VECTOR_PREFIX,
    BaseRedisStore,
    RedisDocument,
    _aggregate_row_to_doc,
    _check_key,
    _check_namespace,
    _decode_ns,
    _ensure_string_or_literal,
    _filtered_search_request,
    _group_ops,
    _index_is_current,
    _indexing_done,
    _is_missing_index,
    _matches_filter,
    _matches_namespace_conditions,
    _matching_prefix_docs,
    _missing_cursor_error,
    _namespace_backfill_pattern,
    _namespace_cursor_command,
    _namespace_cursor_page,
    _namespace_to_text,
    _namespace_values,
    _rebuild_lock_name,
    _row_to_item,
    _row_to_search_item,
    _vector_conflict_error,
    _vector_field_conflicts,
    logger,
)

from ._redisvl_compat import _tag_escaper, _to_aggregate_result


async def _asearch_cleanup_candidates(index: AsyncSearchIndex, query_text: str) -> Any:
    """Return every cleanup candidate instead of Redis's default first 10."""
    query = Query(query_text).return_field("prefix")
    results = await index.search(query)
    if results.total > len(results.docs):
        results = await index.search(query.paging(0, results.total))
    return results


class AsyncRedisStore(
    BaseRedisStore[AsyncRedis, AsyncSearchIndex], AsyncBatchedBaseStore
):
    """Async Redis store with optional vector search.

    Supports standard Redis URLs (redis://), SSL (rediss://), and
    Sentinel URLs (redis+sentinel://host:26379/service_name/db).
    """

    store_index: AsyncSearchIndex
    vector_index: AsyncSearchIndex
    _owns_its_client: bool
    supports_ttl: bool = True
    # Use a different name to avoid conflicting with the base class attribute
    _async_ttl_stop_event: asyncio.Event | None = None
    _ttl_sweeper_task: asyncio.Task | None = None
    ttl_config: Optional[TTLConfig] = None
    # Whether to assume the Redis server is a cluster; None triggers auto-detection
    cluster_mode: Optional[bool] = None
    # The async store has ALWAYS written vectors as JSON documents — its
    # _batch_put_ops has no hash branch — and before this class built its own
    # schemas, the index storage type was hardcoded "json" here too. Honouring
    # index["vector_storage_type"] now would hand existing async users who set
    # "hash" a hash index over JSON data, which indexes nothing. Pinned until
    # async hash writes and an index migration exist; the sync store, which
    # does have the hash write path, keeps honouring the config.
    _vector_storage_type: Optional[str] = "json"

    def __init__(
        self,
        redis_url: Optional[str] = None,
        *,
        redis_client: Optional[AsyncRedis] = None,
        index: Optional[IndexConfig] = None,
        connection_args: Optional[dict[str, Any]] = None,
        ttl: Optional[TTLConfig] = None,
        cluster_mode: Optional[bool] = None,
        store_prefix: str = STORE_PREFIX,
        vector_prefix: str = STORE_VECTOR_PREFIX,
    ) -> None:
        """Initialize store with Redis connection and optional index config."""
        if redis_url is None and redis_client is None:
            raise ValueError("Either redis_url or redis_client must be provided")

        # Initialize base classes
        AsyncBatchedBaseStore.__init__(self)

        # Configure client first
        self.configure_client(
            redis_url=redis_url,
            redis_client=redis_client,
            connection_args=connection_args or {},
        )

        # Validate and store cluster_mode; None means auto-detect later
        if cluster_mode is not None and not isinstance(cluster_mode, bool):
            raise TypeError("cluster_mode must be a boolean or None")

        # Initialize BaseRedisStore with prefix parameters
        BaseRedisStore.__init__(
            self,
            conn=self._redis,
            index=index,
            ttl=ttl,
            cluster_mode=cluster_mode,
            store_prefix=store_prefix,
            vector_prefix=vector_prefix,
        )

    def configure_client(
        self,
        redis_url: Optional[str] = None,
        redis_client: Optional[AsyncRedis] = None,
        connection_args: Optional[dict[str, Any]] = None,
    ) -> None:
        """Configure the Redis client.

        Supports standard Redis URLs (redis://), SSL (rediss://), and
        Sentinel URLs (redis+sentinel://host:26379/service_name/db).
        """
        self._owns_its_client = redis_client is None

        if redis_client is None:
            self._redis = RedisConnectionFactory.get_async_redis_connection(
                redis_url, **(connection_args or {})
            )
        else:
            self._redis = redis_client

    async def setup(self) -> None:
        """Create the store's search indexes, or bring existing ones up to date.

        Safe to call on every start. An index created by a release before the
        namespace fields supported case-sensitive reads is rebuilt once: its
        definition is dropped and recreated, the stored items are kept, and
        this waits (up to ``REINDEX_WAIT_SECONDS``) for Redis to re-index them.
        Pause other writers to the store while that one-time rebuild runs.
        """
        # Handle embeddings in same way as sync store
        if self.index_config:
            self.embeddings = ensure_embeddings(
                self.index_config.get("embed"),
            )

        # Auto-detect cluster mode if not explicitly set
        if self.cluster_mode is None:
            await self._detect_cluster_mode()
        else:
            logger.info(
                f"Redis cluster_mode explicitly set to {self.cluster_mode}, skipping detection."
            )

        # Create indices in Redis
        self._namespace_schema_ready = False
        with unwrap_connection_errors():
            await self._create_or_rebuild_index(self.store_index)
            if self.index_config:
                await self._create_or_rebuild_index(self.vector_index)
            await self._ensure_sort_field()
            self._namespace_schema_ready = True

    async def _ensure_sort_field(self) -> None:
        """Give an index and documents from before STORE_SORT_FIELD the field.

        Adds the field to a store index created without it, waits up to
        index_ready_timeout seconds for the rescan that starts, then sets the
        field on every document that lacks it. Both steps do nothing once done,
        and this runs only from setup(), so the caller chooses when it runs and
        with which credentials. A document an older version writes after this
        has run lacks the field; list_namespaces still returns it, after the
        others and in no fixed order, and the next setup() fills it in.
        """
        search = self._redis.ft(self.store_index.name)
        if not self._index_has_field(await self.store_index.info(), STORE_SORT_FIELD):
            try:
                await search.alter_schema_add([self._sort_field_definition()])
            except ResponseError:
                # Another process may have added it first.
                info = await self.store_index.info()
                if not self._index_has_field(info, STORE_SORT_FIELD):
                    raise

        # FT.ALTER rescans existing documents in the background, and pages read
        # during the rescan can skip documents.
        deadline = time.monotonic() + self.index_ready_timeout
        while self._still_indexing(await self.store_index.info()):
            if time.monotonic() >= deadline:
                raise self._index_not_ready_error()
            await asyncio.sleep(0.05)

        attempted: set[str] = set()
        while True:
            # redis-py's annotation for the async aggregate() leaves out
            # AggregateRequest, which it accepts as the sync one does.
            request = self._missing_sort_field_request()
            reply = await search.aggregate(request)  # type: ignore[arg-type]
            rows = _to_aggregate_result(reply, request).rows
            backfill = [
                (key, doc_id)
                for key, doc_id in self._sort_field_backfill(rows)
                if key not in attempted
            ]
            if not backfill:
                self._has_sort_field = True
                return
            attempted.update(key for key, _ in backfill)
            path = f"$.{STORE_SORT_FIELD}"
            if self.cluster_mode:
                outcomes: list[Any] = []
                for key, doc_id in backfill:
                    try:
                        outcomes.append(
                            await self._redis.json().set(  # type: ignore[misc]
                                key, path, doc_id, nx=True
                            )
                        )
                    except ResponseError as e:
                        outcomes.append(e)
            else:
                pipeline = self._redis.pipeline(transaction=False)
                for key, doc_id in backfill:
                    pipeline.json().set(key, path, doc_id, nx=True)
                outcomes = await pipeline.execute(raise_on_error=False)
            for (key, _), outcome in zip(backfill, outcomes):
                # A document deleted after the search found it cannot take a
                # field; any other failure is real.
                if isinstance(outcome, Exception) and await self._redis.exists(key):
                    raise outcome

    async def _create_or_rebuild_index(self, index: AsyncSearchIndex) -> None:
        """Create ``index``, or rebuild it if an earlier release created it
        without the current namespace fields, then wait for indexing.

        The rebuild drops only the index definition (never the documents) and
        Redis re-indexes the existing documents in the background. Several
        processes may run this at once: the drop and recreate run under a Redis
        lock, after re-reading the index, so a process that saw the old index
        cannot drop one another process has just rebuilt.
        """
        outdated = await self._index_outdated(index)
        if outdated or not await index.exists():
            await self._backfill_namespace_tags(index)
        if outdated:
            # Decide again under the lock: another process may have rebuilt
            # the index while this one waited, and must not lose it.
            async with self._redis.lock(
                _rebuild_lock_name(index.name),
                timeout=REBUILD_LOCK_SECONDS,
                blocking_timeout=REINDEX_WAIT_SECONDS,
            ):
                if await self._index_outdated(index):
                    conflicts = _vector_field_conflicts(
                        await index.info(), index.schema
                    )
                    if conflicts:
                        raise _vector_conflict_error(index.name, conflicts)
                    logger.warning(REBUILD_WARNING, index.name)
                    try:
                        await index.delete(drop=False)
                    except RedisSearchError as e:
                        if not _is_missing_index(e):
                            raise
                        # Dropped by a process outside the lock; create below.
                    await self._create_index(index)
        await self._create_index(index)
        await self._wait_for_indexing(index)

    async def _backfill_namespace_tags(self, index: AsyncSearchIndex) -> None:
        """Give existing items/vectors the namespace tags before rebuilding."""
        is_hash = index.storage_type == StorageType.HASH
        async for key in self._redis.scan_iter(
            match=_namespace_backfill_pattern(index.prefix),
            count=STORE_SEARCH_PAGE_SIZE,
            _type="hash" if is_hash else "ReJSON-RL",
        ):
            if is_hash:
                prefix = await cast(
                    Awaitable[str | bytes | None], self._redis.hget(key, "prefix")
                )
                if prefix is not None:
                    prefix = prefix.decode() if isinstance(prefix, bytes) else prefix
                    values = _namespace_values(_decode_ns(prefix))
                    args = [arg for pair in values.items() for arg in pair]
                    await cast(
                        Awaitable[int],
                        self._redis.eval(_BACKFILL_HASH_NAMESPACE, 1, key, *args),
                    )
            else:
                prefixes = await cast(
                    Awaitable[Optional[list[str]]],
                    self._redis.json().get(key, "$.prefix"),
                )
                if not prefixes:
                    continue
                try:
                    for field, value in _namespace_values(
                        _decode_ns(prefixes[0])
                    ).items():
                        await cast(
                            Awaitable[Optional[bool]],
                            self._redis.json().set(key, f"$.{field}", value, nx=True),
                        )
                except ResponseError:
                    if await self._redis.exists(key):
                        raise

    async def _index_outdated(self, index: AsyncSearchIndex) -> bool:
        """Whether ``index`` exists and needs the namespace schema upgrade."""
        try:
            return await index.exists() and not _index_is_current(await index.info())
        except RedisSearchError as e:
            if not _is_missing_index(e):
                raise
            return False  # dropped by another process since exists()

    async def _create_index(self, index: AsyncSearchIndex) -> None:
        try:
            await index.create(overwrite=False)  # no-op if it already exists
        except RedisSearchError:
            # Another process created it between the exists() check and FT.CREATE.
            if not await index.exists():
                raise

    async def _wait_for_indexing(self, index: AsyncSearchIndex) -> None:
        """Wait (up to REINDEX_WAIT_SECONDS) for Redis to finish indexing the
        documents under ``index``, so the first operations see every item."""
        deadline = time.monotonic() + REINDEX_WAIT_SECONDS
        while True:
            try:
                if _indexing_done(await index.info()):
                    return
                missing = False
            except RedisSearchError as e:
                if not _is_missing_index(e):
                    raise
                missing = True  # another process is between drop and create
            if time.monotonic() > deadline:
                if missing:
                    raise RedisSearchError(
                        f"Search index {index.name!r} still does not exist "
                        f"{REINDEX_WAIT_SECONDS:.0f}s after setup() created it."
                    )
                logger.warning(
                    "Search index %r is still indexing after %.0fs; queries "
                    "may miss items until it finishes.",
                    index.name,
                    REINDEX_WAIT_SECONDS,
                )
                return
            await asyncio.sleep(0.05)

    async def _detect_cluster_mode(self) -> None:
        """Detect if the Redis client is a cluster client by inspecting its class."""
        # Determine cluster mode based on client class
        if isinstance(self._redis, AsyncRedisCluster):
            self.cluster_mode = True
            logger.info("Redis cluster client detected for AsyncRedisStore.")
        else:
            self.cluster_mode = False
            logger.info("Redis standalone client detected for AsyncRedisStore.")

    # This can't be properly typed due to covariance issues with async methods
    async def _apply_ttl_to_keys(
        self,
        main_key: str,
        related_keys: Optional[list[str]] = None,
        ttl_minutes: Optional[float] = None,
    ) -> Any:
        """Apply Redis native TTL to keys asynchronously.

        Args:
            main_key: The primary Redis key
            related_keys: Additional Redis keys that should expire at the same time
            ttl_minutes: Time-to-live in minutes
        """
        if ttl_minutes is None:
            # Check if there's a default TTL in config
            if self.ttl_config and "default_ttl" in self.ttl_config:
                ttl_minutes = self.ttl_config.get("default_ttl")

        if ttl_minutes is not None:
            ttl_seconds = int(ttl_minutes * 60)
            if self.cluster_mode:
                await self._redis.expire(main_key, ttl_seconds)
                if related_keys:
                    for key in related_keys:
                        await self._redis.expire(key, ttl_seconds)
            else:
                pipeline = self._redis.pipeline(transaction=True)

                # Set TTL for main key
                pipeline.expire(main_key, ttl_seconds)

                # Set TTL for related keys
                if related_keys:  # Check if related_keys is not None
                    for key in related_keys:
                        pipeline.expire(key, ttl_seconds)

                await pipeline.execute()

    # This can't be properly typed due to covariance issues with async methods
    async def sweep_ttl(self) -> int:  # type: ignore[override]
        """Clean up any remaining expired items.

        This is not needed with Redis native TTL, but kept for API compatibility.
        Redis automatically removes expired keys.

        Returns:
            int: Always returns 0 as Redis handles expiration automatically
        """
        return 0

    # This can't be properly typed due to covariance issues with async methods
    async def start_ttl_sweeper(  # type: ignore[override]
        self, _sweep_interval_minutes: Optional[int] = None
    ) -> None:
        """Start TTL sweeper.

        This is a no-op with Redis native TTL, but kept for API compatibility.
        Redis automatically removes expired keys.

        Args:
            _sweep_interval_minutes: Ignored parameter, kept for API compatibility
        """
        # No-op: Redis handles TTL expiration automatically
        pass

    # This can't be properly typed due to covariance issues with async methods
    async def stop_ttl_sweeper(self, _timeout: Optional[float] = None) -> bool:  # type: ignore[override]
        """Stop TTL sweeper.

        This is a no-op with Redis native TTL, but kept for API compatibility.

        Args:
            _timeout: Ignored parameter, kept for API compatibility

        Returns:
            bool: Always True as there's no sweeper to stop
        """
        # No-op: Redis handles TTL expiration automatically
        return True

    @classmethod
    @asynccontextmanager
    async def from_conn_string(
        cls,
        conn_string: str,
        *,
        index: Optional[IndexConfig] = None,
        ttl: Optional[TTLConfig] = None,
        store_prefix: str = STORE_PREFIX,
        vector_prefix: str = STORE_VECTOR_PREFIX,
    ) -> AsyncIterator[AsyncRedisStore]:
        """Create store from Redis connection string."""
        async with cls(
            redis_url=conn_string,
            index=index,
            ttl=ttl,
            store_prefix=store_prefix,
            vector_prefix=vector_prefix,
        ) as store:
            await store.setup()
            # Set client information after setup
            await store.aset_client_info()
            yield store

    def create_indexes(self) -> None:
        """Async indices over the schemas BaseRedisStore built. Called from
        BaseRedisStore.__init__, so the base never wraps this store's async
        client in a sync SearchIndex (redisvl >= 0.28 refuses that)."""
        self.store_index = AsyncSearchIndex.from_dict(
            self.store_schema, redis_client=self._redis
        )
        if self.vector_schema is not None:
            try:
                self.vector_index = AsyncSearchIndex.from_dict(
                    self.vector_schema, redis_client=self._redis
                )
            except Exception as e:
                raise ValueError(
                    f"Failed to create vector index with schema: {self.vector_schema}. Error: {str(e)}"
                ) from e

    async def __aenter__(self) -> AsyncRedisStore:
        """Async context manager enter."""
        # Client info was already set in __init__,
        # but we'll set it again here to be consistent with checkpoint code
        await self.aset_client_info()
        return self

    async def __aexit__(
        self,
        _exc_type: Optional[type[BaseException]] = None,
        _exc_value: Optional[BaseException] = None,
        _traceback: Optional[TracebackType] = None,
    ) -> None:
        """Async context manager exit."""
        # Cancel the background task created by AsyncBatchedBaseStore
        if hasattr(self, "_task") and self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

        # Close Redis connections if we own them
        if self._owns_its_client:
            await self._redis.aclose()  # type: ignore[attr-defined]
            await self._redis.connection_pool.disconnect()

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """Execute batch of operations asynchronously."""
        grouped_ops, num_ops = _group_ops(ops)
        results: list[Result] = [None] * num_ops

        self._validate_batch(grouped_ops)

        if not self._namespace_schema_ready and any(
            op_type in grouped_ops for op_type in (GetOp, SearchOp, ListNamespacesOp)
        ):
            indexes = [self.store_index]
            if self.index_config:
                indexes.append(self.vector_index)
            for index in indexes:
                self._check_namespace_schema(await index.info(), index_name=index.name)
            self._namespace_schema_ready = True

        tasks = []

        if GetOp in grouped_ops:
            tasks.append(
                self._batch_get_ops(
                    list(cast(list[tuple[int, GetOp]], grouped_ops[GetOp])), results
                )
            )

        if PutOp in grouped_ops:
            tasks.append(
                self._batch_put_ops(
                    list(cast(list[tuple[int, PutOp]], grouped_ops[PutOp]))
                )
            )

        if SearchOp in grouped_ops:
            tasks.append(
                self._batch_search_ops(
                    list(cast(list[tuple[int, SearchOp]], grouped_ops[SearchOp])),
                    results,
                )
            )

        if ListNamespacesOp in grouped_ops:
            tasks.append(
                self._batch_list_namespaces_ops(
                    list(
                        cast(
                            list[tuple[int, ListNamespacesOp]],
                            grouped_ops[ListNamespacesOp],
                        )
                    ),
                    results,
                )
            )

        await asyncio.gather(*tasks)

        return results

    # AsyncBatchedBaseStore merges the ops of concurrent calls into one abatch(),
    # which rejects the whole batch for one invalid op. These check each call
    # before its op is queued, so an invalid call fails on its own, as aput()
    # already does for LangGraph's namespace check.

    async def aget(
        self,
        namespace: tuple[str, ...],
        key: str,
        *,
        refresh_ttl: bool | None = None,
    ) -> Item | None:
        _check_namespace(namespace)
        return await super().aget(namespace, key, refresh_ttl=refresh_ttl)

    async def asearch(
        self,
        namespace_prefix: tuple[str, ...],
        /,
        *,
        query: str | None = None,
        filter: dict[str, Any] | None = None,
        limit: int = 10,
        offset: int = 0,
        refresh_ttl: bool | None = None,
    ) -> list[SearchItem]:
        _check_namespace(namespace_prefix, allow_empty=True)
        return await super().asearch(
            namespace_prefix,
            query=query,
            filter=filter,
            limit=limit,
            offset=offset,
            refresh_ttl=refresh_ttl,
        )

    async def aput(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict[str, Any],
        index: Literal[False] | list[str] | None = None,
        *,
        ttl: float | None | NotProvided = NOT_PROVIDED,
    ) -> None:
        _check_namespace(namespace)
        _check_key(namespace, key)
        await super().aput(namespace, key, value, index, ttl=ttl)

    async def adelete(self, namespace: tuple[str, ...], key: str) -> None:
        _check_namespace(namespace)
        _check_key(namespace, key)
        await super().adelete(namespace, key)

    async def alist_namespaces(
        self,
        *,
        prefix: NamespacePath | None = None,
        suffix: NamespacePath | None = None,
        max_depth: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[tuple[str, ...]]:
        for path in (prefix, suffix):
            if path is not None:
                _check_namespace(path, allow_empty=True)
        return await super().alist_namespaces(
            prefix=prefix,
            suffix=suffix,
            max_depth=max_depth,
            limit=limit,
            offset=offset,
        )

    def batch(self: AsyncRedisStore, ops: Iterable[Op]) -> list[Result]:
        """Execute batch of operations synchronously.

        Args:
            ops: Operations to execute in batch

        Returns:
            Results from batch execution

        Raises:
            asyncio.InvalidStateError: If called from the main event loop
        """
        try:
            if asyncio.get_running_loop():
                raise asyncio.InvalidStateError(
                    "Synchronous calls to AsyncRedisStore are only allowed from a "
                    "different thread. From the main thread, use the async interface."
                    "For example, use `await store.abatch(...)` or `await "
                    "store.aget(...)`"
                )
        except RuntimeError:
            pass
        return asyncio.run_coroutine_threadsafe(
            self.abatch(ops), asyncio.get_event_loop()
        ).result()

    async def _execute_namespace_cursor(
        self, request: AggregateRequest | Cursor, node: Any, *, delete: bool = False
    ) -> Any:
        if node is None and not delete:
            return await self.store_index.aggregate(request)
        command = _namespace_cursor_command(
            self.store_index.name, request, delete=delete
        )
        routing = {"target_nodes": node} if node is not None else {}
        return await self._redis.execute_command(*command, **routing)

    async def _search_all(
        self, query: FilterQuery, *, use_cursor: bool = False
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield every document in the store index that matches ``query``.

        Locally filtered listings use an aggregate cursor to reach candidates
        beyond MAXSEARCHRESULTS. Other listings use paginate(), sorted on the unique
        STORE_SORT_FIELD so pages do not repeat or skip documents. A document
        written or deleted between two pages can still shift the pages after it.
        Raises StoreSetupRequiredError on an index setup() has not given the field,
        and StoreIndexNotReadyError while the index is still indexing.
        """
        if not self._has_sort_field:
            info = await self.store_index.info()
            if not self._index_has_field(info, STORE_SORT_FIELD):
                raise self._setup_required_error()
            # Pages read while the index rescans its documents can skip some.
            if self._still_indexing(info):
                raise self._index_not_ready_error()
            self._has_sort_field = True
        if use_cursor:
            request = _filtered_search_request(
                str(query.filter), 0, STORE_SEARCH_PAGE_SIZE, load_fields=("@prefix",)
            ).dialect(2)
            node = self._namespace_cursor_node()
            cursor_id = 0
            try:
                result = await self._execute_namespace_cursor(request, node)
                while True:
                    rows, cursor_id = _namespace_cursor_page(result)
                    for row in rows:
                        yield row
                    if not cursor_id:
                        return
                    result = await self._execute_namespace_cursor(
                        Cursor(cursor_id), node
                    )
            finally:
                if cursor_id:
                    try:
                        await self._execute_namespace_cursor(
                            Cursor(cursor_id), node, delete=True
                        )
                    except (RedisError, RedisClusterException):
                        pass  # Preserve the original error; Redis also expires idle cursors.
        query.sort_by(STORE_SORT_FIELD)
        async for page in self.store_index.paginate(
            query, page_size=STORE_SEARCH_PAGE_SIZE
        ):
            for doc in page:
                yield doc

    async def _batch_get_ops(
        self,
        get_ops: Sequence[tuple[int, GetOp]],
        results: list[Result],
    ) -> None:
        """Execute GET operations in batch asynchronously."""
        refresh_keys_by_idx: dict[int, list[str]] = (
            {}
        )  # Track keys that need TTL refreshed by op index

        for query, _, namespace, items in self._get_batch_GET_ops_queries(get_ops):
            # Parse JSON from each document
            key_to_row: dict[str, tuple[dict[str, Any], str]] = {}
            # At most one document per distinct key in this chunk
            num_keys = len({key for _, key in items})
            docs = await self.store_index.query(
                FilterQuery(filter_expression=query, num_results=num_keys)
            )
            for doc in docs:
                doc_id = doc.pop("id")
                key_to_row[doc["key"]] = (doc, doc_id)

            for idx, key in items:
                if key in key_to_row:
                    data, doc_id = key_to_row[key]
                    results[idx] = _row_to_item(
                        namespace, data, deserialize_fn=self._deserialize_value
                    )

                    # Find the corresponding operation by looking it up in the operation list
                    # This is needed because idx is the index in the overall operation list
                    op_idx = None
                    for i, (local_idx, op) in enumerate(get_ops):
                        if local_idx == idx:
                            op_idx = i
                            break

                    if op_idx is not None:
                        op = get_ops[op_idx][1]
                        if hasattr(op, "refresh_ttl") and op.refresh_ttl:
                            if idx not in refresh_keys_by_idx:
                                refresh_keys_by_idx[idx] = []
                            refresh_keys_by_idx[idx].append(doc_id)

                            # Also add vector keys for the same document
                            doc_uuid = doc_id.split(":")[-1]
                            vector_key = (
                                f"{self.vector_prefix}{REDIS_KEY_SEPARATOR}{doc_uuid}"
                            )
                            refresh_keys_by_idx[idx].append(vector_key)

        # Now refresh TTLs for any keys that need it
        if refresh_keys_by_idx and self.ttl_config:
            # Get default TTL from config
            ttl_minutes = None
            if "default_ttl" in self.ttl_config:
                ttl_minutes = self.ttl_config.get("default_ttl")

            if ttl_minutes is not None:
                ttl_seconds = int(ttl_minutes * 60)
                if self.cluster_mode:
                    for keys_to_refresh in refresh_keys_by_idx.values():
                        for key in keys_to_refresh:
                            ttl = await self._redis.ttl(key)
                            if ttl > 0:
                                await self._redis.expire(key, ttl_seconds)
                else:
                    # In cluster mode, we must use transaction=False # Comment no longer relevant
                    pipeline = self._redis.pipeline(
                        transaction=True
                    )  # Assuming non-cluster or single node for now

                    for keys in refresh_keys_by_idx.values():
                        for key in keys:
                            # Only refresh TTL if the key exists and has a TTL
                            ttl = await self._redis.ttl(key)
                            if ttl > 0:  # Only refresh if key exists and has TTL
                                pipeline.expire(key, ttl_seconds)

                    await pipeline.execute()

    async def _batch_put_ops(
        self,
        put_ops: Sequence[tuple[int, PutOp]],
    ) -> None:
        """Execute PUT operations in batch asynchronously."""
        operations, embedding_request = self._prepare_batch_PUT_queries(put_ops)

        # First delete any existing documents that are being updated/deleted
        for _, op in put_ops:
            namespace = _namespace_to_text(op.namespace)
            query = f"@prefix:{namespace} @key:{{{_tag_escaper.escape(op.key)}}}"
            results = await _asearch_cleanup_candidates(self.store_index, query)

            if self.cluster_mode:
                for doc in _matching_prefix_docs(results.docs, namespace):
                    await self._redis.delete(doc.id)
                if self.index_config:
                    vector_results = await _asearch_cleanup_candidates(
                        self.vector_index, query
                    )
                    for doc_vec in _matching_prefix_docs(
                        vector_results.docs, namespace
                    ):
                        await self._redis.delete(doc_vec.id)
            else:
                pipeline = self._redis.pipeline(transaction=True)
                for doc in _matching_prefix_docs(results.docs, namespace):
                    pipeline.delete(doc.id)

                if self.index_config:
                    vector_results = await _asearch_cleanup_candidates(
                        self.vector_index, query
                    )
                    for doc_vec in _matching_prefix_docs(
                        vector_results.docs, namespace
                    ):
                        pipeline.delete(doc_vec.id)

                if (
                    pipeline.command_stack
                ):  # Check if pipeline has commands before executing
                    await pipeline.execute()

        # Now handle new document creation
        doc_ids: dict[tuple[str, str], str] = {}
        store_docs: list[RedisDocument] = []
        store_keys: list[str] = []
        ttl_tracking: dict[str, tuple[list[str], Optional[float]]] = (
            {}
        )  # Tracks keys that need TTL + their TTL values

        # Generate IDs for PUT operations
        for _, op in put_ops:
            if op.value is not None:
                generated_doc_id = str(ULID())
                namespace = _namespace_to_text(op.namespace)
                doc_ids[(namespace, op.key)] = generated_doc_id
                # Track TTL for this document if specified
                if hasattr(op, "ttl") and op.ttl is not None:
                    main_key = (
                        f"{self.store_prefix}{REDIS_KEY_SEPARATOR}{generated_doc_id}"
                    )
                    ttl_tracking[main_key] = ([], op.ttl)

        # Load store docs with explicit keys
        for doc in operations:
            store_key = (doc["prefix"], doc["key"])
            doc_id = doc_ids[store_key]
            # Remove TTL fields - they're not needed with Redis native TTL
            if "ttl_minutes" in doc:
                doc.pop("ttl_minutes", None)
            if "expires_at" in doc:
                doc.pop("expires_at", None)

            doc["doc_id"] = doc_id  # STORE_SORT_FIELD
            store_docs.append(doc)
            redis_key = f"{self.store_prefix}{REDIS_KEY_SEPARATOR}{doc_id}"
            store_keys.append(redis_key)

        if store_docs:
            if self.cluster_mode:
                # For cluster mode, load documents individually if SearchIndex.load isn't cluster-safe for batching.
                # This is a conservative approach. If redisvl's load is cluster-safe, this can be optimized.
                for i, store_doc_item in enumerate(store_docs):
                    await self.store_index.load([store_doc_item], keys=[store_keys[i]])
            else:
                await self.store_index.load(store_docs, keys=store_keys)

        # Handle vector embeddings with same IDs
        if embedding_request and self.embeddings:
            _, text_params = embedding_request
            vectors = await self.embeddings.aembed_documents(
                [text for _, _, _, text in text_params]
            )

            vector_docs: list[dict[str, Any]] = []
            vector_keys: list[str] = []
            for (ns, key, path, _), vector in zip(text_params, vectors):
                vector_key: tuple[str, str] = (ns, key)
                doc_id = doc_ids[vector_key]
                vector_docs.append(
                    {
                        "prefix": ns,
                        **_namespace_values(_decode_ns(ns)),
                        "key": key,
                        "field_name": path,
                        "embedding": (
                            vector.tolist() if hasattr(vector, "tolist") else vector
                        ),
                        "created_at": datetime.now(timezone.utc).timestamp(),
                        "updated_at": datetime.now(timezone.utc).timestamp(),
                    }
                )
                redis_vector_key = f"{self.vector_prefix}{REDIS_KEY_SEPARATOR}{doc_id}"
                vector_keys.append(redis_vector_key)

                # Add this vector key to the related keys list for TTL
                main_key = f"{self.store_prefix}{REDIS_KEY_SEPARATOR}{doc_id}"
                if main_key in ttl_tracking:
                    ttl_tracking[main_key][0].append(redis_vector_key)

            if vector_docs:
                if self.cluster_mode:
                    # Similar to store_docs, load vector docs individually in cluster mode as a precaution.
                    for i, vector_doc_item in enumerate(vector_docs):
                        await self.vector_index.load(
                            [vector_doc_item], keys=[vector_keys[i]]
                        )
                else:
                    await self.vector_index.load(vector_docs, keys=vector_keys)

        # Now apply TTLs after all documents are loaded
        for main_key, (related_keys, ttl_minutes) in ttl_tracking.items():
            await self._apply_ttl_to_keys(main_key, related_keys, ttl_minutes)

    async def _asearch_filtered(
        self, query_str: str, filter: dict[str, Any], offset: int, limit: int
    ) -> list[tuple[str, dict[str, Any]]]:
        """Return the key and document of each document matching query_str that passes filter.

        Value fields aren't part of the search index, so the filter runs client-side and
        offset and limit have to apply to the filtered documents. Returned values are
        already deserialized. The documents are read with a cursor, which reaches all
        of them, also beyond the server's FT.SEARCH limit.
        """
        matched: list[tuple[str, dict[str, Any]]] = []
        request = _filtered_search_request(query_str, offset, limit)
        res = _to_aggregate_result(await self.store_index.aggregate(request), request)
        while True:
            if res.cursor is None:
                raise _missing_cursor_error(self.store_index.name)
            for row in res.rows:
                # A document that expires while the query runs comes back as
                # an empty row
                if not row:
                    continue
                store_key, data = _aggregate_row_to_doc(row)
                value = self._deserialize_value(data.get("value", {}))
                if isinstance(value, dict) and _matches_filter(value, filter):
                    data["value"] = value
                    matched.append((store_key, data))
            cursor_id = res.cursor.cid if res.cursor else 0
            if not cursor_id:
                break
            if len(matched) >= offset + limit:
                try:
                    await self._redis.execute_command(
                        "FT.CURSOR", "DEL", self.store_index.name, cursor_id
                    )
                except RedisError:
                    pass  # The cursor expires on its own after its idle timeout
                break
            cursor = res.cursor
            res = _to_aggregate_result(await self.store_index.aggregate(cursor), cursor)
        return matched[offset : offset + limit]

    async def _batch_search_ops(
        self,
        search_ops: Sequence[tuple[int, SearchOp]],
        results: list[Result],
    ) -> None:
        """Execute search operations in batch asynchronously."""
        queries, embedding_requests = self._get_batch_search_queries(search_ops)

        # Handle vector search
        query_vectors = {}
        if embedding_requests and self.embeddings:
            vectors = await self.embeddings.aembed_documents(
                [query for _, query in embedding_requests]
            )
            query_vectors = dict(zip([idx for idx, _ in embedding_requests], vectors))

        # Process each search operation
        for (idx, op), (query_str, params, limit, offset) in zip(search_ops, queries):
            if limit == 0:
                results[idx] = []
                continue
            if op.query and idx in query_vectors:
                # Vector similarity search
                vector = query_vectors[idx]
                vector_query = VectorQuery(
                    vector=vector.tolist() if hasattr(vector, "tolist") else vector,
                    vector_field_name="embedding",
                    filter_expression=query_str,
                    return_fields=["prefix", "key", "vector_distance"],
                    num_results=offset + limit,
                )
                vector_query.paging(offset, limit)
                vector_results_docs = await self.vector_index.query(vector_query)

                # Get matching store docs
                result_map = {}

                if self.cluster_mode:
                    store_docs = []
                    for doc in vector_results_docs:
                        doc_id = (
                            doc.get("id")
                            if isinstance(doc, dict)
                            else getattr(doc, "id", None)
                        )
                        if doc_id:
                            doc_uuid = doc_id.split(":")[1]
                            store_key = (
                                f"{self.store_prefix}{REDIS_KEY_SEPARATOR}{doc_uuid}"
                            )
                            result_map[store_key] = doc
                            # Fetch individually in cluster mode
                            store_doc_item = await self._redis.json().get(store_key)  # type: ignore[misc]
                            store_docs.append(store_doc_item)
                    store_docs_raw = store_docs
                else:
                    pipeline = self._redis.pipeline(transaction=False)
                    for (
                        doc
                    ) in (
                        vector_results_docs
                    ):  # doc_vr is now an individual doc from the list
                        doc_id = (
                            doc.get("id")
                            if isinstance(doc, dict)
                            else getattr(doc, "id", None)
                        )
                        if doc_id:
                            doc_uuid = doc_id.split(":")[1]
                            store_key = (
                                f"{self.store_prefix}{REDIS_KEY_SEPARATOR}{doc_uuid}"
                            )
                            result_map[store_key] = doc
                            pipeline.json().get(store_key)
                    store_docs_raw = await pipeline.execute()

                # Process results maintaining order and applying filters
                items = []
                refresh_keys = []  # Track keys that need TTL refreshed
                store_docs_iter = iter(store_docs_raw)

                for store_key in result_map.keys():
                    store_doc = next(store_docs_iter, None)
                    if store_doc:
                        vector_result = result_map[store_key]
                        # Get vector_distance from original search result
                        dist = (
                            vector_result.get("vector_distance")
                            if isinstance(vector_result, dict)
                            else getattr(vector_result, "vector_distance", 0)
                        )
                        # Convert to similarity score
                        score = (1.0 - float(dist)) if dist is not None else 0.0
                        # Ensure store_doc is a dictionary before trying to assign to it
                        if not isinstance(store_doc, dict):
                            try:
                                store_doc = json.loads(
                                    store_doc
                                )  # Attempt to parse if it's a JSON string
                            except (json.JSONDecodeError, TypeError):
                                logger.error(f"Failed to parse store_doc: {store_doc}")
                                continue  # Skip this problematic document

                        if isinstance(
                            store_doc, dict
                        ):  # Check again after potential parsing
                            store_doc["vector_distance"] = dist
                        else:
                            # if still not a dict, this means it's a problematic entry
                            logger.error(
                                f"store_doc is not a dict after parsing attempt: {store_doc}"
                            )
                            continue

                        item = _row_to_search_item(
                            _decode_ns(store_doc["prefix"]),
                            store_doc,
                            score=score,
                            deserialize_fn=self._deserialize_value,
                        )
                        # Filter the decoded user value, not its storage wrapper.
                        if op.filter and (
                            not isinstance(item.value, dict)
                            or not _matches_filter(item.value, op.filter)
                        ):
                            continue

                        # If refresh_ttl is true, add to list for refreshing
                        if op.refresh_ttl:
                            refresh_keys.append(store_key)
                            # Also find associated vector keys with same ID
                            doc_id = store_key.split(":")[-1]
                            vector_key = (
                                f"{self.vector_prefix}{REDIS_KEY_SEPARATOR}{doc_id}"
                            )
                            refresh_keys.append(vector_key)

                        items.append(item)

                # Refresh TTL if requested
                if op.refresh_ttl and refresh_keys and self.ttl_config:
                    # Get default TTL from config
                    ttl_minutes = None
                    if "default_ttl" in self.ttl_config:
                        ttl_minutes = self.ttl_config.get("default_ttl")

                    if ttl_minutes is not None:
                        ttl_seconds = int(ttl_minutes * 60)
                        if self.cluster_mode:
                            for key in refresh_keys:
                                ttl = await self._redis.ttl(key)
                                if ttl > 0:
                                    await self._redis.expire(key, ttl_seconds)
                        else:
                            pipeline = self._redis.pipeline(transaction=True)
                            for key in refresh_keys:
                                # Only refresh TTL if the key exists and has a TTL
                                ttl = await self._redis.ttl(key)
                                if ttl > 0:  # Only refresh if key exists and has TTL
                                    pipeline.expire(key, ttl_seconds)
                            if pipeline.command_stack:
                                await pipeline.execute()

                results[idx] = items

            else:
                # Regular search
                if op.filter:
                    docs = await self._asearch_filtered(
                        query_str, op.filter, offset, limit
                    )
                else:
                    # Without a filter, Redis applies offset and limit directly
                    res = await self.store_index.search(
                        Query(query_str).paging(offset, limit)
                    )
                    docs = [(doc.id, json.loads(doc.json)) for doc in res.docs]
                items = []
                refresh_keys = []  # Track keys that need TTL refreshed

                for store_key, data in docs:
                    # Filtered documents already carry decoded values.
                    item = _row_to_search_item(
                        _decode_ns(data["prefix"]),
                        data,
                        deserialize_fn=None if op.filter else self._deserialize_value,
                    )
                    # If refresh_ttl is true, add the key to refresh list
                    if op.refresh_ttl:
                        refresh_keys.append(store_key)
                        # Also find associated vector keys with same ID
                        doc_id = store_key.split(":")[-1]
                        vector_key = (
                            f"{self.vector_prefix}{REDIS_KEY_SEPARATOR}{doc_id}"
                        )
                        refresh_keys.append(vector_key)

                    items.append(item)

                # Refresh TTL if requested
                if op.refresh_ttl and refresh_keys and self.ttl_config:
                    # Get default TTL from config
                    ttl_minutes = None
                    if "default_ttl" in self.ttl_config:
                        ttl_minutes = self.ttl_config.get("default_ttl")

                    if ttl_minutes is not None:
                        ttl_seconds = int(ttl_minutes * 60)
                        if self.cluster_mode:
                            for key in refresh_keys:
                                ttl = await self._redis.ttl(key)
                                if ttl > 0:
                                    await self._redis.expire(key, ttl_seconds)
                        else:
                            pipeline = self._redis.pipeline(transaction=True)
                            for key in refresh_keys:
                                # Only refresh TTL if the key exists and has a TTL
                                ttl = await self._redis.ttl(key)
                                if ttl > 0:  # Only refresh if key exists and has TTL
                                    pipeline.expire(key, ttl_seconds)
                            if pipeline.command_stack:
                                await pipeline.execute()

                results[idx] = items

    async def _batch_list_namespaces_ops(
        self,
        list_ops: Sequence[tuple[int, ListNamespacesOp]],
        results: list[Result],
    ) -> None:
        """Execute list namespaces operations in batch."""
        for (idx, op), (base_query, use_cursor) in zip(
            list_ops, self._get_batch_list_namespaces_queries(list_ops)
        ):

            # Execute search with return_fields=["prefix"] to get just namespaces
            query = FilterQuery(filter_expression=base_query, return_fields=["prefix"])

            # Extract unique namespaces
            namespaces = set()
            async for doc in self._search_all(query, use_cursor=use_cursor):
                if doc.get("prefix") is not None:
                    ns = _decode_ns(doc["prefix"])
                    if not _matches_namespace_conditions(ns, op.match_conditions):
                        continue
                    # Apply max_depth if specified
                    if op.max_depth is not None:
                        ns = ns[: op.max_depth]
                    namespaces.add(ns)

            # Sort and apply pagination
            sorted_namespaces = sorted(namespaces)
            if op.limit or op.offset:
                offset = op.offset or 0
                limit = op.limit or 10
                sorted_namespaces = sorted_namespaces[offset : offset + limit]

            results[idx] = sorted_namespaces

    # We don't need _run_background_tasks anymore as AsyncBatchedBaseStore provides this
