"""Synchronous Redis store implementation."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator, Optional, Sequence, cast

from langgraph.store.base import (
    BaseStore,
    GetOp,
    IndexConfig,
    ListNamespacesOp,
    Op,
    PutOp,
    Result,
    SearchOp,
    TTLConfig,
)
from redis import Redis
from redis.cluster import RedisCluster as SyncRedisCluster
from redis.commands.search.aggregation import AggregateRequest, Cursor
from redis.commands.search.query import Query
from redis.exceptions import RedisClusterException, RedisError, ResponseError
from redisvl.exceptions import RedisSearchError
from redisvl.index import SearchIndex
from redisvl.query import FilterQuery, VectorQuery
from redisvl.redis.connection import RedisConnectionFactory
from redisvl.schema import StorageType
from ulid import ULID

from langgraph.checkpoint.redis.util import unwrap_connection_errors
from langgraph.store.redis.aio import AsyncRedisStore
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
    StoreIndexNotReadyError,
    StoreSetupRequiredError,
    _aggregate_row_to_doc,
    _decode_ns,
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
    _search_cleanup_candidates,
    _vector_conflict_error,
    _vector_field_conflicts,
)

from ._redisvl_compat import _tag_escaper, _to_aggregate_result

logger = logging.getLogger(__name__)


def _convert_redis_score_to_similarity(score: float, distance_type: str) -> float:
    """Convert Redis vector distance to similarity score."""
    if distance_type == "cosine":
        # Redis returns cosine distance (1 - cosine_similarity)
        # Convert back to similarity
        return 1.0 - score
    elif distance_type == "l2":
        # For L2, smaller distance means more similar
        # Use a simple exponential decay
        return math.exp(-score)
    elif distance_type == "inner_product":
        # For inner product, Redis already returns what we want
        return score
    return score


class RedisStore(BaseStore, BaseRedisStore[Redis, SearchIndex]):
    """Redis-backed store with optional vector search.

    Provides synchronous operations for storing and retrieving data with optional
    vector similarity search support.

    Supports standard Redis URLs (redis://), SSL (rediss://), and
    Sentinel URLs (redis+sentinel://host:26379/service_name/db).
    """

    # Enable TTL support
    supports_ttl = True
    ttl_config: Optional[TTLConfig] = None

    def __init__(
        self,
        conn: Redis,
        *,
        index: Optional[IndexConfig] = None,
        ttl: Optional[TTLConfig] = None,
        cluster_mode: Optional[bool] = None,
        store_prefix: str = STORE_PREFIX,
        vector_prefix: str = STORE_VECTOR_PREFIX,
    ) -> None:
        BaseStore.__init__(self)
        BaseRedisStore.__init__(
            self,
            conn,
            index=index,
            ttl=ttl,
            cluster_mode=cluster_mode,
            store_prefix=store_prefix,
            vector_prefix=vector_prefix,
        )
        # Set client info for monitoring (sync store can call this safely)
        self.set_client_info()
        # Detection will happen in setup()

    @classmethod
    @contextmanager
    def from_conn_string(
        cls,
        conn_string: str,
        *,
        index: Optional[IndexConfig] = None,
        ttl: Optional[TTLConfig] = None,
        store_prefix: str = STORE_PREFIX,
        vector_prefix: str = STORE_VECTOR_PREFIX,
    ) -> Iterator[RedisStore]:
        """Create store from Redis connection string."""
        client = None
        try:
            client = RedisConnectionFactory.get_redis_connection(conn_string)
            store = cls(
                client,
                index=index,
                ttl=ttl,
                store_prefix=store_prefix,
                vector_prefix=vector_prefix,
            )
            # Client info is set in __init__, but set it again here to ensure
            # it's available even if called before setup()
            store.set_client_info()
            yield store
        finally:
            if client:
                client.close()
                client.connection_pool.disconnect()

    def setup(self) -> None:
        """Create the store's search indexes, or bring existing ones up to date.

        Safe to call on every start. An index created by a release before the
        namespace fields supported case-sensitive reads is rebuilt once: its
        definition is dropped and recreated, the stored items are kept, and
        this waits (up to ``REINDEX_WAIT_SECONDS``) for Redis to re-index them.
        Pause other writers to the store while that one-time rebuild runs.
        """
        # Detect if we're connected to a Redis cluster
        self._detect_cluster_mode()

        self._namespace_schema_ready = False
        with unwrap_connection_errors():
            self._create_or_rebuild_index(self.store_index)
            if self.index_config:
                self._create_or_rebuild_index(self.vector_index)
            self._ensure_sort_field()
            self._namespace_schema_ready = True

    def _ensure_sort_field(self) -> None:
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
        if not self._index_has_field(self.store_index.info(), STORE_SORT_FIELD):
            try:
                search.alter_schema_add([self._sort_field_definition()])
            except ResponseError:
                # Another process may have added it first.
                if not self._index_has_field(self.store_index.info(), STORE_SORT_FIELD):
                    raise

        # FT.ALTER rescans existing documents in the background, and pages read
        # during the rescan can skip documents.
        deadline = time.monotonic() + self.index_ready_timeout
        while self._still_indexing(self.store_index.info()):
            if time.monotonic() >= deadline:
                raise self._index_not_ready_error()
            time.sleep(0.05)

        attempted: set[str] = set()
        while True:
            request = self._missing_sort_field_request()
            rows = _to_aggregate_result(search.aggregate(request), request).rows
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
                            self._redis.json().set(key, path, doc_id, nx=True)
                        )
                    except ResponseError as e:
                        outcomes.append(e)
            else:
                pipeline = self._redis.pipeline(transaction=False)
                for key, doc_id in backfill:
                    pipeline.json().set(key, path, doc_id, nx=True)
                outcomes = pipeline.execute(raise_on_error=False)
            for (key, _), outcome in zip(backfill, outcomes):
                # A document deleted after the search found it cannot take a
                # field; any other failure is real.
                if isinstance(outcome, Exception) and self._redis.exists(key):
                    raise outcome

    def _create_or_rebuild_index(self, index: SearchIndex) -> None:
        """Create ``index``, or rebuild it if an earlier release created it
        without the current namespace fields, then wait for indexing.

        The rebuild drops only the index definition (never the documents) and
        Redis re-indexes the existing documents in the background. Several
        processes may run this at once: the drop and recreate run under a Redis
        lock, after re-reading the index, so a process that saw the old index
        cannot drop one another process has just rebuilt.
        """
        outdated = self._index_outdated(index)
        if outdated or not index.exists():
            self._backfill_namespace_tags(index)
        if outdated:
            # Decide again under the lock: another process may have rebuilt
            # the index while this one waited, and must not lose it.
            with self._redis.lock(
                _rebuild_lock_name(index.name),
                timeout=REBUILD_LOCK_SECONDS,
                blocking_timeout=REINDEX_WAIT_SECONDS,
            ):
                if self._index_outdated(index):
                    conflicts = _vector_field_conflicts(index.info(), index.schema)
                    if conflicts:
                        raise _vector_conflict_error(index.name, conflicts)
                    logger.warning(REBUILD_WARNING, index.name)
                    try:
                        index.delete(drop=False)
                    except RedisSearchError as e:
                        if not _is_missing_index(e):
                            raise
                        # Dropped by a process outside the lock; create below.
                    self._create_index(index)
        self._create_index(index)
        self._wait_for_indexing(index)

    def _backfill_namespace_tags(self, index: SearchIndex) -> None:
        """Give existing items/vectors the namespace tags before rebuilding."""
        is_hash = index.storage_type == StorageType.HASH
        for key in self._redis.scan_iter(
            match=_namespace_backfill_pattern(index.prefix),
            count=STORE_SEARCH_PAGE_SIZE,
            _type="hash" if is_hash else "ReJSON-RL",
        ):
            if is_hash:
                prefix = cast("str | bytes | None", self._redis.hget(key, "prefix"))
                if prefix is not None:
                    prefix = prefix.decode() if isinstance(prefix, bytes) else prefix
                    values = _namespace_values(_decode_ns(prefix))
                    args = [arg for pair in values.items() for arg in pair]
                    self._redis.eval(_BACKFILL_HASH_NAMESPACE, 1, key, *args)
            else:
                prefixes = cast(
                    Optional[list[str]], self._redis.json().get(key, "$.prefix")
                )
                if not prefixes:
                    continue
                try:
                    for field, value in _namespace_values(
                        _decode_ns(prefixes[0])
                    ).items():
                        self._redis.json().set(key, f"$.{field}", value, nx=True)
                except ResponseError:
                    if self._redis.exists(key):
                        raise

    def _index_outdated(self, index: SearchIndex) -> bool:
        """Whether ``index`` exists and needs the namespace schema upgrade."""
        try:
            return index.exists() and not _index_is_current(index.info())
        except RedisSearchError as e:
            if not _is_missing_index(e):
                raise
            return False  # dropped by another process since exists()

    def _create_index(self, index: SearchIndex) -> None:
        try:
            index.create(overwrite=False)  # no-op if it already exists
        except RedisSearchError:
            # Another process created it between the exists() check and FT.CREATE.
            if not index.exists():
                raise

    def _wait_for_indexing(self, index: SearchIndex) -> None:
        """Wait (up to REINDEX_WAIT_SECONDS) for Redis to finish indexing the
        documents under ``index``, so the first operations see every item."""
        deadline = time.monotonic() + REINDEX_WAIT_SECONDS
        while True:
            try:
                if _indexing_done(index.info()):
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
            time.sleep(0.05)

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """Execute batch of operations."""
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
                self._check_namespace_schema(index.info(), index_name=index.name)
            self._namespace_schema_ready = True

        if GetOp in grouped_ops:
            self._batch_get_ops(
                cast(list[tuple[int, GetOp]], grouped_ops[GetOp]), results
            )

        if PutOp in grouped_ops:
            self._batch_put_ops(cast(list[tuple[int, PutOp]], grouped_ops[PutOp]))

        if SearchOp in grouped_ops:
            self._batch_search_ops(
                cast(list[tuple[int, SearchOp]], grouped_ops[SearchOp]), results
            )

        if ListNamespacesOp in grouped_ops:
            self._batch_list_namespaces_ops(
                cast(
                    Sequence[tuple[int, ListNamespacesOp]],
                    grouped_ops[ListNamespacesOp],
                ),
                results,
            )

        return results

    def _detect_cluster_mode(self) -> None:
        """Detect if the Redis client is a cluster client by inspecting its class."""
        # If we passed in_cluster_mode explicitly, respect it
        if self.cluster_mode is not None:
            logger.info(
                f"Redis cluster_mode explicitly set to {self.cluster_mode}, skipping detection."
            )
            return

        if isinstance(self._redis, SyncRedisCluster):
            self.cluster_mode = True
            logger.info("Redis cluster client detected for RedisStore.")
        else:
            self.cluster_mode = False
            logger.info("Redis standalone client detected for RedisStore.")

    def _execute_namespace_cursor(
        self, request: AggregateRequest | Cursor, node: Any, *, delete: bool = False
    ) -> Any:
        if node is None and not delete:
            return self.store_index.aggregate(request)
        command = _namespace_cursor_command(
            self.store_index.name, request, delete=delete
        )
        routing = {"target_nodes": node} if node is not None else {}
        return self._redis.execute_command(*command, **routing)

    def _search_all(
        self, query: FilterQuery, *, use_cursor: bool = False
    ) -> Iterator[dict[str, Any]]:
        """Yield every document in the store index that matches ``query``.

        Locally filtered listings use an aggregate cursor to reach candidates
        beyond MAXSEARCHRESULTS. Other listings use paginate(), sorted on the unique
        STORE_SORT_FIELD so pages do not repeat or skip documents. A document
        written or deleted between two pages can still shift the pages after it.
        Raises StoreSetupRequiredError on an index setup() has not given the field,
        and StoreIndexNotReadyError while the index is still indexing.
        """
        if not self._has_sort_field:
            info = self.store_index.info()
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
                result = self._execute_namespace_cursor(request, node)
                while True:
                    rows, cursor_id = _namespace_cursor_page(result)
                    yield from rows
                    if not cursor_id:
                        return
                    result = self._execute_namespace_cursor(Cursor(cursor_id), node)
            finally:
                if cursor_id:
                    try:
                        self._execute_namespace_cursor(
                            Cursor(cursor_id), node, delete=True
                        )
                    except (RedisError, RedisClusterException):
                        pass  # Preserve the original error; Redis also expires idle cursors.
        query.sort_by(STORE_SORT_FIELD)
        for page in self.store_index.paginate(query, page_size=STORE_SEARCH_PAGE_SIZE):
            yield from page

    def _batch_list_namespaces_ops(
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
            for doc in self._search_all(query, use_cursor=use_cursor):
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

    def _batch_get_ops(
        self,
        get_ops: list[tuple[int, GetOp]],
        results: list[Result],
    ) -> None:
        """Execute GET operations in batch."""
        refresh_keys_by_idx: dict[int, list[str]] = (
            {}
        )  # Track keys that need TTL refreshed by op index

        for query, _, namespace, items in self._get_batch_GET_ops_queries(get_ops):
            # Parse JSON from each document
            key_to_row: dict[str, tuple[dict[str, Any], str]] = {}
            # At most one document per distinct key in this chunk
            num_keys = len({key for _, key in items})
            docs = self.store_index.query(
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
                            ttl = self._redis.ttl(key)
                            if ttl > 0:
                                self._redis.expire(key, ttl_seconds)
                else:
                    pipeline = self._redis.pipeline(transaction=True)
                    for keys in refresh_keys_by_idx.values():
                        for key in keys:
                            # Only refresh TTL if the key exists and has a TTL
                            ttl = self._redis.ttl(key)
                            if ttl > 0:  # Only refresh if key exists and has TTL
                                pipeline.expire(key, ttl_seconds)
                    if pipeline.command_stack:
                        pipeline.execute()

    def _batch_put_ops(
        self,
        put_ops: list[tuple[int, PutOp]],
    ) -> None:
        """Execute PUT operations in batch."""
        operations, embedding_request = self._prepare_batch_PUT_queries(put_ops)

        # Embed before writing anything: if the embedding call fails, the items
        # being replaced must stay as they were.
        text_params: list[tuple[str, str, str, str]] = []
        vectors: list[list[float]] = []
        if embedding_request and self.embeddings:
            _, text_params = embedding_request
            vectors = self.embeddings.embed_documents(
                [text for _, _, _, text in text_params]
            )

        # First delete any existing documents that are being updated/deleted
        for _, op in put_ops:
            namespace = _namespace_to_text(op.namespace)
            query = f"@prefix:{namespace} @key:{{{_tag_escaper.escape(op.key)}}}"
            results = _search_cleanup_candidates(self.store_index, query)

            if self.cluster_mode:
                for doc in _matching_prefix_docs(results.docs, namespace):
                    self._redis.delete(doc.id)
                if self.index_config:
                    vector_results = _search_cleanup_candidates(
                        self.vector_index, query
                    )
                    for doc_vec in _matching_prefix_docs(
                        vector_results.docs, namespace
                    ):
                        self._redis.delete(doc_vec.id)
            else:
                pipeline = self._redis.pipeline(transaction=True)
                for doc in _matching_prefix_docs(results.docs, namespace):
                    pipeline.delete(doc.id)

                if self.index_config:
                    vector_results = _search_cleanup_candidates(
                        self.vector_index, query
                    )
                    for doc_vec in _matching_prefix_docs(
                        vector_results.docs, namespace
                    ):
                        pipeline.delete(doc_vec.id)

                if pipeline.command_stack:
                    pipeline.execute()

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
                # Load individually if cluster
                for i, store_doc_item in enumerate(store_docs):
                    self.store_index.load([store_doc_item], keys=[store_keys[i]])
            else:
                self.store_index.load(store_docs, keys=store_keys)

        # Handle vector embeddings with same IDs
        if text_params:
            vector_docs: list[dict[str, Any]] = []
            vector_keys: list[str] = []

            # Check if we're using hash storage for vectors
            vector_storage_type = "json"  # default
            if self.index_config:
                index_dict = dict(self.index_config)
                vector_storage_type = index_dict.get("vector_storage_type", "json")

            for (ns, key, path, _), vector in zip(text_params, vectors):
                vector_key: tuple[str, str] = (ns, key)
                doc_id = doc_ids[vector_key]

                # Prepare vector based on storage type
                if vector_storage_type == "hash":
                    # For hash storage, convert vector to byte string
                    from redisvl.redis.utils import array_to_buffer

                    vector_list = (
                        vector.tolist() if hasattr(vector, "tolist") else vector
                    )
                    embedding_value = array_to_buffer(vector_list, "float32")
                else:
                    # For JSON storage, keep as list
                    embedding_value = (
                        vector.tolist() if hasattr(vector, "tolist") else vector
                    )

                vector_docs.append(
                    {
                        "prefix": ns,
                        **_namespace_values(_decode_ns(ns)),
                        "key": key,
                        "field_name": path,
                        "embedding": embedding_value,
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
                    # Load individually if cluster
                    for i, vector_doc_item in enumerate(vector_docs):
                        self.vector_index.load([vector_doc_item], keys=[vector_keys[i]])
                else:
                    self.vector_index.load(vector_docs, keys=vector_keys)

        # Now apply TTLs after all documents are loaded
        for main_key, (related_keys, ttl_minutes) in ttl_tracking.items():
            self._apply_ttl_to_keys(main_key, related_keys, ttl_minutes)

    def _search_filtered(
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
        res = _to_aggregate_result(self.store_index.aggregate(request), request)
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
                    self._redis.execute_command(
                        "FT.CURSOR", "DEL", self.store_index.name, cursor_id
                    )
                except RedisError:
                    pass  # The cursor expires on its own after its idle timeout
                break
            cursor = res.cursor
            res = _to_aggregate_result(self.store_index.aggregate(cursor), cursor)
        return matched[offset : offset + limit]

    def _batch_search_ops(
        self,
        search_ops: list[tuple[int, SearchOp]],
        results: list[Result],
    ) -> None:
        """Execute search operations in batch."""
        queries, embedding_requests = self._get_batch_search_queries(search_ops)

        # Handle vector search
        query_vectors = {}
        if embedding_requests and self.embeddings:
            vectors = self.embeddings.embed_documents(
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
                vector_results = self.vector_index.query(vector_query)

                # Get matching store docs
                result_map = {}  # Map store key to vector result with distances

                if self.cluster_mode:
                    store_docs = []
                    # Direct JSON GET for cluster mode
                    for doc in vector_results:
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
                            store_doc_item = self._redis.json().get(store_key)
                            store_docs.append(store_doc_item)
                    store_docs_raw = store_docs
                else:
                    pipe = self._redis.pipeline(transaction=True)
                    for doc in vector_results:
                        doc_id = (
                            doc.get("id")
                            if isinstance(doc, dict)
                            else getattr(doc, "id", None)
                        )
                        if not doc_id:
                            continue
                        doc_uuid = doc_id.split(":")[1]
                        store_key = (
                            f"{self.store_prefix}{REDIS_KEY_SEPARATOR}{doc_uuid}"
                        )
                        result_map[store_key] = doc
                        pipe.json().get(store_key)
                    # Execute all lookups in one batch
                    store_docs_raw = pipe.execute()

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
                        if not isinstance(store_doc, dict):
                            try:
                                # Cast needed: redis-py types json().get() incorrectly
                                store_doc = json.loads(
                                    cast(str, store_doc)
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
                                ttl = self._redis.ttl(key)
                                if ttl > 0:
                                    self._redis.expire(key, ttl_seconds)
                        else:
                            pipeline = self._redis.pipeline(transaction=True)
                            for key in refresh_keys:
                                # Only refresh TTL if the key exists and has a TTL
                                ttl = self._redis.ttl(key)
                                if ttl > 0:  # Only refresh if key exists and has TTL
                                    pipeline.expire(key, ttl_seconds)
                            if pipeline.command_stack:
                                pipeline.execute()

                results[idx] = items
            else:
                # Regular search
                if op.filter:
                    docs = self._search_filtered(query_str, op.filter, offset, limit)
                else:
                    # Without a filter, Redis applies offset and limit directly
                    res = self.store_index.search(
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
                                ttl = self._redis.ttl(key)
                                if ttl > 0:
                                    self._redis.expire(key, ttl_seconds)
                        else:
                            pipeline = self._redis.pipeline(transaction=True)
                            for key in refresh_keys:
                                # Only refresh TTL if the key exists and has a TTL
                                ttl = self._redis.ttl(key)
                                if ttl > 0:  # Only refresh if key exists and has TTL
                                    pipeline.expire(key, ttl_seconds)
                            if pipeline.command_stack:
                                pipeline.execute()

                results[idx] = items

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """Execute batch of operations asynchronously."""
        return await asyncio.get_running_loop().run_in_executor(None, self.batch, ops)


__all__ = [
    "AsyncRedisStore",
    "RedisStore",
    "StoreIndexNotReadyError",
    "StoreSetupRequiredError",
]
