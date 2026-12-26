"""Base implementation for Redis-backed store with optional vector search capabilities."""

from __future__ import annotations

import copy
import json
import logging
import threading
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import (
    Any,
    Callable,
    Dict,
    Generic,
    Iterable,
    Optional,
    Sequence,
    TypedDict,
    TypeVar,
    Union,
)

from langgraph.store.base import (
    GetOp,
    IndexConfig,
    InvalidNamespaceError,
    Item,
    ListNamespacesOp,
    MatchCondition,
    Op,
    PutOp,
    SearchItem,
    SearchOp,
    TTLConfig,
    ensure_embeddings,
    get_text_at_path,
    tokenize_path,
)
from redis import Redis
from redis.asyncio import Redis as AsyncRedis
from redis.asyncio.cluster import RedisCluster as AsyncRedisCluster
from redis.cluster import RedisCluster
from redis.commands.search.aggregation import AggregateRequest, Cursor
from redis.commands.search.query import Query
from redis.exceptions import ResponseError
from redisvl.exceptions import RedisSearchError
from redisvl.index import SearchIndex
from redisvl.query import VectorQuery
from redisvl.query.filter import FilterExpression, Tag
from redisvl.redis.connection import (
    convert_index_info_to_schema,
    normalize_index_fields,
)
from redisvl.redis.utils import convert_bytes, make_dict
from redisvl.schema import IndexSchema, validate_object
from redisvl.utils.token_escaper import TokenEscaper

from langgraph.checkpoint.redis.jsonplus_redis import (
    JSON_TYPES,
    JsonPlusRedisSerializer,
)

from ._redisvl_compat import _tag_escaper
from .token_unescaper import TokenUnescaper
from .types import IndexType, RedisClientType

_token_escaper = TokenEscaper()
_token_unescaper = TokenUnescaper()

logger = logging.getLogger(__name__)

REDIS_KEY_SEPARATOR = ":"
STORE_PREFIX = "store"
STORE_VECTOR_PREFIX = "store_vectors"
# list_namespaces pages through every match with RedisVL's paginate(), this many
# documents a page, sorted on STORE_SORT_FIELD (offset pages are only stable when
# the sort field is unique). Batched gets query at most this many keys at a time.
# RediSearch refuses a query asking for more than search-max-search-results
# (MAXSEARCHRESULTS, 1000000 by default) or starting past it. When that limit is a
# multiple of this page size, list_namespaces reads only the first that many documents
# (the page starting at the limit comes back empty). Any other limit makes it raise
# SEARCH_LIMIT_OVER once the matches pass the largest multiple of the page size below
# the limit, even with fewer matches than the limit: the next page starts past it.
STORE_SEARCH_PAGE_SIZE = 1000
# Every store document keeps its own id (the ULID in its Redis key) in this field,
# so list_namespaces has a unique sort key. setup() adds it to an index created
# before the field existed and backfills documents written without it.
STORE_SORT_FIELD = "doc_id"
NAMESPACE_FIELDS = ("namespace_exact", "namespace_prefixes")

# HSETNX alone would recreate a HASH vector that expires during the backfill.
_BACKFILL_HASH_NAMESPACE = """
if redis.call('EXISTS', KEYS[1]) == 1 then
    for i = 1, #ARGV, 2 do
        redis.call('HSETNX', KEYS[1], ARGV[i], ARGV[i + 1])
    end
    return 1
end
return 0
"""


def _namespace_backfill_pattern(prefix: str) -> str:
    """SCAN takes a glob; a configured index prefix is a literal string."""
    return "".join("\\" + char if char in "*?[]\\" else char for char in prefix) + "*"


def _encode_namespace(namespace: Sequence[str]) -> str:
    """Keep label boundaries, punctuation and whitespace literal in TAG values."""
    return ".".join(label.encode().hex() for label in namespace)


def _namespace_values(namespace: Sequence[str]) -> dict[str, str]:
    """Encode the complete namespace and every ancestor for JSON or HASH."""
    prefixes = [
        _encode_namespace(namespace[:depth]) for depth in range(1, len(namespace) + 1)
    ]
    return {
        "namespace_exact": _encode_namespace(namespace),
        "namespace_prefixes": ",".join(prefixes),
    }


def _namespace_filter(path: Sequence[str], *, exact: bool = False) -> FilterExpression:
    """Select the namespace in Redis before ranking or pagination."""
    if not path:
        return FilterExpression("*")
    field = "namespace_exact" if exact else "namespace_prefixes"
    return Tag(field) == _encode_namespace(path)


def _matches_namespace_conditions(
    namespace: tuple[str, ...],
    conditions: Optional[Sequence[MatchCondition]],
) -> bool:
    """Apply listing patterns to whole labels, with * matching one label."""
    for condition in conditions or ():
        path = condition.path
        if len(namespace) < len(path):
            return False
        start = 0 if condition.match_type == "prefix" else len(namespace) - len(path)
        if any(
            expected != "*" and actual != expected
            for actual, expected in zip(namespace[start:], path)
        ):
            return False
    return True


def _namespace_fields() -> list[Dict[str, Any]]:
    return [
        {"name": name, "type": "tag", "attrs": {"case_sensitive": True}}
        for name in NAMESPACE_FIELDS
    ]


class StoreSetupRequiredError(RuntimeError):
    """A store or vector index lacks fields required by the current store schema.

    Call setup() once, with credentials that can alter the index and write to
    the store, to update the index and backfill existing documents.
    """


class StoreIndexNotReadyError(TimeoutError):
    """The store index is still indexing its documents: setup() waited
    index_ready_timeout seconds, or list_namespaces() found it unfinished."""


# Smallest number of documents read per cursor round trip when a search filter is
# applied client-side
FILTER_READ_SIZE = 100


def _filtered_search_request(
    query_str: str,
    offset: int,
    limit: int,
    *,
    load_fields: Sequence[str] = ("@__key", "$"),
) -> AggregateRequest:
    """Build the cursor request that reads every document matching query_str.

    FT.SEARCH can't page past the server's result limit (MAXSEARCHRESULTS), so a
    client-side filter reads the documents through an FT.AGGREGATE cursor instead.
    Each read returns at least offset + limit documents.
    """
    return (
        AggregateRequest(query_str)
        .load(*load_fields)
        .cursor(count=max(offset + limit, FILTER_READ_SIZE))
    )


def _namespace_cursor_command(
    index_name: str, request: AggregateRequest | Cursor, *, delete: bool = False
) -> list[Any]:
    """Build the cursor commands whose cluster destination must be explicit."""
    if isinstance(request, Cursor):
        return ["FT.CURSOR", "DEL" if delete else "READ", index_name, request.cid]
    return ["FT.AGGREGATE", index_name, *request.build_args()]


def _namespace_cursor_page(result: Any) -> tuple[list[dict[str, Any]], int]:
    """Normalize namespace cursor replies from RESP2 and RESP3."""
    if isinstance(result, (list, tuple)):
        reply, cursor_id = convert_bytes(result)
        if isinstance(reply, dict):
            rows = [row["extra_attributes"] for row in reply["results"]]
        else:
            rows = [make_dict(row) for row in reply[1:]]
    else:
        cursor_id = result.cursor.cid if result.cursor else 0
        rows = [make_dict(convert_bytes(row)) for row in result.rows]
    return rows, int(cursor_id)


def _missing_cursor_error(index_name: str) -> RedisSearchError:
    """The error for a cursored FT.AGGREGATE reply that carries no cursor.

    Reading on as if it were the last page would quietly drop every match the
    cursor had not reached yet."""
    return RedisSearchError(
        f"FT.AGGREGATE on index '{index_name}' was run WITHCURSOR, but the reply "
        "has no cursor id, so the rest of the matches can't be read. Redis 8 "
        "replies [results, cursor_id]; a proxy in between may have changed the "
        "reply."
    )


def _aggregate_row_to_doc(row: list[Any]) -> tuple[str, dict[str, Any]]:
    """Return the key and the stored document of a row from _filtered_search_request."""
    fields = {
        (name.decode() if isinstance(name, bytes) else name): value
        for name, value in zip(row[::2], row[1::2])
    }
    key = fields["__key"]
    return (key.decode() if isinstance(key, bytes) else key), json.loads(fields["$"])


def _matches_filter(value: dict[str, Any], filter: dict[str, Any]) -> bool:
    """Return whether a stored value matches a search filter.

    Follows the semantics of LangGraph's InMemoryStore: comparison operators
    ($eq, $ne, $gt, $gte, $lt, $lte) and nested dicts matched key by key. A
    top-level list matches any of its elements, as this store has always done.
    A list inside a nested dict must match exactly.
    """
    return all(
        _filter_value_matches(value.get(key), expected, any_of=True)
        for key, expected in filter.items()
    )


def _filter_value_matches(actual: Any, expected: Any, any_of: bool = False) -> bool:
    if isinstance(expected, dict):
        if any(key.startswith("$") for key in expected):
            return all(
                _apply_filter_operator(actual, operator, operand)
                for operator, operand in expected.items()
            )
        return isinstance(actual, dict) and all(
            _filter_value_matches(actual.get(key), value)
            for key, value in expected.items()
        )
    if any_of and isinstance(expected, list):
        return actual in expected
    return bool(actual == expected)


def _apply_filter_operator(actual: Any, operator: str, operand: Any) -> bool:
    if operator == "$eq":
        return bool(actual == operand)
    if operator == "$ne":
        return bool(actual != operand)
    if operator in ("$gt", "$gte", "$lt", "$lte"):
        try:
            left, right = float(actual), float(operand)
        except (TypeError, ValueError):
            # A missing or non-numeric value never satisfies a range comparison
            return False
        if operator == "$gt":
            return left > right
        if operator == "$gte":
            return left >= right
        if operator == "$lt":
            return left < right
        return left <= right
    raise ValueError(f"Unsupported operator: {operator}")


# Cleanup still queries the TEXT field "prefix", which holds namespace
# identifiers rather than prose: with the index defaults RediSearch drops stopwords
# ("a", "the", "of", ...) and stems terms, so ("a",) is never indexed under its
# namespace, ``@prefix:(a) @key:{k}`` collapses to ``@key:{k}`` (matching every
# namespace), and ("running",) matches ("runs",). Every index carrying this
# field is therefore created with STOPWORDS 0 and NOSTEM on it.
def _prefix_field() -> Dict[str, Any]:
    return {"name": "prefix", "type": "text", "attrs": {"no_stem": True}}


def _index_is_current(info: Dict[str, Any]) -> bool:
    """Check namespace fields using RedisVL's RESP2/RESP3 schema conversion."""
    # The converter can modify its input.
    schema = convert_index_info_to_schema(copy.deepcopy(info))
    return (
        schema["index"].get("stopwords") == []
        and any(
            field["name"] == "prefix" and field.get("attrs", {}).get("no_stem", False)
            for field in schema["fields"]
        )
        and all(
            any(
                field["name"] == name
                and field["type"] == "tag"
                and field.get("attrs", {}).get("case_sensitive", False)
                and field.get("attrs", {}).get("separator", ",") == ","
                for field in schema["fields"]
            )
            for name in NAMESPACE_FIELDS
        )
    )


# The vector attributes a rebuild would change for the vectors already stored.
_VECTOR_ATTRS = ("dims", "distance_metric", "algorithm", "datatype")


def _vector_field_conflicts(info: Dict[str, Any], configured: IndexSchema) -> list[str]:
    """How the vector fields of an existing index (its FT.INFO) differ from
    the ``configured`` schema, as ``"embedding: dims 4 -> 8"`` lines.

    A rebuild recreates the index from the configured schema, so any
    difference would drop the stored vectors from search."""
    existing = {
        field["name"]: field.get("attrs", {})
        for field in convert_index_info_to_schema(copy.deepcopy(info))["fields"]
        if field["type"] == "vector"
    }
    conflicts = []
    for name, field in configured.fields.items():
        if name not in existing or field.type != "vector":
            continue
        wanted = field.attrs.model_dump()
        for attr in _VECTOR_ATTRS:
            old, new = existing[name].get(attr), wanted.get(attr)
            if str(old).lower() != str(getattr(new, "value", new)).lower():
                conflicts.append(
                    f"{name}: {attr} {old} -> {getattr(new, 'value', new)}"
                )
    return conflicts


def _vector_conflict_error(index_name: str, conflicts: list[str]) -> ValueError:
    return ValueError(
        f"Search index {index_name!r} needs a one-time namespace schema rebuild, "
        "but its stored vectors "
        f"do not match the configured index ({'; '.join(conflicts)}). "
        "Rebuilding would drop those vectors from search, so setup() left the "
        "index unchanged. Configure the store to match the stored vectors and "
        "call setup() again."
    )


def _rebuild_lock_name(index_name: str) -> str:
    """The Redis lock setup() holds while it decides on and runs a rebuild, so
    a process that read the old index cannot drop one another process has
    just rebuilt."""
    return f"langgraph:store_index_rebuild_lock:{index_name}"


# How RediSearch words "this index does not exist" across versions.
_MISSING_INDEX_FRAGMENTS = (
    "unknown index name",
    "no such index",
    "search_index_not_found",
    "index not found",
)


def _is_missing_index(exc: Exception) -> bool:
    """Whether a redisvl ``RedisSearchError`` means the index does not exist.

    redisvl wraps every failure, connection errors included, in
    ``RedisSearchError``; only this one is a race with another process's
    rebuild. The wrapped Redis error is read, since the wrapper's own message
    includes the index name."""
    cause = exc.__cause__ if exc.__cause__ is not None else exc
    message = str(cause).lower()
    return any(fragment in message for fragment in _MISSING_INDEX_FRAGMENTS)


def _indexing_done(info: Dict[str, Any]) -> bool:
    return int(info.get("indexing", 0) or 0) == 0


# Logged when setup() rebuilds an index from an earlier release.
REBUILD_WARNING = (
    "Rebuilding search index %r for the current namespace schema. "
    "Stored items are kept and re-indexed in the background. "
    "Until that finishes, put() and delete() from other processes can miss "
    "existing items (leaving duplicates or undeleted items), so pause other "
    "writers to this store during the upgrade."
)

# How long setup() waits for Redis to re-index existing documents after it
# rebuilds an outdated index, before carrying on with a warning.
REINDEX_WAIT_SECONDS = 60.0

# How long a rebuild may hold the rebuild lock (it covers only the drop and
# create, not the re-index wait) before Redis frees it for another process.
REBUILD_LOCK_SECONDS = 30.0

# Schemas for Redis Search indices
SCHEMAS = [
    {
        "index": {
            "name": "store",
            "prefix": STORE_PREFIX + REDIS_KEY_SEPARATOR,
            "storage_type": "json",
            "stopwords": [],
        },
        "fields": [
            _prefix_field(),
            *_namespace_fields(),
            {"name": "key", "type": "tag"},
            {"name": "created_at", "type": "numeric"},
            {"name": "updated_at", "type": "numeric"},
            {"name": "ttl_minutes", "type": "numeric"},
            {"name": "expires_at", "type": "numeric"},
            {"name": STORE_SORT_FIELD, "type": "tag", "attrs": {"sortable": True}},
        ],
    },
    {
        "index": {
            "name": "store_vectors",
            "prefix": STORE_VECTOR_PREFIX + REDIS_KEY_SEPARATOR,
            "storage_type": "json",
            "stopwords": [],
        },
        "fields": [
            _prefix_field(),
            *_namespace_fields(),
            {"name": "key", "type": "tag"},
            {"name": "field_name", "type": "tag"},
            {"name": "embedding", "type": "vector"},
            {"name": "created_at", "type": "numeric"},
            {"name": "updated_at", "type": "numeric"},
            {"name": "ttl_minutes", "type": "numeric"},
            {"name": "expires_at", "type": "numeric"},
        ],
    },
]


def _ensure_string_or_literal(value: Any) -> str:
    """Convert value to string safely."""
    if hasattr(value, "lower"):
        return value.lower()
    return str(value)


C = TypeVar("C", bound=Union[Redis, AsyncRedis])


class RedisDocument(TypedDict, total=False):
    prefix: str
    namespace_exact: str
    namespace_prefixes: str
    key: str
    value: Optional[str]
    created_at: int
    updated_at: int
    ttl_minutes: Optional[float]
    expires_at: Optional[int]
    doc_id: str
    # How many vectors the item has, if more than one
    vector_count: int


# Cleanup still queries the TEXT field "prefix" and TAG field "key", so keys and namespace labels
# those queries can't match are rejected before a batch runs. The characters below
# were found by writing, reading, overwriting and deleting a key and a label that
# held each ASCII character (alone, first, last and in the middle) on Redis 7.4,
# 8.2 and 8.10.

# Redis strips these from both ends of each comma-separated part of a TAG value
# and indexes nothing for a part that is left empty.
_TAG_STRIPPED_CHARS = " \t\n\r\x0b\x0c"
# The key query drops these from both ends of a key too (the space is escaped),
# so a key that is "_" without them leaves a lone "_", a syntax error.
_QUERY_STRIPPED_CHARS = "\t\n\r\x0b\x0c"
# The query reads these as a break between words, so the query for a key holding
# one misses the key and can match other keys instead (NUL is a syntax error).
# Tab, line feed, VT, FF and CR are whitespace, so they aren't here: a key holding
# nothing else is caught above, and inside a key they need escaping in the key
# query instead.
_KEY_UNQUERYABLE_CHARS = frozenset(
    chr(c) for c in [*range(0x00, 0x09), *range(0x0E, 0x20), 0x7F]
)
# A label holding any of these can't be read back (NUL makes the query a syntax
# error) or matches other labels made of the same words.
_LABEL_CONTROL_CHARS = frozenset(chr(c) for c in [*range(0x00, 0x20), 0x7F])


def _check_namespace(namespace: tuple[str, ...], *, allow_empty: bool = False) -> None:
    """Raise InvalidNamespaceError for a namespace the store can't query.

    Labels must be non-empty strings without "." (the store joins labels with
    ".", so ("a.b",) would match ("a", "b")) or control characters. LangGraph's
    BaseStore checks the same except control characters, in put() and aput()
    only; this runs for every op. allow_empty keeps () for searching or listing
    the whole store.
    """
    if not namespace and not allow_empty:
        raise InvalidNamespaceError("Namespace cannot be empty.")
    for label in namespace:
        if not isinstance(label, str):
            raise InvalidNamespaceError(
                f"Invalid namespace label {label!r} found in {namespace}. Namespace "
                f"labels must be strings, but got {type(label).__name__}."
            )
        if not label:
            raise InvalidNamespaceError(
                f"Namespace labels cannot be empty strings. Got {label!r} in "
                f"{namespace}."
            )
        if "." in label:
            raise InvalidNamespaceError(
                f"Invalid namespace label {label!r} found in {namespace}. Namespace "
                "labels cannot contain periods ('.')."
            )
        control = next((c for c in label if c in _LABEL_CONTROL_CHARS), None)
        if control is not None:
            raise InvalidNamespaceError(
                f"Invalid namespace label {label!r} found in {namespace}. Namespace "
                "labels cannot contain control characters "
                f"(found U+{ord(control):04X})."
            )


def _key_error(namespace: tuple[str, ...], key: Any) -> Optional[str]:
    """Why the store's key query can't match ``key``, or None if it can."""
    if not isinstance(key, str):
        return (
            f"Store keys must be strings, but got {type(key).__name__} {key!r} in "
            f"namespace {namespace}."
        )
    if not any(part.strip(_TAG_STRIPPED_CHARS) for part in key.split(",")):
        return (
            f"Store key {key!r} in namespace {namespace} has nothing Redis can "
            "index: keys need a character other than commas and whitespace."
        )
    control = next((c for c in key if c in _KEY_UNQUERYABLE_CHARS), None)
    if control is not None:
        return (
            f"Store key {key!r} in namespace {namespace} contains the control "
            f"character U+{ord(control):04X}, which Redis search can't match."
        )
    if key.strip(_QUERY_STRIPPED_CHARS) == "_":
        return (
            f"Store key {key!r} in namespace {namespace} is a Redis search syntax "
            "error: the query is left with a lone '_'."
        )
    return None


def _check_key(namespace: tuple[str, ...], key: Any) -> None:
    """Raise ValueError for a key that a put or delete can't match."""
    error = _key_error(namespace, key)
    if error is not None:
        raise ValueError(error)


def _check_op(op: Op) -> None:
    """Raise ValueError for an op with a namespace or key the store can't query."""
    if isinstance(op, PutOp):
        _check_namespace(op.namespace)
        _check_key(op.namespace, op.key)
    elif isinstance(op, GetOp):
        # Only the namespace: a get of a key _key_error() rejects finds nothing
        # (see _get_batch_GET_ops_queries), so it doesn't fail the batch.
        _check_namespace(op.namespace)
    elif isinstance(op, SearchOp):
        _check_namespace(op.namespace_prefix, allow_empty=True)
    elif isinstance(op, ListNamespacesOp):
        for condition in op.match_conditions or ():
            _check_namespace(condition.path, allow_empty=True)


class BaseRedisStore(Generic[RedisClientType, IndexType]):
    """Base Redis implementation for persistent key-value store with optional vector search."""

    _redis: RedisClientType
    store_index: IndexType
    vector_index: IndexType
    _ttl_sweeper_thread: Optional[threading.Thread] = None
    _ttl_stop_event: threading.Event | None = None
    # Whether to operate in Redis cluster mode; None triggers auto-detection
    cluster_mode: Optional[bool] = None
    # Set once this instance has seen STORE_SORT_FIELD in the store index
    _has_sort_field: bool = False
    # Set after setup() or the first read validates the namespace fields.
    _namespace_schema_ready: bool = False
    # Seconds setup() waits for the store index to finish indexing after adding
    # STORE_SORT_FIELD before it raises StoreIndexNotReadyError; set before setup()
    index_ready_timeout: float = 60.0
    SCHEMAS = SCHEMAS
    # Storage type the vector index is forced to, overriding the caller's
    # ``index["vector_storage_type"]``. None (the sync store) honours the
    # config; AsyncRedisStore pins "json" — see the note on its override.
    _vector_storage_type: Optional[str] = None

    supports_ttl: bool = True
    ttl_config: Optional[TTLConfig] = None

    # Serializer for handling complex objects like LangChain messages
    _serde: JsonPlusRedisSerializer

    def _apply_ttl_to_keys(
        self,
        main_key: str,
        related_keys: Optional[list[str]] = None,
        ttl_minutes: Optional[float] = None,
    ) -> Any:
        """Apply Redis native TTL to keys.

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

            # Use the cluster_mode attribute to determine the approach
            if self.cluster_mode:
                # Cluster path: direct expire calls
                self._redis.expire(main_key, ttl_seconds)
                if related_keys:
                    for key in related_keys:
                        self._redis.expire(key, ttl_seconds)
            else:
                # Non-cluster path: transactional pipeline
                pipeline = self._redis.pipeline(transaction=True)
                pipeline.expire(main_key, ttl_seconds)
                if related_keys:
                    for key in related_keys:
                        pipeline.expire(key, ttl_seconds)
                pipeline.execute()

    def sweep_ttl(self) -> int:
        """Clean up any remaining expired items.

        This is not needed with Redis native TTL, but kept for API compatibility.
        Redis automatically removes expired keys.

        Returns:
            int: Always returns 0 as Redis handles expiration automatically
        """
        return 0

    def start_ttl_sweeper(self, _sweep_interval_minutes: Optional[int] = None) -> None:
        """Start TTL sweeper.

        This is a no-op with Redis native TTL, but kept for API compatibility.
        Redis automatically removes expired keys.

        Args:
            _sweep_interval_minutes: Ignored parameter, kept for API compatibility
        """
        # No-op: Redis handles TTL expiration automatically
        pass

    def stop_ttl_sweeper(self, _timeout: Optional[float] = None) -> bool:
        """Stop TTL sweeper.

        This is a no-op with Redis native TTL, but kept for API compatibility.

        Args:
            _timeout: Ignored parameter, kept for API compatibility

        Returns:
            bool: Always True as there's no sweeper to stop
        """
        # No-op: Redis handles TTL expiration automatically
        return True

    def __init__(
        self,
        conn: RedisClientType,
        *,
        index: Optional[IndexConfig] = None,
        ttl: Optional[TTLConfig] = None,  # Corrected type hint for ttl
        cluster_mode: Optional[bool] = None,
        store_prefix: str = STORE_PREFIX,
        vector_prefix: str = STORE_VECTOR_PREFIX,
    ) -> None:
        """Initialize store with Redis connection and optional index config.

        Args:
            conn: Redis client connection
            index: Optional index configuration for vector search
            ttl: Optional TTL configuration
            cluster_mode: Optional cluster mode setting (None = auto-detect)
            store_prefix: Prefix for store keys (default: "store")
            vector_prefix: Prefix for vector keys (default: "store_vectors")
        """
        self.index_config = index
        self.ttl_config = ttl
        self._redis = conn
        # Store cluster_mode; None means auto-detect in RedisStore or AsyncRedisStore
        self.cluster_mode = cluster_mode
        # Initialize the serializer for handling complex objects like LangChain messages
        self._serde = JsonPlusRedisSerializer()

        # Store custom prefixes
        self.store_prefix = store_prefix
        self.vector_prefix = vector_prefix

        if self.index_config:
            self.index_config = self.index_config.copy()
            self.embeddings = ensure_embeddings(
                self.index_config.get("embed"),
            )
            fields = self.index_config.get("fields", ["$"]) or []
            if isinstance(fields, str):
                fields = [fields]
            self.index_config["__tokenized_fields"] = [
                (p, tokenize_path(p)) if p != "$" else (p, p) for p in fields
            ]

        # Build the schemas once, with the instance prefixes; the index objects
        # themselves come from create_indexes(), which the async store overrides
        # so an AsyncRedis client is never handed to a sync SearchIndex.
        self.store_schema, self.vector_schema = self._build_schemas()
        self.create_indexes()

        # Note: set_client_info() should be called by concrete implementations
        # after initialization to avoid async/sync conflicts

    def _build_schemas(self) -> tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        """The store schema and, when an index config is set, the vector schema,
        both keyed on this instance's prefixes."""
        store_schema: Dict[str, Any] = {
            "index": {
                "name": self.store_prefix,
                "prefix": self.store_prefix + REDIS_KEY_SEPARATOR,
                "storage_type": "json",
                "stopwords": [],
            },
            "fields": [
                _prefix_field(),
                *_namespace_fields(),
                {"name": "key", "type": "tag"},
                {"name": "created_at", "type": "numeric"},
                {"name": "updated_at", "type": "numeric"},
                {"name": "ttl_minutes", "type": "numeric"},
                {"name": "expires_at", "type": "numeric"},
                {
                    "name": STORE_SORT_FIELD,
                    "type": "tag",
                    "attrs": {"sortable": True},
                },
            ],
        }
        if not self.index_config:
            return store_schema, None

        # Get storage type from index config, default to "json"
        # Cast to dict to safely access potential extra fields
        index_dict = dict(self.index_config)
        vector_storage_type = (
            self._vector_storage_type
            if self._vector_storage_type is not None
            else index_dict.get("vector_storage_type", "json")
        )

        vector_schema: Dict[str, Any] = {
            "index": {
                "name": self.vector_prefix,
                "prefix": self.vector_prefix + REDIS_KEY_SEPARATOR,
                "storage_type": vector_storage_type,
                "stopwords": [],
            },
            "fields": [
                _prefix_field(),
                *_namespace_fields(),
                {"name": "key", "type": "tag"},
                {"name": "field_name", "type": "tag"},
                {"name": "embedding", "type": "vector"},
                {"name": "created_at", "type": "numeric"},
                {"name": "updated_at", "type": "numeric"},
                {"name": "ttl_minutes", "type": "numeric"},
                {"name": "expires_at", "type": "numeric"},
            ],
        }
        vector_field = next(
            f
            for f in vector_schema["fields"]
            if isinstance(f, dict) and f.get("name") == "embedding"
        )
        vector_field["attrs"] = {
            "algorithm": "flat",  # Default to flat
            "datatype": "float32",
            "dims": self.index_config["dims"],
            # Map distance metrics to Redis-accepted literals
            "distance_metric": {
                "cosine": "COSINE",
                "inner_product": "IP",
                "l2": "L2",
            }[_ensure_string_or_literal(index_dict.get("distance_type", "cosine"))],
        }
        # Apply any additional vector type config
        if "ann_index_config" in index_dict:
            vector_field["attrs"].update(index_dict["ann_index_config"])
        return store_schema, vector_schema

    def create_indexes(self) -> None:
        """Instantiate the search indices for the built schemas.

        The sync store uses redisvl's SearchIndex; AsyncRedisStore overrides
        this with AsyncSearchIndex. Construction only — nothing is created in
        Redis until setup()."""
        self.store_index = SearchIndex.from_dict(  # type: ignore[assignment]
            self.store_schema, redis_client=self._redis
        )
        if self.vector_schema is not None:
            self.vector_index = SearchIndex.from_dict(  # type: ignore[assignment]
                self.vector_schema, redis_client=self._redis
            )

    def set_client_info(self) -> None:
        """Set client info for Redis monitoring."""

        from langgraph.checkpoint.redis.version import __full_lib_name__

        try:
            # Try to use client_setinfo command if available
            self._redis.client_setinfo("LIB-NAME", __full_lib_name__)
        except (ResponseError, AttributeError):
            # Fall back to a simple echo if client_setinfo is not available
            try:
                self._redis.echo(__full_lib_name__)
            except Exception:
                # Silently fail if even echo doesn't work
                pass

    async def aset_client_info(self) -> None:
        """Set client info for Redis monitoring asynchronously."""

        from langgraph.checkpoint.redis.version import __full_lib_name__

        try:
            # Try to use client_setinfo command if available
            await self._redis.client_setinfo("LIB-NAME", __full_lib_name__)
        except (ResponseError, AttributeError):
            # Fall back to a simple echo if client_setinfo is not available
            try:
                # Call with await to ensure it's an async call
                echo_result = self._redis.echo(__full_lib_name__)
                if hasattr(echo_result, "__await__"):
                    await echo_result
            except Exception:
                # Silently fail if even echo doesn't work
                pass

    def _serialize_value(self, value: Any) -> Any:
        """Serialize a value for storage in Redis.

        This method handles complex objects like LangChain messages by
        serializing them to a JSON-compatible format.

        The method is smart about serialization:
        - If the value is a simple JSON-serializable dict/list, it's stored as-is
        - If the value contains complex objects (HumanMessage, etc.), it uses
          the serde wrapper format with __serde_type__ and __serde_data__ keys

        Search filters operate on deserialized values, including wrapped values.

        Args:
            value: The value to serialize (can contain HumanMessage, AIMessage, etc.)

        Returns:
            A JSON-serializable representation of the value
        """
        if value is None:
            return None

        # First, try standard JSON serialization to check if it's needed
        try:
            json.dumps(value)
            # Value is already JSON-serializable, return as-is for backward
            # compatibility and to preserve filter functionality
            return value
        except TypeError:
            # Value contains non-JSON-serializable objects, use serde wrapper
            pass

        # Use the serializer to handle complex objects
        type_str, data_bytes = self._serde.dumps_typed(value)
        # Store the serialized data with type info for proper deserialization
        # Handle different type formats explicitly for clarity
        if type_str == "json":
            data_encoded = data_bytes.decode("utf-8")
        else:
            # bytes, bytearray, msgpack, and other types are hex-encoded
            data_encoded = data_bytes.hex()

        return {
            "__serde_type__": type_str,
            "__serde_data__": data_encoded,
        }

    def _deserialize_value(self, value: Any) -> Any:
        """Deserialize a value from Redis storage.

        This method handles both new serialized format and legacy plain values
        for backward compatibility.

        Args:
            value: The value from Redis (may be serialized or plain)

        Returns:
            The deserialized value with proper Python objects (HumanMessage, etc.)
        """
        if value is None:
            return None

        # Check if this is a serialized value (new format)
        # Use exact key check to prevent collisions with user data
        if isinstance(value, dict) and set(value.keys()) == {
            "__serde_type__",
            "__serde_data__",
        }:
            type_str = value["__serde_type__"]
            data_str = value["__serde_data__"]

            try:
                # Convert back to bytes based on type
                if type_str in JSON_TYPES:
                    data_bytes = data_str.encode("utf-8")
                else:
                    # bytes, bytearray, msgpack types are hex-encoded
                    data_bytes = bytes.fromhex(data_str)

                return self._serde.loads_typed((type_str, data_bytes))
            except (ValueError, TypeError) as e:
                # Handle hex decoding errors or deserialization failures
                logger.error(
                    "Failed to deserialize value from Redis: type=%r, error=%s",
                    type_str,
                    e,
                )
                # Return None to indicate deserialization failure
                return None
            except Exception as e:
                # Handle any other unexpected errors during deserialization
                logger.error(
                    "Unexpected error deserializing value from Redis: type=%r, error=%s",
                    type_str,
                    e,
                )
                return None

        # Legacy format: value is stored as-is (plain JSON-serializable data)
        # Return as-is for backward compatibility
        return value

    def _namespace_cursor_node(self) -> Any:
        """Capture the serving node once for the complete cursor lifecycle."""
        if isinstance(self._redis, (RedisCluster, AsyncRedisCluster)):
            return self._redis.get_default_node()
        return None

    @staticmethod
    def _index_has_field(info: Dict[str, Any], name: str) -> bool:
        """Whether FT.INFO output lists an attribute called ``name``."""
        return any(
            field.get("attribute") == name
            for field in normalize_index_fields(copy.deepcopy(info))
        )

    @staticmethod
    def _still_indexing(info: Dict[str, Any]) -> bool:
        """Whether FT.INFO says the index is still scanning existing documents,
        as it does after FT.ALTER adds a field."""
        indexing = info.get("indexing", 0)
        if isinstance(indexing, bytes):
            indexing = indexing.decode()
        return str(indexing) not in ("0", "0.0")

    def _check_namespace_schema(self, info: Dict[str, Any], *, index_name: str) -> None:
        missing = [
            field
            for field in NAMESPACE_FIELDS
            if not self._index_has_field(info, field)
        ]
        if missing:
            raise self._setup_required_error(missing, index_name=index_name)

    def _setup_required_error(
        self,
        fields: Sequence[str] = (STORE_SORT_FIELD,),
        *,
        index_name: Optional[str] = None,
    ) -> StoreSetupRequiredError:
        return StoreSetupRequiredError(
            f"Store index '{index_name or self.store_index.name}' lacks required "
            f"fields: {', '.join(fields)}. The index was created by an "
            "older version: call setup() once to update the index and backfill "
            "existing documents."
        )

    def _index_not_ready_error(self) -> StoreIndexNotReadyError:
        return StoreIndexNotReadyError(
            f"Store index '{self.store_index.name}' is still indexing its "
            "documents, and list_namespaces() pages read now could skip some. "
            "Retry setup() once indexing completes, or raise index_ready_timeout "
            f"(now {self.index_ready_timeout:g}s)."
        )

    def _sort_field_definition(self) -> Any:
        """The STORE_SORT_FIELD definition as FT.ALTER takes it, built from the
        same schema the index is created from."""
        return self.store_index.schema.fields[STORE_SORT_FIELD].as_redis_field()

    @staticmethod
    def _missing_sort_field_request() -> AggregateRequest:
        """One batch of store documents that have no STORE_SORT_FIELD yet."""
        return (
            AggregateRequest("*")
            .load("@__key", f"@{STORE_SORT_FIELD}")
            .filter(f"!exists(@{STORE_SORT_FIELD})")
            .limit(0, STORE_SEARCH_PAGE_SIZE)
        )

    def _sort_field_backfill(self, rows: Iterable[Any]) -> list[tuple[str, str]]:
        """(Redis key, doc id) for each row of _missing_sort_field_request().

        The doc id is the ULID after the store prefix in the key, the same value
        new documents get when they are written.
        """
        prefix = f"{self.store_prefix}{REDIS_KEY_SEPARATOR}"
        backfill = []
        for row in rows:
            values = [v.decode() if isinstance(v, bytes) else v for v in row]
            fields = dict(zip(values[::2], values[1::2]))
            key = fields.get("__key")
            if isinstance(key, str) and key.startswith(prefix):
                backfill.append((key, key[len(prefix) :]))
        return backfill

    def _get_batch_GET_ops_queries(
        self,
        get_ops: Sequence[tuple[int, GetOp]],
    ) -> list[tuple[str, Sequence, tuple[str, ...], list]]:
        """Convert GET operations into Redis queries.

        One query per namespace and per chunk of at most STORE_SEARCH_PAGE_SIZE
        distinct keys. Each query matches at most one document per key, so the
        caller asks for as many results as the chunk has distinct keys.
        """
        namespace_groups = defaultdict(list)
        for idx, op in get_ops:
            # A key _key_error() rejects is never found: no put stores it, and its
            # query misses it or is a syntax error that would fail every get in
            # the batch (in abatch(), every call merged into it). So it's left
            # out, and its get returns None like any missing key.
            if _key_error(op.namespace, op.key) is None:
                namespace_groups[op.namespace].append((idx, op.key))

        results: list[tuple[str, Sequence, tuple[str, ...], list]] = []
        for namespace, items in namespace_groups.items():
            keys = list(dict.fromkeys(key for _, key in items))
            prefix_filter = str(_namespace_filter(namespace, exact=True))
            for start in range(0, len(keys), STORE_SEARCH_PAGE_SIZE):
                chunk = keys[start : start + STORE_SEARCH_PAGE_SIZE]
                key_filter = _key_tag_filter(chunk)
                if key_filter is None:
                    # Only empty keys, which are never stored, so they stay None.
                    continue
                filter_str = f"({prefix_filter} {key_filter})"
                chunk_keys = set(chunk)
                chunk_items = [(idx, key) for idx, key in items if key in chunk_keys]
                results.append((filter_str, [], namespace, chunk_items))
        return results

    def _validate_batch(self, grouped_ops: dict[type, list[tuple[int, Op]]]) -> None:
        """Check every op in a batch before any of them reaches Redis.

        A batch deletes the old documents of each written key op by op and writes
        the new ones at the end, so an op that failed part-way through would leave
        the ops before it half done. Raises ValueError (InvalidNamespaceError for a
        namespace), as BaseStore does for input it can check up front.
        """
        for ops in grouped_ops.values():
            for _, op in ops:
                _check_op(op)
                if isinstance(op, PutOp) and op.value is not None:
                    # RedisVL checks the document fields that come from the
                    # caller; the store fills in the rest.
                    validate_object(
                        self.store_index.schema,
                        {"prefix": _namespace_to_text(op.namespace), "key": op.key},
                    )

    def _prepare_batch_PUT_queries(
        self,
        put_ops: Sequence[tuple[int, PutOp]],
    ) -> tuple[
        list[RedisDocument], Optional[tuple[str, list[tuple[str, str, str, str]]]]
    ]:
        """Prepare documents and embedding inputs without Redis I/O."""
        # Last-write wins
        dedupped_ops: dict[tuple[tuple[str, ...], str], PutOp] = {}
        for _, op in put_ops:
            dedupped_ops[(op.namespace, op.key)] = op

        inserts = [op for op in dedupped_ops.values() if op.value is not None]

        operations: list[RedisDocument] = []
        embedding_request = None
        to_embed: list[tuple[str, str, str, str]] = []

        # Handle inserts
        if inserts:
            for op in inserts:
                now = int(datetime.now(timezone.utc).timestamp() * 1_000_000)

                # With native Redis TTL, we don't need to store TTL in document
                ttl_minutes = None
                expires_at = None
                if hasattr(op, "ttl") and op.ttl is not None:
                    ttl_minutes = op.ttl
                    # Calculate expiration but don't rely on it for actual expiration
                    # as we'll use Redis native TTL
                    expires_at = int(
                        (
                            datetime.now(timezone.utc) + timedelta(minutes=op.ttl)
                        ).timestamp()
                    )

                namespace_values = _namespace_values(op.namespace)
                doc = RedisDocument(
                    prefix=_namespace_to_text(op.namespace),
                    namespace_exact=namespace_values["namespace_exact"],
                    namespace_prefixes=namespace_values["namespace_prefixes"],
                    key=op.key,
                    value=self._serialize_value(op.value),
                    created_at=now,
                    updated_at=now,
                    ttl_minutes=ttl_minutes,
                    expires_at=expires_at,
                )
                operations.append(doc)

                if self.index_config and op.index is not False:
                    paths = (
                        self.index_config["__tokenized_fields"]
                        if op.index is None
                        else [(ix, tokenize_path(ix)) for ix in op.index]
                    )

                    before = len(to_embed)
                    for path, tokenized_path in paths:
                        texts = get_text_at_path(op.value, tokenized_path)
                        for text in texts:
                            to_embed.append(
                                (_namespace_to_text(op.namespace), op.key, path, text)
                            )
                    if len(to_embed) - before > 1:
                        doc["vector_count"] = len(to_embed) - before

            if to_embed:
                embedding_request = ("", to_embed)

        return operations, embedding_request

    def _vector_keys(self, doc_id: str, count: int) -> list[str]:
        """The keys of an item's vectors, one for each text embedded for it.

        The first is the item's id alone, as for an item with a single vector.
        """
        key = f"{self.vector_prefix}{REDIS_KEY_SEPARATOR}{doc_id}"
        return [key, *(f"{key}{REDIS_KEY_SEPARATOR}{n}" for n in range(1, count))]

    def _closest_vectors(self, hits: Iterable[Any]) -> dict[str, Any]:
        """Map the store key of each item to its closest vector, closest item first.

        ``hits`` are vector search results, ordered by distance.
        """
        closest: dict[str, Any] = {}
        for hit in hits:
            vector_key = hit.get("id") if isinstance(hit, dict) else hit.id
            doc_id = vector_key.removeprefix(
                f"{self.vector_prefix}{REDIS_KEY_SEPARATOR}"
            ).split(REDIS_KEY_SEPARATOR)[0]
            closest.setdefault(f"{self.store_prefix}{REDIS_KEY_SEPARATOR}{doc_id}", hit)
        return closest

    @staticmethod
    def _vector_query(vector: Any, query_str: str, num_vectors: int) -> VectorQuery:
        """The query for the ``num_vectors`` vectors closest to ``vector``."""
        return VectorQuery(
            vector=vector.tolist() if hasattr(vector, "tolist") else vector,
            vector_field_name="embedding",
            filter_expression=query_str,
            return_fields=["prefix", "key", "vector_distance"],
            num_results=num_vectors,
        )

    def _get_batch_search_queries(
        self,
        search_ops: Sequence[tuple[int, SearchOp]],
    ) -> tuple[list[tuple[str, list, int, int]], list[tuple[int, str]]]:
        """Convert search operations into Redis queries."""
        queries = []
        embedding_requests = []

        for idx, op in search_ops:
            if op.query and self.index_config:
                embedding_requests.append((idx, op.query))

            query = str(_namespace_filter(op.namespace_prefix))
            limit = op.limit if op.limit is not None else 10
            offset = op.offset if op.offset is not None else 0
            params = [limit, offset]
            queries.append((query, params, limit, offset))

        return queries, embedding_requests

    def _get_batch_list_namespaces_queries(
        self,
        list_ops: Sequence[tuple[int, ListNamespacesOp]],
    ) -> list[tuple[str, bool]]:
        """Convert list namespaces operations into Redis queries."""
        queries = []
        for _, op in list_ops:
            conditions = []
            for condition in op.match_conditions or ():
                if condition.match_type == "prefix":
                    # A literal leading prefix narrows the candidate set.
                    # Suffixes and wildcard positions are checked after retrieval.
                    path = condition.path
                    literal = path[: path.index("*")] if "*" in path else path
                    if literal:
                        conditions.append(str(_namespace_filter(literal)))

            query = " ".join(conditions) if conditions else "*"
            use_cursor = any(
                condition.match_type == "suffix" or "*" in condition.path
                for condition in op.match_conditions or ()
            )
            queries.append((query, use_cursor))

        return queries

    def _get_filter_condition(self, key: str, op: str, value: Any) -> str:
        """Get Redis search filter condition for an operator."""
        if op == "$eq":
            return f'@{key}:"{value}"'
        elif op == "$gt":
            return f"@{key}:[({value} inf]"
        elif op == "$gte":
            return f"@{key}:[{value} inf]"
        elif op == "$lt":
            return f"@{key}:[-inf ({value}]"
        elif op == "$lte":
            return f"@{key}:[-inf {value}]"
        elif op == "$ne":
            return f'-@{key}:"{value}"'
        else:
            raise ValueError(f"Unsupported operator: {op}")

    def _cosine_similarity(
        self, vec1: list[float], vecs: list[list[float]]
    ) -> list[float]:
        """Compute cosine similarity between vectors."""
        # Note: For production use, consider importing numpy for better performance
        similarities = []
        for vec2 in vecs:
            dot_product = sum(a * b for a, b in zip(vec1, vec2))
            norm1 = (sum(x * x for x in vec1)) ** 0.5
            norm2 = (sum(x * x for x in vec2)) ** 0.5
            if norm1 == 0 or norm2 == 0:
                similarities.append(0)
            else:
                similarities.append(dot_product / (norm1 * norm2))
        return similarities


def _namespace_to_text(
    namespace: tuple[str, ...], handle_wildcards: bool = False
) -> str:
    """Convert namespace tuple to text string with proper escaping.

    Args:
        namespace: Tuple of strings representing namespace components
        handle_wildcards: Whether to handle wildcard characters specially

    Returns:
        Properly escaped string representation of namespace
    """
    if handle_wildcards:
        namespace = tuple("%" if val == "*" else val for val in namespace)

    # First join with dots
    ns_text = _token_escaper.escape(".".join(namespace))

    return ns_text


def _matching_prefix_docs(docs: Iterable[Any], prefix: str) -> Iterable[Any]:
    """Keep deletion candidates that belong to the exact namespace prefix."""
    return (doc for doc in docs if getattr(doc, "prefix", None) == prefix)


def _search_cleanup_candidates(index: SearchIndex, query_text: str) -> Any:
    """Return every cleanup candidate instead of Redis's default first 10."""
    query = Query(query_text).return_field("prefix")
    results = index.search(query)
    if results.total > len(results.docs):
        results = index.search(query.paging(0, results.total))
    return results


def _key_tag_filter(keys: Iterable[str]) -> Optional[str]:
    """Build the ``@key:{...}`` clause that matches any of ``keys``.

    Empty keys are left out, as redisvl's ``Tag`` filter does: an empty
    alternative is a syntax error that would fail the other keys in the same
    query. Returns ``None`` if no key is left, so the caller can skip the query.
    """
    alternatives = [_tag_escaper.escape(key) for key in keys if key]
    if not alternatives:
        return None
    return "@key:{" + "|".join(alternatives) + "}"


def _decode_ns(ns: str) -> tuple[str, ...]:
    """Convert a dotted namespace string back into a tuple."""
    return tuple(_token_unescaper.unescape(ns).split("."))


def _row_to_item(
    namespace: tuple[str, ...],
    row: dict[str, Any],
    deserialize_fn: Optional[Callable[[Any], Any]] = None,
) -> Item:
    """Convert a row from Redis to an Item.

    Args:
        namespace: The namespace tuple for this item
        row: The raw row data from Redis
        deserialize_fn: Optional function to deserialize the value (handles
            LangChain messages, etc.)

    Returns:
        An Item with properly deserialized value
    """
    value = row["value"]
    if deserialize_fn is not None:
        value = deserialize_fn(value)
    return Item(
        value=value,
        key=row["key"],
        namespace=namespace,
        created_at=datetime.fromtimestamp(row["created_at"] / 1_000_000, timezone.utc),
        updated_at=datetime.fromtimestamp(row["updated_at"] / 1_000_000, timezone.utc),
    )


def _row_to_search_item(
    namespace: tuple[str, ...],
    row: dict[str, Any],
    score: Optional[float] = None,
    deserialize_fn: Optional[Callable[[Any], Any]] = None,
) -> SearchItem:
    """Convert a row from Redis to a SearchItem.

    Args:
        namespace: The namespace tuple for this item
        row: The raw row data from Redis
        score: Optional similarity score from vector search
        deserialize_fn: Optional function to deserialize the value (handles
            LangChain messages, etc.)

    Returns:
        A SearchItem with properly deserialized value
    """
    value = row["value"]
    if deserialize_fn is not None:
        value = deserialize_fn(value)
    return SearchItem(
        value=value,
        key=row["key"],
        namespace=namespace,
        created_at=datetime.fromtimestamp(row["created_at"] / 1_000_000, timezone.utc),
        updated_at=datetime.fromtimestamp(row["updated_at"] / 1_000_000, timezone.utc),
        score=score,
    )


def _group_ops(ops: Iterable[Op]) -> tuple[dict[type, list[tuple[int, Op]]], int]:
    """Group operations by type for batch processing."""
    grouped_ops: dict[type, list[tuple[int, Op]]] = defaultdict(list)
    tot = 0
    for idx, op in enumerate(ops):
        grouped_ops[type(op)].append((idx, op))
        tot += 1
    return grouped_ops, tot
