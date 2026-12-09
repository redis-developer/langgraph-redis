import asyncio
import base64
import binascii
import logging
import random
import time
from abc import abstractmethod
from collections.abc import Mapping
from functools import partial
from operator import index
from typing import (
    AbstractSet,
    Any,
    Callable,
    Dict,
    Generic,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import orjson
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    PendingWrite,
)
from langgraph.checkpoint.serde.base import SerializerProtocol
from langgraph.checkpoint.serde.types import ChannelProtocol
from redis import Redis
from redis.asyncio import Redis as AsyncRedis
from redis.asyncio.cluster import RedisCluster as AsyncRedisCluster
from redis.cluster import RedisCluster
from redis.commands.search.aggregation import AggregateRequest, Cursor
from redis.commands.search.document import Document
from redis.commands.search.result import Result
from redis.exceptions import RedisClusterException, RedisError, ResponseError
from redisvl.exceptions import RedisSearchError
from redisvl.index import AsyncSearchIndex, SearchIndex
from redisvl.query import FilterQuery
from redisvl.query.filter import FilterExpression, Num, Tag

from langgraph.checkpoint.redis.util import (
    _to_aggregate_result,
    from_storage_safe_id,
    from_storage_safe_str,
    safely_decode,
    to_storage_safe_id,
    to_storage_safe_str,
    unwrap_connection_errors,
)

from .jsonplus_redis import (
    LEGACY_JSON_TYPE,
    REDIS_TYPED_JSON_TYPE,
    JsonPlusRedisSerializer,
)
from .types import IndexType, RedisClientType

logger = logging.getLogger(__name__)

REDIS_KEY_SEPARATOR = ":"
CHECKPOINT_PREFIX = "checkpoint"
CHECKPOINT_WRITE_PREFIX = "checkpoint_write"


class _PruneCheckpoint(NamedTuple):
    channel_names: set[str]
    parent_checkpoint_id: str
    delta_channels: set[str]
    # Channels with a version at this checkpoint; None when it cannot be read.
    versioned_channels: Optional[set[str]] = None


def _first_jsonpath_value(reply: Optional[Sequence[Any]]) -> Any:
    """Unwrap a JSONPath match, preserving empty values; None means no value."""
    return reply[0] if reply else None


# Bounded retry for best-effort TTL operations. A single transient failure
# (e.g. a MOVED error from a Redis Enterprise proxy) must not permanently
# leave a RediSearch-indexed key without a TTL, since that key would then
# never expire and never leave the search index.
_TTL_RETRY_ATTEMPTS = 3

# Largest number of checkpoint summaries one prune read pipeline fetches. Batches
# start at one and double, so short walks stay cheap and long ones need few trips.
_PRUNE_READ_BATCH_LIMIT = 128
_TTL_RETRY_BASE_DELAY_SECONDS = 0.05

# Metadata isn't indexed. An unsorted cursor reaches every candidate without
# FT.SEARCH's result cap or the cap on sorted aggregates; sort matches locally.
_METADATA_FILTER_READ_SIZE = 100


def _metadata_filter_request(
    filter_expression: Union[FilterExpression, str], return_fields: list[str]
) -> AggregateRequest:
    fields = dict.fromkeys(["checkpoint_id", *return_fields])
    return (
        AggregateRequest(str(filter_expression))
        .load("@__key", *(f if f.startswith("$") else f"@{f}" for f in fields))
        .cursor(count=_METADATA_FILTER_READ_SIZE)
        .dialect(2)
    )


def _execute_metadata_aggregate(
    execute: Callable[..., Any],
    index_name: str,
    request: Union[AggregateRequest, Cursor],
) -> Any:
    """Execute on a bound cluster node without redis-py's implicit routing."""
    command = (
        ["FT.CURSOR", "READ", index_name]
        if isinstance(request, Cursor)
        else ["FT.AGGREGATE", index_name]
    )
    return execute(*command, *request.build_args())


def expire_with_retry(
    redis_client: Any,
    key: str,
    ttl_seconds: int,
    *,
    attempts: int = _TTL_RETRY_ATTEMPTS,
    base_delay: float = _TTL_RETRY_BASE_DELAY_SECONDS,
) -> bool:
    """Apply EXPIRE to a key, retrying transient failures.

    Best-effort: never raises. Returns True if EXPIRE ultimately succeeded
    (i.e. did not raise), False if every attempt raised.
    """
    last_exc: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            redis_client.expire(key, ttl_seconds)
            return True
        except Exception as exc:
            last_exc = exc
            if attempt < attempts - 1:
                time.sleep(base_delay * (2**attempt))
    logger.warning(
        "Failed to apply TTL to key %s after %d attempts: %s",
        key,
        attempts,
        last_exc,
        exc_info=last_exc,
    )
    return False


def persist_with_retry(
    redis_client: Any,
    key: str,
    *,
    attempts: int = _TTL_RETRY_ATTEMPTS,
    base_delay: float = _TTL_RETRY_BASE_DELAY_SECONDS,
) -> bool:
    """Apply PERSIST to a key, retrying transient failures.

    Best-effort: never raises. Returns True if PERSIST ultimately succeeded
    (i.e. did not raise), False if every attempt raised.
    """
    last_exc = None
    for attempt in range(attempts):
        try:
            redis_client.persist(key)
            return True
        except Exception as exc:
            last_exc = exc
            if attempt < attempts - 1:
                time.sleep(base_delay * (2**attempt))
    logger.warning(
        "Failed to remove TTL from key %s after %d attempts: %s",
        key,
        attempts,
        last_exc,
        exc_info=last_exc,
    )
    return False


async def aexpire_with_retry(
    redis_client: Any,
    key: str,
    ttl_seconds: int,
    *,
    attempts: int = _TTL_RETRY_ATTEMPTS,
    base_delay: float = _TTL_RETRY_BASE_DELAY_SECONDS,
) -> bool:
    """Async version of expire_with_retry. Best-effort: never raises."""
    last_exc: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            await redis_client.expire(key, ttl_seconds)
            return True
        except Exception as exc:
            last_exc = exc
            if attempt < attempts - 1:
                await asyncio.sleep(base_delay * (2**attempt))
    logger.warning(
        "Failed to apply TTL to key %s after %d attempts: %s",
        key,
        attempts,
        last_exc,
        exc_info=last_exc,
    )
    return False


async def apersist_with_retry(
    redis_client: Any,
    key: str,
    *,
    attempts: int = _TTL_RETRY_ATTEMPTS,
    base_delay: float = _TTL_RETRY_BASE_DELAY_SECONDS,
) -> bool:
    """Async version of persist_with_retry. Best-effort: never raises."""
    last_exc = None
    for attempt in range(attempts):
        try:
            await redis_client.persist(key)
            return True
        except Exception as exc:
            last_exc = exc
            if attempt < attempts - 1:
                await asyncio.sleep(base_delay * (2**attempt))
    logger.warning(
        "Failed to remove TTL from key %s after %d attempts: %s",
        key,
        attempts,
        last_exc,
        exc_info=last_exc,
    )
    return False


class BaseRedisSaver(BaseCheckpointSaver[str], Generic[RedisClientType, IndexType]):
    """Base Redis implementation for checkpoint saving.

    Uses Redis JSON for storing checkpoints and related data, with RediSearch for querying.
    """

    _redis: RedisClientType
    _owns_its_client: bool = False
    _key_registry: Optional[Any] = None

    checkpoints_index: IndexType
    checkpoint_writes_index: IndexType

    def __init__(
        self,
        redis_url: Optional[str] = None,
        *,
        redis_client: Optional[RedisClientType] = None,
        connection_args: Optional[Dict[str, Any]] = None,
        ttl: Optional[Dict[str, Any]] = None,
        checkpoint_prefix: str = CHECKPOINT_PREFIX,
        checkpoint_write_prefix: str = CHECKPOINT_WRITE_PREFIX,
    ) -> None:
        """Initialize Redis-backed checkpoint saver.

        Args:
            redis_url: Redis connection URL
            redis_client: Redis client instance to use (alternative to redis_url)
            connection_args: Additional arguments for Redis connection
            ttl: Optional TTL configuration dict with optional keys:
                - default_ttl: TTL in minutes for all checkpoint keys
                - refresh_on_read: Whether to refresh TTL on reads
            checkpoint_prefix: Prefix for checkpoint keys (default: "checkpoint")
            checkpoint_write_prefix: Prefix for checkpoint write keys (default: "checkpoint_write")
        """
        super().__init__(serde=JsonPlusRedisSerializer())
        if redis_url is None and redis_client is None:
            raise ValueError("Either redis_url or redis_client must be provided")

        # Store TTL configuration
        self.ttl_config = ttl

        # Store custom prefixes
        self._checkpoint_prefix = checkpoint_prefix
        self._checkpoint_write_prefix = checkpoint_write_prefix

        self.configure_client(
            redis_url=redis_url,
            redis_client=redis_client,
            connection_args=connection_args or {},
        )

        # Initialize indexes
        self.checkpoints_index: IndexType
        self.checkpoint_writes_index: IndexType
        self.create_indexes()

    @property
    def checkpoints_schema(self) -> Dict[str, Any]:
        """Schema for the checkpoints index."""
        return {
            "index": {
                "name": self._checkpoint_prefix,
                "prefix": self._checkpoint_prefix + REDIS_KEY_SEPARATOR,
                "storage_type": "json",
            },
            "fields": [
                {"name": "thread_id", "type": "tag"},
                {"name": "run_id", "type": "tag"},
                {"name": "checkpoint_ns", "type": "tag"},
                {"name": "checkpoint_id", "type": "tag"},
                {"name": "parent_checkpoint_id", "type": "tag"},
                {"name": "checkpoint_ts", "type": "numeric"},
                {"name": "source", "type": "tag"},
                {"name": "step", "type": "numeric"},
                {"name": "has_writes", "type": "tag"},
            ],
        }

    @property
    def writes_schema(self) -> Dict[str, Any]:
        """Schema for the checkpoint writes index."""
        return {
            "index": {
                "name": self._checkpoint_write_prefix,
                "prefix": self._checkpoint_write_prefix + REDIS_KEY_SEPARATOR,
                "storage_type": "json",
            },
            "fields": [
                {"name": "thread_id", "type": "tag"},
                {"name": "checkpoint_ns", "type": "tag"},
                {"name": "checkpoint_id", "type": "tag"},
                {"name": "task_id", "type": "tag"},
                {"name": "idx", "type": "numeric"},
                {"name": "channel", "type": "tag"},
                {"name": "type", "type": "tag"},
            ],
        }

    @abstractmethod
    def create_indexes(self) -> None:
        """Create appropriate SearchIndex instances."""
        pass

    @abstractmethod
    def configure_client(
        self,
        redis_url: Optional[str] = None,
        redis_client: Optional[RedisClientType] = None,
        connection_args: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Configure the Redis client."""
        pass

    def set_client_info(self) -> None:
        """Set client info for Redis monitoring."""
        from redis.exceptions import ResponseError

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
        from redis.exceptions import ResponseError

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

    def setup(self) -> None:
        """Initialize the indices in Redis."""
        # Create indexes in Redis
        with unwrap_connection_errors():
            self.checkpoints_index.create(overwrite=False)
            self.checkpoint_writes_index.create(overwrite=False)

    def _load_checkpoint(
        self,
        checkpoint: Union[Dict[str, Any], str],
        channel_values: Dict[str, Any],
        pending_sends: List[Any],
    ) -> Checkpoint:
        if not checkpoint:
            return {}

        # OPTIMIZED: Handle both dict and string inputs efficiently
        loaded = (
            checkpoint
            if isinstance(checkpoint, dict)
            else cast(dict, orjson.loads(checkpoint))
        )

        return {
            **loaded,
            "pending_sends": [
                # Blobs are stored base64-encoded in Redis JSON (see _encode_blob),
                # so they must be decoded before deserialization, exactly as the
                # pending_writes path does via _load_writes. The pending_sends
                # loaders return the raw base64 blob, so decode it here at the
                # single point where every variant (sync/async, single/batch)
                # funnels through. Without this, loads_typed feeds a base64 string
                # to orjson and raises JSONDecodeError on resume.
                self.serde.loads_typed((safely_decode(c), self._decode_blob(b)))
                for c, b in pending_sends or []
            ],
            "channel_values": channel_values,
        }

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
            ttl_minutes: Time-to-live in minutes, overrides default_ttl if provided
                        Use -1 to remove TTL (make keys persistent)

        Returns:
            Result of the Redis operation
        """
        if ttl_minutes is None:
            # Check if there's a default TTL in config
            if self.ttl_config and "default_ttl" in self.ttl_config:
                ttl_minutes = self.ttl_config.get("default_ttl")

        if ttl_minutes is not None:
            # Special case: -1 means remove TTL (make persistent)
            if ttl_minutes == -1:
                # Apply PERSIST individually per key (each retried on its own)
                # so that a single failure does not prevent TTL removal on
                # the remaining keys.
                all_keys = [main_key] + (related_keys or [])
                for key in all_keys:
                    persist_with_retry(self._redis, key)

                return True

            # Regular TTL setting
            ttl_seconds = int(ttl_minutes * 60)

            # Apply TTL individually per key (each retried on its own) so
            # that a single EXPIRE failure (e.g. MOVED on Redis Enterprise
            # proxy) does not prevent TTL from being set on the remaining
            # keys.
            all_keys = [main_key] + (related_keys or [])
            for key in all_keys:
                expire_with_retry(self._redis, key, ttl_seconds)

            return True

    def _dump_checkpoint(self, checkpoint: Checkpoint) -> dict[str, Any]:
        """Convert checkpoint to Redis format."""
        type_, data = self.serde.dumps_typed(checkpoint)

        # Decode the serialized data - handle both JSON and msgpack
        if type_ == "json":
            checkpoint_data = cast(dict, orjson.loads(data))
        else:
            checkpoint_data = cast(dict, self.serde.loads_typed((type_, data)))
            if type_ == "msgpack":
                # Msgpack fallback can rehydrate LangChain messages as live Python
                # objects. Normalize the checkpoint back through the JSON serializer
                # so RedisJSON only sees JSON-safe constructor dictionaries.
                checkpoint_data = cast(
                    dict, self._msgpack_to_redis_json(checkpoint_data)
                )

        # Ensure channel_versions are always strings to fix issue #40
        if "channel_versions" in checkpoint_data:
            checkpoint_data["channel_versions"] = {
                k: str(v) for k, v in checkpoint_data["channel_versions"].items()
            }

        # A resumed checkpoint may carry a newer tag; stamp our actual write codec.
        return {**checkpoint_data, "type": type_, "pending_sends": []}

    def _msgpack_to_redis_json(self, value: Any) -> dict[str, Any]:
        """Convert a msgpack-deserialized checkpoint into Redis JSON-safe data."""
        serializer = cast(JsonPlusRedisSerializer, self.serde)
        processed = serializer._preprocess_redis_json(
            value,
            encode_bytes=self._encode_blob,
        )
        json_bytes = orjson.dumps(
            processed,
            default=serializer._default_handler,
            option=orjson.OPT_NON_STR_KEYS,
        )
        return cast(dict, orjson.loads(json_bytes))

    @staticmethod
    def _codec_type(checkpoint: Optional[Mapping[str, Any]]) -> str:
        """Return a stored checkpoint's codec tag; untagged data is legacy JSON."""
        return (checkpoint or {}).get("type", LEGACY_JSON_TYPE)

    def _deserialize_channel_values(
        self, channel_values: dict[str, Any], *, type_: str = LEGACY_JSON_TYPE
    ) -> dict[str, Any]:
        """Deserialize channel values that were stored inline.

        When channel values are stored inline in the checkpoint, they're in their
        serialized form. This method deserializes them back to their original types.

        This specifically handles LangChain message objects that may be stored in their
        serialized format: {'lc': 1, 'type': 'constructor', 'id': [...], 'kwargs': {...}}
        and ensures they are properly reconstructed as message objects.

        ``type_`` is the enclosing checkpoint's persisted codec tag; untagged
        checkpoints default to the legacy JSON decoder.
        """
        if not channel_values:
            return {}

        deserialize = self._recursive_deserialize
        if type_ == REDIS_TYPED_JSON_TYPE:
            # One traversal handles Redis byte markers and typed values together.
            # Passing already revived children through a second reviver would
            # reinterpret escaped literal dictionaries.
            deserialize = partial(
                cast(JsonPlusRedisSerializer, self.serde)._revive_if_needed,
                typed_values=True,
                decode_bytes=self._decode_blob,
            )

        try:
            # Apply recursive deserialization to handle nested structures and LangChain objects
            return deserialize(channel_values)
        except Exception as e:
            logger.warning(
                f"Error deserializing channel values, attempting recovery: {e}"
            )
            # Attempt to recover by processing each channel individually
            recovered = {}
            for key, value in channel_values.items():
                try:
                    recovered[key] = deserialize(value)
                except Exception as inner_e:
                    logger.error(
                        f"Failed to deserialize channel '{key}': {inner_e}. "
                        f"Value will be returned as-is."
                    )
                    recovered[key] = value
            return recovered

    def _recursive_deserialize(self, obj: Any) -> Any:
        """Recursively deserialize LangChain objects and nested structures.

        This method specifically handles the deserialization of LangChain message objects
        that may be stored in their serialized format to prevent MESSAGE_COERCION_FAILURE.

        Args:
            obj: The object to deserialize, which may be a dict, list, or primitive.

        Returns:
            The deserialized object, with LangChain objects properly reconstructed.
        """
        if isinstance(obj, dict):
            # Check if this is a bytes marker from msgpack storage
            if "__bytes__" in obj and len(obj) == 1:
                # Decode base64-encoded bytes
                return self._decode_blob(obj["__bytes__"])

            # Delegate _DeltaSnapshot markers to the serializer (issue #201).
            if obj.get("__delta_snapshot__") is True:
                if hasattr(self.serde, "_revive_if_needed"):
                    revived = {
                        k: self._recursive_deserialize(v) for k, v in obj.items()
                    }
                    return self.serde._revive_if_needed(revived)

            # Check if this is a Send object marker (issue #94)
            if (
                obj.get("__send__") is True
                and "node" in obj
                and "arg" in obj
                and len(obj) == 3
            ):
                try:
                    from langgraph.types import Send

                    return Send(
                        node=obj["node"],
                        arg=self._recursive_deserialize(obj["arg"]),
                    )
                except (ImportError, TypeError, ValueError) as e:
                    logger.debug(
                        "Failed to deserialize Send object: %s", e, exc_info=True
                    )

            # Check if this is a LangChain serialized object
            if obj.get("lc") in (1, 2) and obj.get("type") == "constructor":
                try:
                    # Use the serde's reviver to reconstruct the object

                    if hasattr(self.serde, "_revive_if_needed"):
                        return self.serde._revive_if_needed(obj)
                    elif hasattr(self.serde, "_reviver"):
                        return self.serde._reviver(obj)
                    else:
                        # Log warning if serde doesn't have reviver
                        logger.warning(
                            "Serializer does not have a reviver method. "
                            "LangChain object may not be properly deserialized. "
                            f"Object ID: {obj.get('id')}"
                        )
                        return obj
                except Exception as e:
                    # Provide detailed error message for debugging
                    obj_id = obj.get("id", "unknown")
                    obj_type = (
                        obj.get("id", ["unknown"])[-1]
                        if isinstance(obj.get("id"), list)
                        else "unknown"
                    )
                    logger.error(
                        f"Failed to deserialize LangChain object of type '{obj_type}'. "
                        f"This may cause MESSAGE_COERCION_FAILURE. Error: {e}. "
                        f"Object structure: lc={obj.get('lc')}, type={obj.get('type')}, "
                        f"id={obj_id}"
                    )
                    # Return the object as-is to prevent complete failure
                    return obj
            # Recursively process nested dicts
            return {k: self._recursive_deserialize(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            # Recursively process lists
            return [self._recursive_deserialize(item) for item in obj]
        else:
            # Return primitives as-is
            return obj

    def _dump_writes(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        task_id: str,
        writes: Sequence[tuple[str, Any]],
    ) -> list[dict[str, Any]]:
        """Convert write operations for Redis storage."""
        return [
            {
                "thread_id": to_storage_safe_id(thread_id),
                "checkpoint_ns": to_storage_safe_str(checkpoint_ns),
                "checkpoint_id": to_storage_safe_id(checkpoint_id),
                "task_id": task_id,
                "idx": WRITES_IDX_MAP.get(channel, idx),
                "channel": channel,
                "type": t,
                "blob": self._encode_blob(b),  # Encode bytes to base64 string for Redis
            }
            for idx, (channel, value) in enumerate(writes)
            for t, b in [self.serde.dumps_typed(value)]
        ]

    @staticmethod
    def _validate_list_limit(limit: Optional[int]) -> None:
        if limit is not None and limit < 0:
            raise ValueError("limit must be >= 0")

    @staticmethod
    def _split_metadata_filters(
        filters: Optional[dict[str, Any]],
    ) -> tuple[list[FilterExpression], dict[str, Any]]:
        """Separate indexed predicates from filters matched against decoded metadata."""
        indexed_filters: list[FilterExpression] = []
        metadata_filter: dict[str, Any] = {}
        for key, value in (filters or {}).items():
            if key == "source":
                indexed_filters.append(Tag("source") == value)
            elif key == "step":
                indexed_filters.append(Num("step") == value)
            elif key == "thread_id":
                indexed_filters.append(Tag("thread_id") == to_storage_safe_id(value))
            elif key == "run_id":
                indexed_filters.append(Tag("run_id") == to_storage_safe_id(value))
            else:
                metadata_filter[key] = value
        return indexed_filters, metadata_filter

    def _matching_metadata_documents(
        self, rows: list[list[Any]], metadata_filter: dict[str, Any]
    ) -> Iterator[Document]:
        """Match decoded metadata with InMemorySaver's exact equality semantics."""
        for row in rows:
            # Expiring documents can leave empty rows in an aggregate reply.
            if not row:
                continue
            values = safely_decode(row)
            fields = dict(zip(values[::2], values[1::2]))
            # A damaged document only fails a listing that would return it,
            # as without a custom filter; it doesn't fail every candidate scan.
            checkpoint = orjson.loads(fields.get("$.checkpoint", "{}"))
            metadata = orjson.loads(fields.get("$.metadata", "{}"))
            # The async shallow saver stores metadata as a JSON string.
            if isinstance(metadata, str):
                metadata = orjson.loads(metadata)
            metadata = {
                k.replace("\u0000", ""): (
                    v.replace("\u0000", "") if isinstance(v, str) else v
                )
                for k, v in metadata.items()
            }
            metadata = self._load_metadata(metadata, type_=self._codec_type(checkpoint))
            if all(
                metadata.get(key) == value for key, value in metadata_filter.items()
            ):
                # Aggregation LOAD exposes JSON booleans as 0/1, whereas
                # FT.SEARCH returns "false"/"true" for the same field.
                if fields.get("has_writes") in ("0", "1"):
                    fields["has_writes"] = fields["has_writes"] == "1"
                yield Document(fields.pop("__key"), **fields)

    def _search_metadata_matches(
        self,
        filter_expression: Union[FilterExpression, str],
        return_fields: list[str],
        metadata_filter: dict[str, Any],
        limit: Optional[int],
    ) -> list[Document]:
        """Read all candidates, then order and limit the metadata matches."""
        search_index = cast(SearchIndex, self.checkpoints_index)
        aggregate: Callable[..., Any] = search_index.aggregate
        execute: Callable[..., Any] = cast(Redis, self._redis).execute_command
        if isinstance(self._redis, RedisCluster):
            # Older clients cannot route FT.CURSOR, and a cursor belongs to
            # the node that created it. Capture that node once per listing.
            execute = partial(
                self._redis.execute_command,
                target_nodes=[self._redis.get_default_node()],
            )
            aggregate = partial(_execute_metadata_aggregate, execute, search_index.name)
        request = _metadata_filter_request(filter_expression, return_fields)
        result = _to_aggregate_result(aggregate(request), request)
        docs: list[Document] = []
        try:
            while True:
                if result.cursor is None:
                    raise RedisSearchError("Metadata filter reply has no cursor id")
                docs.extend(
                    self._matching_metadata_documents(result.rows, metadata_filter)
                )
                if not result.cursor.cid:
                    break
                cursor = result.cursor
                result = _to_aggregate_result(aggregate(cursor), cursor)
        finally:
            if result.cursor and result.cursor.cid:
                try:
                    execute("FT.CURSOR", "DEL", search_index.name, result.cursor.cid)
                except (RedisError, RedisClusterException):
                    pass  # The cursor expires after its idle timeout.
        docs.sort(key=lambda doc: doc["checkpoint_id"], reverse=True)
        return docs[:limit] if limit else docs

    async def _asearch_metadata_matches(
        self,
        filter_expression: Union[FilterExpression, str],
        return_fields: list[str],
        metadata_filter: dict[str, Any],
        limit: Optional[int],
    ) -> list[Document]:
        """Async version of _search_metadata_matches."""
        search_index = cast(AsyncSearchIndex, self.checkpoints_index)
        aggregate: Callable[..., Any] = search_index.aggregate
        execute: Callable[..., Any] = cast(AsyncRedis, self._redis).execute_command
        if isinstance(self._redis, AsyncRedisCluster):
            await self._redis.initialize()
            execute = partial(
                self._redis.execute_command,
                target_nodes=[self._redis.get_default_node()],
            )
            aggregate = partial(_execute_metadata_aggregate, execute, search_index.name)
        request = _metadata_filter_request(filter_expression, return_fields)
        result = _to_aggregate_result(await aggregate(request), request)
        docs: list[Document] = []
        try:
            while True:
                if result.cursor is None:
                    raise RedisSearchError("Metadata filter reply has no cursor id")
                docs.extend(
                    self._matching_metadata_documents(result.rows, metadata_filter)
                )
                if not result.cursor.cid:
                    break
                cursor = result.cursor
                result = _to_aggregate_result(await aggregate(cursor), cursor)
        finally:
            if result.cursor and result.cursor.cid:
                try:
                    await execute(
                        "FT.CURSOR", "DEL", search_index.name, result.cursor.cid
                    )
                except (RedisError, RedisClusterException):
                    pass  # The cursor expires after its idle timeout.
        docs.sort(key=lambda doc: doc["checkpoint_id"], reverse=True)
        return docs[:limit] if limit else docs

    def _load_metadata(
        self, metadata: Mapping[str, Any], *, type_: str = LEGACY_JSON_TYPE
    ) -> CheckpointMetadata:
        """Load metadata from Redis-compatible dictionary.

        Args:
            metadata: Dictionary representation from Redis.

        Returns:
            Original metadata dictionary.
        """
        if type_ == REDIS_TYPED_JSON_TYPE:
            return cast(JsonPlusRedisSerializer, self.serde)._revive_if_needed(
                metadata, typed_values=True
            )
        # Legacy metadata is already JSON; preserve its existing read behavior.
        return cast(CheckpointMetadata, metadata)

    def _dump_metadata(self, metadata: CheckpointMetadata) -> str:
        """Convert metadata to a Redis-compatible dictionary.

        Args:
            metadata: Metadata to convert.

        Returns:
            Dictionary representation of metadata for Redis storage.
        """
        type_str, serialized_bytes = self.serde.dumps_typed(metadata)
        # NOTE: we're using JSON serializer (not msgpack), so we need to remove null characters before writing
        return serialized_bytes.decode().replace("\\u0000", "")

    def get_next_version(  # type: ignore[override]
        self, current: Optional[str], channel: ChannelProtocol[Any, Any, Any]
    ) -> str:
        """Generate next version number."""
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"

    def _encode_blob(self, blob: Any) -> str:
        """Encode blob data for Redis storage."""
        if isinstance(blob, bytes):
            return base64.b64encode(blob).decode()
        return blob

    def _decode_blob(self, blob: str) -> bytes:
        """Decode blob data from Redis storage."""
        try:
            return base64.b64decode(blob)
        except (binascii.Error, TypeError):
            # Handle both malformed base64 data and incorrect input types
            return blob.encode() if isinstance(blob, str) else blob

    def _load_writes_from_redis(self, write_key: str) -> List[Tuple[str, str, Any]]:
        """Load writes from Redis JSON storage by key."""
        if not write_key:
            return []

        # Get the full JSON document
        # Cast needed: redis-py types json().get() as List[JsonType] but returns dict
        result = cast(Optional[Dict[str, Any]], self._redis.json().get(write_key))
        if not result:
            return []

        writes = []
        for write in result["writes"]:
            writes.append(
                (
                    write["task_id"],
                    write["channel"],
                    self.serde.loads_typed(
                        (write["type"], self._decode_blob(write["blob"]))
                    ),
                )
            )
        return writes

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store intermediate writes linked to a checkpoint.

        Args:
            config: Configuration of the related checkpoint.
            writes: List of writes to store, each as (channel, value) pair.
            task_id: Identifier for the task creating the writes.
            task_path: Optional path info for the task.
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]

        # Transform writes into appropriate format
        writes_objects = []
        for idx, (channel, value) in enumerate(writes):
            type_, blob = self.serde.dumps_typed(value)
            write_obj = {
                "thread_id": to_storage_safe_id(thread_id),
                "checkpoint_ns": to_storage_safe_str(checkpoint_ns),
                "checkpoint_id": to_storage_safe_id(checkpoint_id),
                "task_id": task_id,
                "task_path": task_path,
                "idx": WRITES_IDX_MAP.get(channel, idx),
                "channel": channel,
                "type": type_,
                "blob": self._encode_blob(
                    blob
                ),  # Encode bytes to base64 string for Redis
            }
            writes_objects.append(write_obj)

        # For each write, check existence and then perform appropriate operation
        with self._redis.json().pipeline(transaction=False) as pipeline:
            # Keep track of keys we're creating
            created_keys = []

            for write_obj in writes_objects:
                idx_value = write_obj["idx"]
                assert isinstance(idx_value, int)
                key = self._make_redis_checkpoint_writes_key(
                    thread_id,
                    checkpoint_ns,
                    checkpoint_id,
                    task_id,
                    idx_value,
                )

                # First check if key exists
                key_exists = self._redis.exists(key) == 1

                if all(w[0] in WRITES_IDX_MAP for w in writes):
                    # UPSERT case - only update specific fields
                    if key_exists:
                        # Update only channel, type, and blob fields
                        pipeline.json().set(key, "$.channel", write_obj["channel"])
                        pipeline.json().set(key, "$.type", write_obj["type"])
                        pipeline.json().set(key, "$.blob", write_obj["blob"])
                    else:
                        # For new records, set the complete object
                        pipeline.json().set(key, "$", write_obj)
                        created_keys.append(key)
                else:
                    # INSERT case - only insert if doesn't exist
                    if not key_exists:
                        pipeline.json().set(key, "$", write_obj)
                        created_keys.append(key)

            pipeline.execute()

            # Apply TTL to newly created keys
            if created_keys and self.ttl_config and "default_ttl" in self.ttl_config:
                self._apply_ttl_to_keys(
                    created_keys[0], created_keys[1:] if len(created_keys) > 1 else None
                )

            # Update checkpoint to indicate it has writes
            if writes_objects:
                checkpoint_key = self._make_redis_checkpoint_key(
                    to_storage_safe_id(thread_id),
                    to_storage_safe_str(checkpoint_ns),
                    to_storage_safe_id(checkpoint_id),
                )
                # Check if the checkpoint exists before updating
                if self._redis.exists(checkpoint_key):
                    # JSON.SET can add new fields at non-root paths for existing documents
                    # Use JSONPath $ to update at root level
                    self._redis.json().set(checkpoint_key, "$.has_writes", True)

    def _load_pending_writes(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> List[PendingWrite]:
        if checkpoint_id is None:
            return []  # Early return if no checkpoint_id

        # Most checkpoints don't have writes, return empty list quickly
        # Quick check: see if write registry exists and has any keys
        write_registry_key = self._key_registry.make_write_keys_zset_key(
            thread_id, checkpoint_ns, checkpoint_id
        )
        registry_exists = self._redis.exists(write_registry_key)

        if not registry_exists:
            # No writes registry means no writes
            return []

        # Use search index instead of keys() to avoid CrossSlot errors
        # Note: All tag fields use sentinel values for consistency
        writes_query = FilterQuery(
            filter_expression=(Tag("thread_id") == to_storage_safe_id(thread_id))
            & (Tag("checkpoint_ns") == to_storage_safe_str(checkpoint_ns))
            & (Tag("checkpoint_id") == to_storage_safe_id(checkpoint_id)),
            return_fields=["task_id", "idx", "channel", "type", "$.blob"],
            num_results=1000,  # Adjust as needed
        )

        writes_results = self.checkpoint_writes_index.search(writes_query)

        # Sort results by idx to maintain order
        sorted_writes = sorted(writes_results.docs, key=lambda x: getattr(x, "idx", 0))

        # Build the writes dictionary
        writes_dict: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for doc in sorted_writes:
            task_id = str(getattr(doc, "task_id", ""))
            idx = str(getattr(doc, "idx", 0))
            blob_data = getattr(doc, "$.blob", "")
            # Ensure blob is bytes for deserialization
            if isinstance(blob_data, str):
                blob_data = blob_data.encode("utf-8")
            writes_dict[(task_id, idx)] = {
                "task_id": task_id,
                "idx": idx,
                "channel": str(getattr(doc, "channel", "")),
                "type": str(getattr(doc, "type", "")),
                "blob": blob_data,
            }

        pending_writes = BaseRedisSaver._load_writes(self.serde, writes_dict)
        return pending_writes

    def _load_pending_writes_with_registry_check(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        checkpoint_has_writes: bool,
        registry_has_writes: bool,
    ) -> List[PendingWrite]:
        """Load pending writes with pre-computed registry check to avoid duplicate Redis calls."""
        if checkpoint_id is None:
            return []  # Early return if no checkpoint_id

        # Pre-computed registry check instead of making another Redis call
        if not registry_has_writes:
            # No writes in registry means no writes to load
            return []

        # Also check checkpoint-level has_writes flag for additional optimization
        if not checkpoint_has_writes:
            return []

        # Fallback to original FT.SEARCH logic since registry indicates writes exist
        # Use search index instead of keys() to avoid CrossSlot errors
        # Note: All tag fields use sentinel values for consistency
        writes_query = FilterQuery(
            filter_expression=(Tag("thread_id") == to_storage_safe_id(thread_id))
            & (Tag("checkpoint_ns") == to_storage_safe_str(checkpoint_ns))
            & (Tag("checkpoint_id") == to_storage_safe_id(checkpoint_id)),
            return_fields=["task_id", "idx", "channel", "type", "$.blob"],
            num_results=1000,  # Adjust as needed
        )

        writes_results = self.checkpoint_writes_index.search(writes_query)

        # Sort results by idx to maintain order
        sorted_writes = sorted(writes_results.docs, key=lambda x: getattr(x, "idx", 0))

        # Build the writes dictionary
        writes_dict: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for doc in sorted_writes:
            task_id = str(getattr(doc, "task_id", ""))
            idx = str(getattr(doc, "idx", 0))
            blob_data = getattr(doc, "$.blob", "")
            # Ensure blob is bytes for deserialization
            if isinstance(blob_data, str):
                blob_data = blob_data.encode("utf-8")
            writes_dict[(task_id, idx)] = {
                "task_id": task_id,
                "idx": idx,
                "channel": str(getattr(doc, "channel", "")),
                "type": str(getattr(doc, "type", "")),
                "blob": blob_data,
            }

        pending_writes = BaseRedisSaver._load_writes(self.serde, writes_dict)
        return pending_writes

    @staticmethod
    def _load_writes(
        serde: SerializerProtocol, task_id_to_data: dict[tuple[str, str], dict]
    ) -> list[PendingWrite]:
        """Deserialize pending writes."""
        writes = [
            (
                task_id,
                data["channel"],
                serde.loads_typed(
                    (data["type"], BaseRedisSaver._decode_blob_static(data["blob"]))
                ),
            )
            for (task_id, _), data in task_id_to_data.items()
        ]
        return writes

    @staticmethod
    def _decode_blob_static(blob: bytes | str) -> bytes:
        """Decode blob data from Redis storage (static method)."""
        try:
            # If it's already bytes, try to decode as base64
            if isinstance(blob, bytes):
                return base64.b64decode(blob)
            # If it's a string, encode to bytes first then decode
            return base64.b64decode(blob.encode("utf-8"))
        except (binascii.Error, TypeError, ValueError):
            # Handle both malformed base64 data and incorrect input types
            return blob.encode("utf-8") if isinstance(blob, str) else blob

    @staticmethod
    def _parse_redis_checkpoint_writes_key(redis_key: str) -> dict:
        # Ensure redis_key is a string
        redis_key = safely_decode(redis_key)

        parts = redis_key.split(REDIS_KEY_SEPARATOR)
        # Ensure we have at least 6 parts
        if len(parts) < 6:
            raise ValueError(
                f"Expected at least 6 parts in Redis key, got {len(parts)}"
            )

        # Extract the first 6 parts regardless of total length
        namespace, thread_id, checkpoint_ns, checkpoint_id, task_id, idx = parts[:6]

        if namespace != CHECKPOINT_WRITE_PREFIX:
            raise ValueError("Expected checkpoint key to start with 'checkpoint'")

        return {
            "thread_id": to_storage_safe_str(thread_id),
            "checkpoint_ns": to_storage_safe_str(checkpoint_ns),
            "checkpoint_id": to_storage_safe_str(checkpoint_id),
            "task_id": task_id,
            "idx": idx,
        }

    @staticmethod
    def _partition_prune_candidates(
        checkpoint_docs: Sequence[Any], keep_last: int
    ) -> Tuple[List[Any], List[Any], set[str]]:
        """Split checkpoint documents into retained and eviction candidates."""
        by_ns: Dict[str, List[Any]] = {}
        for doc in checkpoint_docs:
            namespace = getattr(doc, "checkpoint_ns", "")
            by_ns.setdefault(namespace, []).append(doc)

        retained: List[Any] = []
        eviction_candidates: List[Any] = []
        fully_evicted_ns: set[str] = set()
        for namespace, namespace_docs in by_ns.items():
            sorted_docs = sorted(
                namespace_docs,
                key=lambda doc: getattr(doc, "checkpoint_id", ""),
                reverse=True,
            )
            retained.extend(sorted_docs[:keep_last])
            namespace_candidates = sorted_docs[keep_last:]
            eviction_candidates.extend(namespace_candidates)
            if len(namespace_candidates) == len(namespace_docs):
                fully_evicted_ns.add(namespace)

        return retained, eviction_candidates, fully_evicted_ns

    @staticmethod
    def _prune_checkpoint_query(
        storage_safe_thread_id: str, max_results: int
    ) -> FilterQuery:
        """Search a thread's checkpoints across namespaces, with their parents."""
        return BaseRedisSaver._make_prune_query(
            Tag("thread_id") == storage_safe_thread_id,
            ["checkpoint_ns", "checkpoint_id", "parent_checkpoint_id"],
            max_results,
        )

    @staticmethod
    def _prune_parent_config(config: RunnableConfig, parent_id: str) -> RunnableConfig:
        """Build the lookup config of ``config``'s parent checkpoint."""
        return {"configurable": {**config["configurable"], "checkpoint_id": parent_id}}

    @staticmethod
    def _prune_config_for_doc(thread_id: str, doc: Any) -> RunnableConfig:
        """Build a checkpoint lookup config from a search document."""
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": from_storage_safe_str(
                    getattr(doc, "checkpoint_ns", "")
                ),
                "checkpoint_id": from_storage_safe_id(
                    getattr(doc, "checkpoint_id", "")
                ),
            }
        }

    @staticmethod
    def _prune_checkpoint_identity(config: RunnableConfig) -> Tuple[str, str]:
        """Identify a checkpoint within the current thread's pruning operation."""
        configurable = config["configurable"]
        return (
            to_storage_safe_str(configurable.get("checkpoint_ns", "")),
            to_storage_safe_id(configurable["checkpoint_id"]),
        )

    @staticmethod
    def _parse_prune_checkpoint(results: Sequence[Any]) -> Optional[_PruneCheckpoint]:
        """Parse field-only JSONPath replies without reviving any channel values."""
        channel_names_reply, parent_id_reply, metadata_reply, versions_reply = results
        # OBJKEYS errors on a missing key, while GET returns None. Handle that
        # pair as an expired checkpoint, but propagate other command errors.
        for reply in results:
            if isinstance(reply, ResponseError):
                if reply is channel_names_reply and parent_id_reply is None:
                    continue
                raise reply
        # A None command reply means the key expired, possibly between commands.
        # The later field reads may expire as well.
        if parent_id_reply is None or metadata_reply is None or versions_reply is None:
            return None

        channel_names = _first_jsonpath_value(channel_names_reply)
        # An empty channel map is valid; a missing or non-object map is not.
        if channel_names is None:
            return None
        parent_id = _first_jsonpath_value(parent_id_reply) or ""
        metadata: Any = _first_jsonpath_value(metadata_reply) or {}
        # Metadata is stored as a JSON-encoded string, not a RedisJSON object.
        if isinstance(metadata, (str, bytes)):
            metadata = orjson.loads(metadata)
        counters = metadata.get("counters_since_delta_snapshot")
        versions = _first_jsonpath_value(versions_reply)
        return _PruneCheckpoint(
            channel_names={safely_decode(name) for name in channel_names},
            parent_checkpoint_id=from_storage_safe_id(safely_decode(parent_id)),
            delta_channels=set(counters) if isinstance(counters, dict) else set(),
            # An unreadable version map must not release any history.
            versioned_channels=(
                {safely_decode(name) for name in versions}
                if isinstance(versions, dict)
                else None
            ),
        )

    @classmethod
    def _parse_prune_checkpoints(
        cls, configs: Sequence[RunnableConfig], results: Sequence[Any]
    ) -> Dict[Tuple[str, str], Optional[_PruneCheckpoint]]:
        """Split one pipeline's replies into a summary per queued checkpoint."""
        width = len(results) // len(configs)
        return {
            cls._prune_checkpoint_identity(config): cls._parse_prune_checkpoint(
                results[index * width : (index + 1) * width]
            )
            for index, config in enumerate(configs)
        }

    @classmethod
    def _prune_parent_map(
        cls, thread_id: str, docs: Sequence[Any]
    ) -> Dict[Tuple[str, str], RunnableConfig]:
        """Map each searched checkpoint to its parent, when the search found it."""
        searched: Dict[Tuple[str, str], Tuple[RunnableConfig, str]] = {}
        for doc in docs:
            config = cls._prune_config_for_doc(thread_id, doc)
            parent_id = from_storage_safe_id(getattr(doc, "parent_checkpoint_id", ""))
            searched[cls._prune_checkpoint_identity(config)] = (config, parent_id)

        parents: Dict[Tuple[str, str], RunnableConfig] = {}
        for identity, (config, parent_id) in searched.items():
            if not parent_id:
                continue
            parent_identity = cls._prune_checkpoint_identity(
                cls._prune_parent_config(config, parent_id)
            )
            if parent_identity in searched:
                parents[identity] = searched[parent_identity][0]
        return parents

    @classmethod
    def _prune_read_batch(
        cls,
        config: RunnableConfig,
        parents: Dict[Tuple[str, str], RunnableConfig],
        cache: AbstractSet[Tuple[str, str]],
        size: int,
    ) -> Tuple[List[RunnableConfig], int]:
        """Batch ``config`` with uncached searched ancestors; return the next size.

        Only ancestors the prune search returned are prefetched. A parent it did
        not return is read on demand when the walk reaches it.
        """
        batch = [config]
        identity = cls._prune_checkpoint_identity(config)
        batched = {identity}
        while len(batch) < size:
            parent = parents.get(identity)
            if parent is None:
                break
            identity = cls._prune_checkpoint_identity(parent)
            # Stop at a cycle in stored ancestry; the walk itself reports it.
            if identity in batched or identity in cache:
                break
            batch.append(parent)
            batched.add(identity)
        return batch, min(2 * size, _PRUNE_READ_BATCH_LIMIT)

    def _queue_prune_checkpoint_read(
        self, pipeline: Any, config: RunnableConfig
    ) -> None:
        """Queue only the fields needed by pruning; never refresh their TTLs."""
        configurable = config["configurable"]
        key = self._make_redis_checkpoint_key(
            configurable["thread_id"],
            configurable.get("checkpoint_ns", ""),
            configurable["checkpoint_id"],
        )
        pipeline.json().objkeys(key, "$.checkpoint.channel_values")
        pipeline.json().get(key, "$.parent_checkpoint_id")
        pipeline.json().get(key, "$.metadata")
        pipeline.json().get(key, "$.checkpoint.channel_versions")

    @classmethod
    def _advance_delta_prune_dependencies(
        cls,
        config: RunnableConfig,
        checkpoint: _PruneCheckpoint,
        remaining: Optional[set[str]],
    ) -> Tuple[set[str], Optional[RunnableConfig]]:
        """Preserve dependencies of this checkpoint and its retained descendants."""
        unresolved = set(remaining or ())
        # A checkpoint kept as reconstruction support is still exposed by list()
        # and can be resumed. Its other channels must remain reconstructible too.
        unresolved.update(checkpoint.delta_channels)
        unresolved.difference_update(checkpoint.channel_names)
        # A channel without a version here was never written at or before this
        # checkpoint, so no older ancestor holds its writes. LangGraph skips such
        # channels when replaying. Its first write, if any, is on this checkpoint,
        # which the caller protects before following the parent.
        if checkpoint.versioned_channels is not None:
            unresolved.intersection_update(checkpoint.versioned_channels)
        parent_config: Optional[RunnableConfig] = None
        if unresolved and checkpoint.parent_checkpoint_id:
            parent_config = cls._prune_parent_config(
                config, checkpoint.parent_checkpoint_id
            )
        return unresolved, parent_config

    @staticmethod
    def _finalize_prune_candidates(
        eviction_candidates: Sequence[Any],
        fully_evicted_ns: set[str],
        protected: AbstractSet[Tuple[str, str]],
    ) -> Tuple[List[Any], set[str]]:
        """Remove protected DeltaChannel history from the eviction plan."""
        to_evict = [
            doc
            for doc in eviction_candidates
            if (
                getattr(doc, "checkpoint_ns", ""),
                getattr(doc, "checkpoint_id", ""),
            )
            not in protected
        ]
        protected_namespaces = {namespace for namespace, _ in protected}
        return to_evict, fully_evicted_ns - protected_namespaces

    @staticmethod
    def _resolve_prune_keep_last(
        thread_ids: Sequence[str], strategy: str, keep_last: Optional[int]
    ) -> int:
        """Validate shared pruning arguments and resolve the retention count."""
        if strategy not in ("keep_latest", "delete"):
            raise ValueError(
                f"strategy must be 'keep_latest' or 'delete', got {strategy!r}"
            )
        if isinstance(thread_ids, (str, bytes, bytearray)):
            raise ValueError(
                "``thread_ids`` must be a sequence of thread IDs, e.g. [thread_id]"
            )
        if not thread_ids:
            raise ValueError("``thread_ids`` must be a non-empty sequence")
        if keep_last is None:
            return 0 if strategy == "delete" else 1
        try:
            keep_last = index(keep_last)
        except TypeError as exc:
            raise ValueError(
                f"``keep_last`` must be an integer, got {keep_last!r}"
            ) from exc
        if keep_last < 0:
            raise ValueError(f"``keep_last`` must be >= 0, got {keep_last}")
        return keep_last

    @staticmethod
    def _validate_prune_search_result(
        result: Result, *, thread_id: str, max_results: int
    ) -> None:
        """Reject partial search results before deleting any keys for this thread."""
        returned = len(result.docs)
        if result.total > returned:
            raise ValueError(
                f"Cannot safely prune thread {thread_id!r}: "
                f"search returned {returned} of {result.total} records "
                f"(max_results={max_results}). Increase max_results and retry."
            )

    @staticmethod
    def _make_prune_query(
        filter_expression: FilterExpression,
        return_fields: List[str],
        max_results: int,
    ) -> FilterQuery:
        """Build a prune search that runs without a query timeout.

        Under Search's default ON_TIMEOUT=RETURN policy, a timed-out search
        returns a partial set whose total equals its returned count, so
        ``_validate_prune_search_result`` cannot detect it. ``TIMEOUT 0``
        disables the query timeout for this search only, without reading or
        changing deployment-wide configuration (FT.CONFIG is not available on
        Redis Cloud or Redis Software). Redis 8.10+ still caps it when
        ``search-workers`` is 0; see the pruning docs for that limitation.
        """
        query = FilterQuery(
            filter_expression=filter_expression,
            return_fields=return_fields,
            num_results=max_results,
        )
        query.timeout(0)
        return query

    @staticmethod
    def _make_prune_writes_query(
        storage_safe_thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        max_results: int,
    ) -> FilterQuery:
        """Find the writes of one checkpoint, scoped to its full identity."""
        return BaseRedisSaver._make_prune_query(
            (Tag("thread_id") == storage_safe_thread_id)
            & (Tag("checkpoint_ns") == checkpoint_ns)
            & (Tag("checkpoint_id") == checkpoint_id),
            ["checkpoint_ns", "checkpoint_id", "task_id", "idx"],
            max_results,
        )

    def _make_redis_checkpoint_key(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> str:
        return REDIS_KEY_SEPARATOR.join(
            [
                self._checkpoint_prefix,
                str(to_storage_safe_id(thread_id)),
                to_storage_safe_str(checkpoint_ns),
                str(to_storage_safe_id(checkpoint_id)),
            ]
        )

    def _make_redis_checkpoint_latest_key(
        self, thread_id: str, checkpoint_ns: str
    ) -> str:
        """Build the latest-checkpoint pointer key."""
        storage_safe_thread_id = str(to_storage_safe_id(thread_id))
        storage_safe_checkpoint_ns = to_storage_safe_str(checkpoint_ns)

        return REDIS_KEY_SEPARATOR.join(
            [
                f"{self._checkpoint_prefix}_latest",
                storage_safe_thread_id,
                storage_safe_checkpoint_ns,
            ]
        )

    def _make_redis_checkpoint_writes_key(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        task_id: str,
        idx: Optional[int],
    ) -> str:
        storage_safe_thread_id = str(to_storage_safe_id(thread_id))
        storage_safe_checkpoint_ns = to_storage_safe_str(checkpoint_ns)
        storage_safe_checkpoint_id = str(to_storage_safe_id(checkpoint_id))

        if idx is None:
            return REDIS_KEY_SEPARATOR.join(
                [
                    self._checkpoint_write_prefix,
                    storage_safe_thread_id,
                    storage_safe_checkpoint_ns,
                    storage_safe_checkpoint_id,
                    task_id,
                ]
            )

        return REDIS_KEY_SEPARATOR.join(
            [
                self._checkpoint_write_prefix,
                storage_safe_thread_id,
                storage_safe_checkpoint_ns,
                storage_safe_checkpoint_id,
                task_id,
                str(idx),
            ]
        )
