# Stores

LangGraph stores provide persistent key-value storage that is independent of graph execution history. While checkpoints capture per-thread, per-step state, stores hold long-lived data that can be shared across threads and accessed by any graph node.

`langgraph-checkpoint-redis` implements the LangGraph `BaseStore` interface using Redis with optional vector search.

## Stores vs Checkpoints

The distinction between stores and checkpoints is fundamental:

| | Checkpoints | Stores |
|---|---|---|
| **Scope** | Per-thread execution history | Cross-thread shared memory |
| **Lifetime** | Tied to a conversation thread | Independent of any thread |
| **Access pattern** | Sequential (latest or by ID) | Random (by namespace and key) |
| **Use case** | Conversation state, resumption | User profiles, learned preferences, shared knowledge |

A store is the right choice when data needs to outlive a single conversation or be accessible from multiple concurrent threads.

## Namespaces and Keys

Store items are organized into a two-level hierarchy:

- **Namespace** -- A tuple of strings forming a hierarchical path, such as `("users", "user-123", "preferences")`.
- **Key** -- A string identifying a specific item within the namespace.

This structure supports flexible data organization:

```python
from langgraph.store.redis import RedisStore

store = RedisStore(conn=redis_client)
store.setup()

# Store a user preference
store.put(("users", "user-123", "preferences"), "theme", {"value": "dark"})

# Retrieve it
item = store.get(("users", "user-123", "preferences"), "theme")

# List all items under a namespace prefix
items = store.search(("users", "user-123"))
```

## How Redis Stores Items

Each store item is a JSON document stored via RedisJSON:

```json
{
    "prefix": "users\\.user\\-123\\.preferences",
    "namespace_exact": "7573657273.757365722d313233.707265666572656e636573",
    "namespace_prefixes": "7573657273,7573657273.757365722d313233,7573657273.757365722d313233.707265666572656e636573",
    "key": "theme",
    "value": "{\"value\": \"dark\"}",
    "created_at": 1700000000,
    "updated_at": 1700000000,
    "doc_id": "01ARZ3NDEKTSV4RRFFQ69G5FAV"
}
```

The document key in Redis is `store:{ulid}`, with the generated ULID also stored in `doc_id` for stable listing order. Calling `put()` with the same namespace and key replaces the existing item.

Namespace reads use two case-sensitive TAG fields. `namespace_exact` encodes the full namespace, while `namespace_prefixes` contains that path and all its ancestors. Each label is UTF-8 hex, periods separate labels, and commas separate ancestor paths. Exact lookups combine `namespace_exact` with `key`; prefix searches filter on `namespace_prefixes` before ranking or pagination. The TEXT field `prefix` remains for cleanup queries and namespace reconstruction. Vector documents carry the same namespace TAG fields.

Namespace matching is case-sensitive and respects whole labels: `("users",)` matches descendants such as `("users", "user-123")`, but neither `("Users",)` nor `("user",)` matches those items.

Use `put()` or `aput()` to populate the metadata consistently. Documents written directly without the TAG fields are invisible to namespace-filtered reads. For existing stores, follow [Upgrading Existing Stores](../user_guide/stores.md#upgrading-existing-stores) before using the new read path.

## Vector Search Integration

Stores optionally support vector search for semantic retrieval. When configured with an `IndexConfig`, the store computes embeddings for designated text fields and stores them alongside the item:

```python
from langchain_openai import OpenAIEmbeddings
from langgraph.store.redis import RedisStore

store = RedisStore(
    conn=redis_client,
    index={
        "dims": 1536,
        "embed": OpenAIEmbeddings(model="text-embedding-3-small"),
        "fields": ["text"],
    },
)
store.setup()

# Store an item with searchable text
store.put(("notes",), "idea-1", {"text": "Redis is great for caching"})

# Semantic search
results = store.search(("notes",), query="database performance")
```

Vector embeddings are stored in separate Redis documents (`store_vectors:{uuid}`, then `store_vectors:{uuid}:1` and so on when an item has several embedded texts) with their own RediSearch index. A search scores an item by its closest vector. This separation keeps the primary store index lightweight while enabling vector similarity queries via RediSearch's vector search capabilities.

### Vector Configuration

The `IndexConfig` accepts:

- **`dims`** -- Dimensionality of the embedding vectors.
- **`embed`** -- An embeddings provider (any LangChain `Embeddings` implementation).
- **`fields`** -- List of field names within the stored value to embed. The text from these fields is extracted and embedded automatically on `put()`.
- **`distance_type`** -- The similarity metric (`"cosine"`, `"l2"`, or `"ip"`). Defaults to `"cosine"`.

## Cross-Thread Memory

Because store items exist outside the checkpoint system, they are accessible from any thread. This enables patterns like:

- **User profiles** -- Store user preferences under `("users", user_id)` and read them from any conversation thread.
- **Learned facts** -- An agent can store facts it learns during one conversation and retrieve them in future conversations.
- **Shared knowledge** -- Multiple agents or graphs can read and write to shared namespaces.

LangGraph's `Store` is injected into graph nodes via the `store` parameter:

```python
from langgraph.store.base import BaseStore

def my_node(state, config, *, store: BaseStore):
    user_id = config["configurable"]["user_id"]
    prefs = store.get(("users", user_id, "preferences"), "settings")
    # Use preferences in the node logic
    ...
```

## TTL Support

Stores support the same TTL mechanism as checkpoints. Items can have a per-item TTL set at write time, or a default TTL applied to all items. See the [TTL Management](ttl.md) page for details.

## Namespace Operations

The store supports listing and filtering namespaces:

```python
# List all namespaces matching a pattern
namespaces = store.list_namespaces(prefix=("users",))

# List with depth limiting
namespaces = store.list_namespaces(prefix=("users",), max_depth=2)
```

This is useful for discovering what data exists in the store without knowing specific keys.
