"""Search indices that give FT.SEARCH and FT.AGGREGATE replies one shape.

On a RESP2 connection redis-py parses FT.SEARCH into a ``Result`` and
FT.AGGREGATE into an ``AggregateResult``. On a RESP3 connection
(``protocol=3``) it returns the map Redis sent instead: FT.SEARCH as
``{"total_results": n, "results": [{"id": ..., "extra_attributes": {...}}]}``,
FT.AGGREGATE as the same map, and a cursor read as ``[map, cursor_id]``. Keys
and values are ``bytes`` unless the client decodes responses.

The store, and redisvl's ``query()`` and ``paginate()`` (which go through
``search()``), read ``.docs``, ``.rows`` and ``.cursor``. These subclasses
rebuild the RESP2 objects from a RESP3 reply, so every caller sees one shape
whichever protocol the client speaks.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Union

from redis.commands.search.aggregation import AggregateRequest, AggregateResult, Cursor
from redis.commands.search.query import Query
from redis.commands.search.result import Result
from redisvl.index import AsyncSearchIndex, SearchIndex


def _get(reply: Mapping[Any, Any], key: str, default: Any = None) -> Any:
    """A RESP3 map entry, whether the client decoded its keys or not."""
    if key in reply:
        return reply[key]
    return reply.get(key.encode(), default)


def _flat_fields(document: Mapping[Any, Any]) -> list[Any]:
    """A RESP3 result's fields as the flat ``[name, value, ...]`` list RESP2 sends."""
    fields = _get(document, "extra_attributes") or {}
    return [item for pair in fields.items() for item in pair]


def _query_of(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Query:
    """The Query a search() call runs; redis-py wraps a bare string the same way."""
    query = args[0] if args else kwargs["query"]
    return query if isinstance(query, Query) else Query(query)


def search_result(reply: Any, query: Query) -> Result:
    """``reply`` as a redis-py ``Result``. A RESP2 reply already is one."""
    if not isinstance(reply, Mapping):
        return reply
    flat: list[Any] = [_get(reply, "total_results", 0)]
    for document in _get(reply, "results") or []:
        flat.append(_get(document, "id"))
        if query._with_scores:
            flat.append(_get(document, "score"))
        if query._with_payloads:
            flat.append(_get(document, "payload"))
        if not query._no_content:
            flat.append(_flat_fields(document))
    return Result(
        flat,
        not query._no_content,
        has_payload=query._with_payloads,
        with_scores=query._with_scores,
        field_encodings=getattr(query, "_return_fields_decode_as", None),
    )


def aggregate_result(
    reply: Any, query: Union[AggregateRequest, Cursor]
) -> AggregateResult:
    """``reply`` as a redis-py ``AggregateResult``. A RESP2 reply already is
    one. Rows keep RESP2's flat ``[name, value, ...]`` shape, and a cursor read
    gets its cursor as redis-py would set it."""
    if isinstance(reply, AggregateResult):
        return reply
    cursor: Optional[Cursor] = None
    if isinstance(reply, (list, tuple)):
        reply, cursor_id = reply[0], int(reply[1])
        if isinstance(query, Cursor):
            query.cid = cursor_id
            cursor = query
        else:
            cursor = Cursor(cursor_id)
    rows = [_flat_fields(document) for document in _get(reply, "results") or []]
    return AggregateResult(rows, cursor, None)  # type: ignore[arg-type]


class StoreSearchIndex(SearchIndex):
    """A ``SearchIndex`` whose search() and aggregate() return redis-py's RESP2
    result objects on a RESP3 client too."""

    def search(self, *args: Any, **kwargs: Any) -> Result:
        return search_result(super().search(*args, **kwargs), _query_of(args, kwargs))

    def aggregate(self, *args: Any, **kwargs: Any) -> AggregateResult:
        query = args[0] if args else kwargs["query"]
        return aggregate_result(super().aggregate(*args, **kwargs), query)


class AsyncStoreSearchIndex(AsyncSearchIndex):
    """The async counterpart of ``StoreSearchIndex``."""

    async def search(self, *args: Any, **kwargs: Any) -> Result:
        reply = await super().search(*args, **kwargs)
        return search_result(reply, _query_of(args, kwargs))

    async def aggregate(self, *args: Any, **kwargs: Any) -> AggregateResult:
        query = args[0] if args else kwargs["query"]
        return aggregate_result(await super().aggregate(*args, **kwargs), query)
