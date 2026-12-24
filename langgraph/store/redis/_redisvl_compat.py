"""Copies of redisvl fixes that no redisvl release ships yet.

- Escaping for store keys in ``@key:{...}`` tag queries: the tag value
  handling of ``TokenEscaper.for_tags()`` from
  https://github.com/redis/redis-vl-python/pull/837 (at f665bc4).
- FT.AGGREGATE replies on RESP3 clients: ``to_aggregate_result()`` from
  https://github.com/redis/redis-vl-python/pull/836 (at 8dc9085), without the
  ``total`` and ``warnings`` it also sets, which the store does not read.

Each part has a TODO saying when it can go.
"""

from __future__ import annotations

import re
from typing import Any, Optional, cast

from redis.commands.search.aggregation import AggregateResult, Cursor
from redis.exceptions import ResponseError

_QUERY_SYNTAX = ",.<>{}[]\\\"':;!@#$%^&()-+=~/ "
# Store keys are literal values, so wildcards are escaped too.
_WILDCARDS = "*?"
# The query parser reads these as a term break inside a tag value unless they
# are escaped.
_TAG_SEPARATORS = "`\t\n\r\x0b\x0c"
# Redis trims these from both ends of a tag value when it indexes it (on JSON
# too, because the store's key fields set SEPARATOR ","), so they stay
# unescaped at the ends of a key and the query drops them the same way.
_TAG_EDGE_WHITESPACE = "\t\n\r\x0b\x0c"


def _char_class(chars: str) -> str:
    return "[" + "".join(re.escape(char) for char in chars) + "]"


class _TagValueEscaper:
    """Escape a literal tag value the way ``TokenEscaper.for_tags()`` does."""

    _escaped_chars_re: re.Pattern[str] = re.compile(
        _char_class(_QUERY_SYNTAX + _WILDCARDS + "|" + _TAG_SEPARATORS)
    )

    def escape(self, value: str) -> str:
        if not isinstance(value, str):
            raise TypeError(
                f"Value must be a string object for token escaping, got type {type(value)}"
            )
        core = value.strip(_TAG_EDGE_WHITESPACE)
        if not core:
            return value
        start = len(value) - len(value.lstrip(_TAG_EDGE_WHITESPACE))
        end = start + len(core)
        escaped = self._escaped_chars_re.sub(r"\\\g<0>", core)
        return value[:start] + escaped + value[end:]


# TODO(https://github.com/redis/redis-vl-python/pull/837): once a redisvl
# release ships TokenEscaper.for_tags(), replace this with
# `_tag_escaper = TokenEscaper.for_tags()` and delete the rest of this module.
_tag_escaper = _TagValueEscaper()


# TODO(https://github.com/redis/redis-vl-python/pull/836): once a redisvl
# release ships it, SearchIndex.aggregate() and AsyncSearchIndex.aggregate()
# return an AggregateResult on RESP3 too. Then call them directly here and in
# the checkpoint savers' list() helpers (langgraph/checkpoint/redis/base.py),
# and delete _value() and _to_aggregate_result().
def _value(mapping: dict[Any, Any], key: str, default: Any = None) -> Any:
    """A RESP3 map entry, whether the client decoded its keys or not."""
    return mapping.get(key, mapping.get(key.encode(), default))


def _to_aggregate_result(reply: Any, request: Any = None) -> AggregateResult:
    """An FT.AGGREGATE reply as an ``AggregateResult`` on any protocol.

    On a client created with ``protocol=3``, redis-py returns the reply Redis
    sent: a map, or ``[map, cursor_id]`` for an aggregate run WITHCURSOR and
    for each cursor read. It is converted here, with rows in RESP2's flat ``[name, value, ...]``
    shape. Anything else, such as the ``AggregateResult`` redis-py builds from
    a RESP2 reply, is returned unchanged. When ``request`` is a ``Cursor``, its
    cid is updated in place and it becomes the result's cursor, as redis-py
    does on RESP2.
    """
    if isinstance(reply, AggregateResult):
        return reply

    if not isinstance(reply, (dict, list)):
        return cast(AggregateResult, reply)

    has_cursor = False
    cursor_id = 0
    if isinstance(reply, list):
        data = reply[0] if len(reply) > 0 else {}
        cursor_id = int(reply[1]) if len(reply) > 1 else 0
        has_cursor = True
    else:
        data = reply

    if not isinstance(data, dict):
        return cast(AggregateResult, reply)

    err = _value(data, "error")
    if err:
        if isinstance(err, bytes):
            err = err.decode("utf-8", errors="replace")
        raise ResponseError(str(err))

    rows: list[list[Any]] = []
    raw_results = _value(data, "results", [])
    if isinstance(raw_results, list):
        for item in raw_results:
            if isinstance(item, dict):
                attrs = _value(item, "extra_attributes")
                if isinstance(attrs, dict):
                    rows.append([part for pair in attrs.items() for part in pair])
                else:
                    rows.append([])
            elif isinstance(item, list):
                rows.append(list(item))
            else:
                rows.append([])

    cursor: Optional[Cursor] = None
    if has_cursor:
        if isinstance(request, Cursor):
            request.cid = cursor_id
            cursor = request
        else:
            cursor = Cursor(cursor_id)

    return AggregateResult(rows, cursor, None)  # type: ignore[arg-type]
