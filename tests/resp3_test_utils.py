"""Client settings and version gates shared by the RESP3 test modules."""

from __future__ import annotations

import pytest
import redis
import redisvl


def _major_minor(version: str) -> tuple[int, int]:
    major, minor = version.split(".")[:2]
    return int(major), int(minor)


# redisvl parses the FT.SEARCH replies of protocol=3 clients from 0.32.0, which
# both the store and the checkpoint savers rely on.
_requires_redisvl_resp3_search = pytest.mark.skipif(
    _major_minor(redisvl.__version__) < (0, 32),
    reason="RESP3 clients need redisvl >= 0.32.0",
)

# Each setting gives redis-py's search replies a different shape:
# - protocol=3: the reply Redis sent, with keys and values as bytes or, with
#   decode_responses, as str.
# - no protocol given: RESP2 before redis-py 8; from 8, RESP3 on the wire with
#   replies parsed into the RESP2 objects.
# - legacy_responses=False (redis-py 8 only): redis-py's newer reply shapes,
#   over RESP3 by default or over RESP2 with protocol=2.
RESP3_CLIENTS = [
    pytest.param(
        {"protocol": 3}, id="resp3-bytes", marks=_requires_redisvl_resp3_search
    ),
    pytest.param(
        {"protocol": 3, "decode_responses": True},
        id="resp3-str",
        marks=_requires_redisvl_resp3_search,
    ),
    pytest.param({}, id="client-default"),
]
if redis.VERSION >= (8, 0, 0):
    RESP3_CLIENTS += [
        pytest.param({"legacy_responses": False}, id="unified-responses"),
        pytest.param(
            {"protocol": 2, "legacy_responses": False}, id="unified-responses-resp2"
        ),
    ]
