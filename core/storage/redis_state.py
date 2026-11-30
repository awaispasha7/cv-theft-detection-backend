from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import redis


@dataclass(frozen=True)
class RedisState:
    client: Any


def create_redis(redis_url: str) -> RedisState:
    # from_url never connects: a Redis that is down shows up on the first command, which then gives up after 0.5 s
    client = redis.Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=0.5, socket_timeout=0.5)
    return RedisState(client=client)


