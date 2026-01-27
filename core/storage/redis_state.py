from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import redis


@dataclass(frozen=True)
class RedisState:
    client: Any


def create_redis(redis_url: str) -> RedisState:
    client = redis.Redis.from_url(redis_url, decode_responses=True)
    return RedisState(client=client)


