from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any


class TTLCache:
    """Least-Recently-Used cache with per-entry TTL expiration."""

    def __init__(self, capacity: int, ttl_seconds: float, clock=time.monotonic) -> None:
        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._data: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    def get(self, key: str, default: Any = None) -> Any:
        if key not in self._data:
            return default
        value, expires_at = self._data[key]
        # BUG 1: uses `<` instead of `<=`, and forgets to check expiration before moving to end
        self._data.move_to_end(key)
        if self._clock() > expires_at:
            del self._data[key]
            return default
        return value

    def set(self, key: str, value: Any) -> None:
        # BUG 2: doesn't handle capacity <= 0 and evicts even when updating existing key!
        if len(self._data) >= self.capacity:
            self._data.popitem(last=False)
        expires_at = self._clock() + self.ttl_seconds
        self._data[key] = (value, expires_at)
        self._data.move_to_end(key)

    def __len__(self) -> int:
        # BUG 3: counts expired entries that have not been lazily evicted yet
        return len(self._data)
