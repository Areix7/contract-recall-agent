from __future__ import annotations

import copy
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any


def database_token(db_path: Path | str) -> tuple[Any, ...]:
    target = Path(db_path).resolve()
    parts: list[Any] = [str(target)]
    for suffix in ("", "-wal"):
        path = Path(str(target) + suffix)
        try:
            stat = path.stat()
            parts.append((suffix, stat.st_size, stat.st_mtime_ns, stat.st_ino))
        except OSError:
            parts.append((suffix, None))
    return tuple(parts)


class TTLCache:
    """Small bounded cache that returns defensive copies of stored values."""

    def __init__(self, size: int, ttl: float) -> None:
        self._items: OrderedDict[tuple[Any, ...], tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._size = max(1, int(size))
        self._ttl = max(0.1, float(ttl))

    def get(self, key: tuple[Any, ...]) -> Any | None:
        now = time.monotonic()
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if expires_at <= now:
                self._items.pop(key, None)
                return None
            self._items.move_to_end(key)
            return copy.deepcopy(value)

    def put(self, key: tuple[Any, ...], value: Any) -> None:
        with self._lock:
            self._items[key] = (time.monotonic() + self._ttl, copy.deepcopy(value))
            self._items.move_to_end(key)
            while len(self._items) > self._size:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


def env_cache(prefix: str, *, default_size: int = 128, default_ttl: float = 300.0) -> TTLCache:
    return TTLCache(
        int(os.getenv(f"{prefix}_SIZE", str(default_size))),
        float(os.getenv(f"{prefix}_TTL", str(default_ttl))),
    )
