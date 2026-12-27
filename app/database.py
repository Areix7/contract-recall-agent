from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .config import DB_PATH, TENANT_ID


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@contextmanager
def connect(path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA synchronous = NORMAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(path: Path = DB_PATH) -> None:
    with connect(path) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL,
                contract_id INTEGER,
                contract_code TEXT,
                event_type TEXT NOT NULL,
                actor TEXT NOT NULL,
                detail_json TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_audit_tenant_created
                ON audit_events(tenant_id, created_at);
            """
        )


def record_audit(
    conn: sqlite3.Connection,
    event_type: str,
    actor: str,
    *,
    contract_id: int | None = None,
    contract_code: str | None = None,
    detail: dict[str, Any] | None = None,
    tenant_id: str = TENANT_ID,
) -> None:
    conn.execute(
        """
        INSERT INTO audit_events(
            tenant_id, contract_id, contract_code, event_type, actor, detail_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            tenant_id,
            contract_id,
            contract_code,
            event_type,
            actor,
            json.dumps(detail or {}, ensure_ascii=False),
            utc_now(),
        ),
    )
