from __future__ import annotations

import asyncio
import json
import threading
import weakref
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from .config import DB_PATH, TENANT_ID
from .database import connect
from . import feishu

REMINDER_DEDUP_HOURS = 24
_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()
_LOCK_GUARD = threading.Lock()


def _send_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    with _LOCK_GUARD:
        lock = _LOCKS.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            _LOCKS[loop] = lock
        return lock


async def _send_text(text: str) -> dict[str, Any]:
    return await feishu.send_text_message(text)


def _parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _iso(value: datetime) -> str:
    return value.replace(microsecond=0).isoformat().replace("+00:00", "Z")


async def notify_missing_evidence(
    reminders: list[dict[str, Any]],
    *,
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
    now: datetime | None = None,
    sender: Callable[[str], Awaitable[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Send one Feishu reminder per project/missing-set within a 24h window."""
    if not reminders:
        return []
    send = sender or _send_text
    current = now or datetime.now(timezone.utc)
    cutoff = current - timedelta(hours=REMINDER_DEDUP_HOURS)
    results: list[dict[str, Any]] = []

    async with _send_lock():
        due: list[tuple[dict[str, Any], str]] = []
        with connect(Path(db_path)) as conn:
            for reminder in reminders:
                project_id = int(reminder["project_id"])
                signature = json.dumps(sorted(reminder.get("missing_types") or []), ensure_ascii=False)
                recent = conn.execute(
                    """
                    SELECT sent_at FROM recall_reminder_log
                    WHERE tenant_id = ? AND project_id = ? AND signature = ? AND status = 'sent'
                    ORDER BY id DESC LIMIT 1
                    """,
                    (tenant_id, project_id, signature),
                ).fetchone()
                last_sent = _parse_utc(recent["sent_at"]) if recent else None
                if last_sent is not None and last_sent >= cutoff:
                    results.append(
                        {
                            "project_id": project_id,
                            "supplier_name": reminder.get("supplier_name"),
                            "status": "deduplicated",
                            "signature": signature,
                        }
                    )
                    continue
                due.append((reminder, signature))

        for reminder, signature in due:
            message = reminder.get("message") or (
                f"供应商 {reminder.get('supplier_name')} 的采购项目 #{reminder.get('project_id')} "
                f"缺少：{reminder.get('missing_labels') or reminder.get('missing_types')}"
            )
            try:
                response = await send(str(message))
                status = "sent" if response.get("status") == "sent" else "failed"
                detail = json.dumps(
                    {
                        "detail": response.get("detail"),
                        "webhook": response.get("webhook"),
                    },
                    ensure_ascii=False,
                )
            except Exception as exc:
                status = "failed"
                detail = json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)

            with connect(Path(db_path)) as conn:
                conn.execute(
                    """
                    INSERT INTO recall_reminder_log(
                        tenant_id, project_id, supplier_name, signature,
                        channel, status, detail, sent_at
                    ) VALUES (?, ?, ?, ?, 'feishu_webhook', ?, ?, ?)
                    """,
                    (
                        tenant_id,
                        int(reminder["project_id"]),
                        str(reminder.get("supplier_name") or ""),
                        signature,
                        status,
                        detail,
                        _iso(current),
                    ),
                )
            results.append(
                {
                    "project_id": int(reminder["project_id"]),
                    "supplier_name": reminder.get("supplier_name"),
                    "status": status,
                    "signature": signature,
                }
            )

    return results
