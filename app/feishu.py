from __future__ import annotations

import json
import os
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from .config import (
    FEISHU_INGEST_SETTINGS_PATH,
    FEISHU_REMINDER_SETTINGS_PATH,
    FEISHU_WEBHOOK_URL,
)

INGEST_FIELDS = (
    "app_id",
    "app_secret",
    "verify_token",
    "encrypt_key",
    "bot_name",
    "source_chat_id",
)
INGEST_ENV_NAMES = {
    "app_id": "FEISHU_APP_ID",
    "app_secret": "FEISHU_APP_SECRET",
    "verify_token": "FEISHU_VERIFY_TOKEN",
    "encrypt_key": "FEISHU_ENCRYPT_KEY",
    "bot_name": "FEISHU_BOT_NAME",
    "source_chat_id": "FEISHU_SOURCE_CHAT_ID",
}


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _write_private_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    with suppress(OSError):
        os.chmod(temporary, 0o600)
    temporary.replace(path)


def redact_endpoint(url: str | None) -> str:
    if not url:
        return "未配置"
    try:
        parts = urlsplit(url)
        segments = [part for part in parts.path.split("/") if part]
        if segments:
            last = segments[-1]
            segments[-1] = f"{last[:4]}***{last[-4:]}" if len(last) > 8 else "***"
        path = "/" + "/".join(segments) if segments else ""
        return urlunsplit((parts.scheme, parts.netloc, path, "", ""))
    except Exception:
        return "已配置"


def _validate_http_url(url: str) -> str:
    value = str(url or "").strip()
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("Webhook URL 必须是完整的 http:// 或 https:// 地址")
    return value


def _current_webhook() -> tuple[str, str]:
    stored = _read_json(FEISHU_REMINDER_SETTINGS_PATH)
    if "webhook_url" in stored:
        return str(stored.get("webhook_url") or "").strip(), "settings"
    if FEISHU_WEBHOOK_URL:
        return FEISHU_WEBHOOK_URL, "environment"
    return "", "none"


def public_reminder_settings() -> dict[str, Any]:
    url, source = _current_webhook()
    return {
        "configured": bool(url),
        "endpoint_redacted": redact_endpoint(url),
        "source": source,
        "replaceable": True,
        "detail": "Webhook 负责发送缺单提醒，不能读取飞书群文件。",
    }


def save_reminder_settings(webhook_url: str) -> dict[str, Any]:
    url = _validate_http_url(webhook_url)
    _write_private_json(FEISHU_REMINDER_SETTINGS_PATH, {"webhook_url": url})
    return public_reminder_settings()


def clear_reminder_settings() -> dict[str, Any]:
    _write_private_json(FEISHU_REMINDER_SETTINGS_PATH, {"webhook_url": ""})
    return public_reminder_settings()


def webhook_configured() -> bool:
    url, _ = _current_webhook()
    return bool(url)


def _success(response: httpx.Response, body: Any) -> bool:
    if not response.is_success:
        return False
    if isinstance(body, dict):
        if "code" in body:
            return body.get("code") == 0
        if "StatusCode" in body:
            return body.get("StatusCode") == 0
    return True


async def send_text_message(text: str, timeout: float = 15.0) -> dict[str, Any]:
    url, source = _current_webhook()
    redacted = redact_endpoint(url)
    if not url:
        return {
            "status": "skipped",
            "detail": "飞书提醒 Webhook 未配置",
            "response": None,
            "webhook": redacted,
            "provider": "feishu_webhook",
            "source": source,
        }
    payload = {"msg_type": "text", "content": {"text": text}}
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            response = await client.post(url, json=payload)
        try:
            body: Any = response.json()
        except Exception:
            body = {"raw_text": response.text[:500]}
        return {
            "status": "sent" if _success(response, body) else "failed",
            "detail": f"HTTP {response.status_code}",
            "response": body,
            "webhook": redacted,
            "provider": "feishu_webhook",
            "source": source,
        }
    except Exception as exc:
        return {
            "status": "failed",
            "detail": f"{type(exc).__name__}: {exc}",
            "response": None,
            "webhook": redacted,
            "provider": "feishu_webhook",
            "source": source,
        }


def _ingest_values() -> dict[str, str]:
    stored = _read_json(FEISHU_INGEST_SETTINGS_PATH)
    values: dict[str, str] = {}
    for field in INGEST_FIELDS:
        value = stored.get(field)
        if value in (None, ""):
            value = os.getenv(INGEST_ENV_NAMES[field], "")
        values[field] = str(value or "").strip()
    return values


def public_ingest_settings() -> dict[str, Any]:
    values = _ingest_values()
    present = {field: bool(values.get(field)) for field in INGEST_FIELDS}
    required = ["app_id", "app_secret"]
    missing = [field for field in required if not present[field]]
    credentials_saved = not missing
    return {
        "connected": False,
        "configured": False,
        "credentials_saved": credentials_saved,
        "fields_present": present,
        "required_fields": required,
        "missing_required": missing,
        "client_installed": False,
        "detail": (
            "企业自建应用凭据已保存在本地；长连接收件客户端尚未安装，因此当前不能宣称已接入飞书收件。"
            if credentials_saved
            else "尚未提供企业自建应用 App ID / App Secret；当前仅保留事件回放数据。"
        ),
    }


def save_ingest_settings(payload: dict[str, Any]) -> dict[str, Any]:
    values = _ingest_values()
    for field in INGEST_FIELDS:
        if field not in payload:
            continue
        candidate = str(payload.get(field) or "").strip()
        if candidate:
            values[field] = candidate
    _write_private_json(FEISHU_INGEST_SETTINGS_PATH, values)
    return public_ingest_settings()


def ingest_status() -> dict[str, Any]:
    return public_ingest_settings()
