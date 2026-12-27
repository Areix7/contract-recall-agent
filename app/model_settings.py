from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import (
    MODEL_SETTINGS_PATH,
    MODELS_ROOT,
    RECALL_AGENT_LOAD_4BIT,
    RECALL_AGENT_MODEL_ID,
    RECALL_AGENT_MODEL_PATH,
)


def _normalize_path(value: str | Path) -> Path:
    text = str(value or "").strip()
    drive_match = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if drive_match:
        drive = drive_match.group(1).lower()
        rest = drive_match.group(2).replace("\\", "/").lstrip("/")
        text = f"/mnt/{drive}/{rest}"
    return Path(text)


def _display_path(path: Path) -> str:
    text = str(path)
    drive_match = re.match(r"^/mnt/([A-Za-z])/(.*)$", text)
    if drive_match:
        return f"{drive_match.group(1).upper()}:\\" + drive_match.group(2).replace("/", "\\")
    return text


def normalize_model_settings(
    *,
    model_id: str | None = None,
    model_path: str | Path | None = None,
    load_4bit: bool | None = None,
) -> dict[str, Any]:
    normalized_id = str(model_id or "").strip()
    if not normalized_id:
        raise ValueError("model_id is required")
    normalized_path = _normalize_path(model_path if model_path is not None else "")
    if not normalized_path.is_dir():
        raise ValueError(f"model directory does not exist: {normalized_path}")
    if not (normalized_path / "config.json").is_file():
        raise ValueError(f"model directory is missing config.json: {normalized_path}")
    if isinstance(load_4bit, str):
        load_4bit = load_4bit.strip().lower() not in {"", "0", "false", "no", "off"}
    return {
        "model_id": normalized_id,
        "model_path": str(normalized_path),
        "load_4bit": RECALL_AGENT_LOAD_4BIT if load_4bit is None else bool(load_4bit),
    }


def load_model_settings() -> dict[str, Any]:
    defaults = {
        "model_id": RECALL_AGENT_MODEL_ID,
        "model_path": str(RECALL_AGENT_MODEL_PATH),
        "load_4bit": RECALL_AGENT_LOAD_4BIT,
    }
    if not MODEL_SETTINGS_PATH.is_file():
        return defaults
    try:
        stored = json.loads(MODEL_SETTINGS_PATH.read_text(encoding="utf-8"))
        return normalize_model_settings(
            model_id=stored.get("model_id") or defaults["model_id"],
            model_path=stored.get("model_path") or defaults["model_path"],
            load_4bit=stored.get("load_4bit", defaults["load_4bit"]),
        )
    except Exception:
        return defaults


def save_model_settings(
    *,
    model_id: str,
    model_path: str | Path,
    load_4bit: bool,
) -> dict[str, Any]:
    settings = normalize_model_settings(
        model_id=model_id,
        model_path=model_path,
        load_4bit=load_4bit,
    )
    temporary = MODEL_SETTINGS_PATH.with_suffix(".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(MODEL_SETTINGS_PATH)
    return settings


def discover_models(current_settings: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    current = current_settings or load_model_settings()
    current_path = _normalize_path(current["model_path"]).resolve()
    roots = [MODELS_ROOT]
    if current_path.parent not in roots and current_path.parent.is_dir():
        roots.append(current_path.parent)

    found: dict[str, dict[str, Any]] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir(), key=lambda item: item.name.lower()):
            if not child.is_dir():
                continue
            try:
                resolved = child.resolve()
            except OSError:
                resolved = child
            has_config = (child / "config.json").is_file()
            if not has_config and resolved != current_path:
                continue
            model_id = (
                current["model_id"]
                if resolved == current_path
                else child.name
            )
            found[str(resolved)] = {
                "model_id": model_id,
                "model_path": str(resolved),
                "display_path": _display_path(resolved),
                "ready": has_config,
            }

    if current_path.is_dir():
        found.setdefault(
            str(current_path),
            {
                "model_id": current["model_id"],
                "model_path": str(current_path),
                "display_path": _display_path(current_path),
                "ready": (current_path / "config.json").is_file(),
            },
        )
    return sorted(found.values(), key=lambda item: (not item["ready"], item["model_id"].lower()))
