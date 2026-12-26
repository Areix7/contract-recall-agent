from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("LINKCRUX_DATA_DIR", str(ROOT / "data")))
DB_PATH = Path(os.getenv("LINKCRUX_DB_PATH", str(DATA_DIR / "contracts.sqlite3")))
LOG_DIR = DATA_DIR / "logs"
RECALL_DIR = DATA_DIR / "recall"
RECALL_DOCUMENTS_DIR = RECALL_DIR / "documents"
MODEL_SETTINGS_PATH = DATA_DIR / "model_settings.json"
FEISHU_REMINDER_SETTINGS_PATH = DATA_DIR / "feishu_reminder_settings.json"
FEISHU_INGEST_SETTINGS_PATH = DATA_DIR / "feishu_ingest_settings.json"

for directory in (DATA_DIR, LOG_DIR, RECALL_DIR, RECALL_DOCUMENTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

FEISHU_WEBHOOK_URL = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
TENANT_ID = os.getenv("LINKCRUX_TENANT_ID", "linkcrux-demo").strip()
APP_HOST = os.getenv("LINKCRUX_APP_HOST", "127.0.0.1").strip()
APP_PORT = int(os.getenv("LINKCRUX_APP_PORT", "8775"))

RECALL_AGENT_MODEL_ID = os.getenv(
    "LINKCRUX_RECALL_AGENT_MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct"
)
RECALL_AGENT_MODEL_PATH = Path(
    os.getenv(
        "LINKCRUX_RECALL_AGENT_MODEL_PATH",
        str(ROOT / "models" / "Qwen3-VL-4B-Instruct"),
    )
)
MODELS_ROOT = Path(os.getenv("LINKCRUX_MODELS_ROOT", str(ROOT / "models")))
RECALL_AGENT_LOAD_4BIT = os.getenv(
    "LINKCRUX_RECALL_AGENT_LOAD_4BIT", "1"
).lower() not in {"0", "false", "no", "off"}
