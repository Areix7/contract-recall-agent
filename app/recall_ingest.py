from __future__ import annotations

import asyncio
import hashlib
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from .config import DATA_DIR, DB_PATH, TENANT_ID
from .document_extractor import extract_document
from .database import connect, utc_now
from . import recall_retrieval, recall_service, recall_store
from .qwen3vl_agent_model import get_agent_model


MAX_UPLOAD_BYTES = 25 * 1024 * 1024
UPLOAD_STAGING_DIR = DATA_DIR / "uploads"


def _existing_upload(upload_id: str, tenant_id: str, db_path: Path | str) -> dict[str, Any] | None:
    with connect(Path(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM ingested_documents WHERE tenant_id = ? AND upload_id = ?",
            (tenant_id, upload_id),
        ).fetchone()
    if row is None:
        return None
    extraction = {}
    try:
        import json

        extraction = json.loads(row["extracted_json"] or "{}")
    except Exception:
        extraction = {}
    return {
        "created": False,
        "document_id": int(row["id"]),
        "project_id": row["project_id"],
        "supplier_id": int(row["supplier_id"]),
        "supplier_name": row["supplier_name_raw"],
        "upload_id": upload_id,
        "file_sha256": row["file_sha256"],
        "duplicate_of_document_id": row["duplicate_of_document_id"],
        "project_status": None,
        "missing_types": [],
        "extraction": recall_service._sanitize_extracted(extraction),
        "idempotent_replay": True,
    }


async def ingest_uploaded_pdf(
    *,
    content: bytes,
    filename: str,
    role: str,
    upload_id: str | None = None,
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
    storage_dir: Path | str = recall_store.RECALL_DOCUMENTS_DIR,
) -> dict[str, Any]:
    """Save one D-drive upload, extract it with Qwen3-VL, and ingest atomically."""
    normalized_role = (role or "employee").strip().lower()
    if normalized_role not in {"employee", "finance", "boss"}:
        raise recall_service.RecallPermissionError(f"role '{role}' is not allowed")
    safe_name = Path(str(filename or "document.pdf")).name or "document.pdf"
    if not safe_name.lower().endswith(".pdf"):
        raise ValueError("只支持 PDF 文件")
    if not content:
        raise ValueError("上传文件为空")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(f"PDF 超过 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB 上限")
    if not content.lstrip().startswith(b"%PDF-"):
        raise ValueError("文件内容不是有效 PDF")

    recall_store.init_recall_db(Path(db_path))
    digest = hashlib.sha256(content).hexdigest()
    normalized_upload_id = str(upload_id or f"local:{digest}").strip()
    if not normalized_upload_id:
        normalized_upload_id = f"local:{digest}"
    existing = await asyncio.to_thread(_existing_upload, normalized_upload_id, tenant_id, db_path)
    if existing is not None:
        if normalized_role == "employee":
            return {
                "status": "already_ingested",
                "created": False,
                "document_id": existing["document_id"],
                "upload_id": normalized_upload_id,
                "idempotent_replay": True,
            }
        return {"status": "already_ingested", **existing}

    UPLOAD_STAGING_DIR.mkdir(parents=True, exist_ok=True)
    staging_path = UPLOAD_STAGING_DIR / f"{digest}_{safe_name}"
    if not staging_path.is_file() or staging_path.read_bytes() != content:
        staging_path.write_bytes(content)

    started = time.perf_counter()
    extraction = await asyncio.to_thread(extract_document, staging_path)
    extract_seconds = round(time.perf_counter() - started, 3)
    event = {
        "upload_id": normalized_upload_id,
        "filename": safe_name,
        "local_source_path": str(staging_path),
        "source": "local_upload",
        "source_sender": f"local:{normalized_role}",
        "received_at": utc_now(),
    }
    ingested = await asyncio.to_thread(
        recall_store.process_feishu_event,
        event,
        extraction,
        tenant_id=tenant_id,
        db_path=db_path,
        storage_dir=storage_dir,
    )
    recall_service.clear_read_cache()
    recall_retrieval.clear_evidence_cache()
    if not ingested.get("created"):
        result = {
            "status": "already_ingested",
            **ingested,
            "idempotent_replay": True,
        }
    else:
        result = {
            "status": "ingested",
            **ingested,
            "extraction_seconds": extract_seconds,
            "extraction_engine": extraction.get("extraction_engine"),
            "extraction_quality": extraction.get("quality") or {},
            "extraction": recall_service._sanitize_extracted(extraction),
            "model": get_agent_model().status(),
        }
    if normalized_role == "employee":
        return {
            "status": result["status"],
            "created": result.get("created", False),
            "document_id": result.get("document_id"),
            "upload_id": normalized_upload_id,
            "idempotent_replay": result.get("idempotent_replay", False),
            "project_status": result.get("project_status"),
            "missing_types": result.get("missing_types", []),
            "extraction_seconds": extract_seconds,
        }
    with suppress(OSError):
        staging_path.unlink()
    return result
