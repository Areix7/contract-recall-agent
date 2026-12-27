from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
import threading
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import DATA_DIR, DB_PATH, TENANT_ID
from .database import connect, init_db, record_audit, utc_now

DOCUMENT_TYPES = ("contract", "purchase_order", "invoice", "payment_receipt")
DOCUMENT_TYPE_LABELS = {
    "contract": "采购合同",
    "purchase_order": "采购订单",
    "invoice": "增值税发票",
    "payment_receipt": "付款电子回单",
}
GROUP_WINDOW_DAYS = 90
AMOUNT_TOLERANCE = 0.01
RECYCLE_DAYS = 30

RECALL_DIR = DATA_DIR / "recall"
RECALL_DOCUMENTS_DIR = RECALL_DIR / "documents"
_INGEST_LOCK = threading.Lock()
_INITIALIZED_DATABASES: dict[Path, tuple[int, int]] = {}


RECALL_SCHEMA = """
CREATE TABLE IF NOT EXISTS suppliers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    supplier_name TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(tenant_id, normalized_name)
);

CREATE TABLE IF NOT EXISTS cooperation_projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    supplier_id INTEGER NOT NULL REFERENCES suppliers(id),
    product_model TEXT,
    amount REAL,
    purchase_date TEXT,
    payment_date TEXT,
    status TEXT NOT NULL DEFAULT 'incomplete' CHECK(status IN ('incomplete', 'complete')),
    missing_types_json TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(missing_types_json)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ingested_documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    upload_id TEXT NOT NULL,
    document_type TEXT NOT NULL CHECK(document_type IN ('contract', 'purchase_order', 'invoice', 'payment_receipt')),
    supplier_id INTEGER NOT NULL REFERENCES suppliers(id),
    supplier_name_raw TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'feishu',
    source_chat_id TEXT,
    source_message_id TEXT,
    source_file_key TEXT,
    source_sender TEXT,
    filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    file_sha256 TEXT NOT NULL,
    contract_number TEXT,
    order_number TEXT,
    product_model TEXT,
    amount REAL,
    purchase_date TEXT,
    payment_date TEXT,
    payer_account TEXT,
    payee_account TEXT,
    receipt_key TEXT,
    project_id INTEGER REFERENCES cooperation_projects(id) ON DELETE SET NULL,
    duplicate_of_document_id INTEGER REFERENCES ingested_documents(id),
    extracted_json TEXT NOT NULL CHECK(json_valid(extracted_json)),
    received_at TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    removed_at TEXT,
    recycle_until TEXT,
    purged_at TEXT,
    UNIQUE(tenant_id, upload_id)
);

CREATE TABLE IF NOT EXISTS recall_field_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES ingested_documents(id) ON DELETE CASCADE,
    field_name TEXT NOT NULL,
    value TEXT NOT NULL,
    page INTEGER NOT NULL DEFAULT 1 CHECK(page >= 1),
    bbox_json TEXT NOT NULL CHECK(json_valid(bbox_json)),
    confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
    crop_path TEXT,
    source_engine TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recall_reminder_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    project_id INTEGER NOT NULL REFERENCES cooperation_projects(id) ON DELETE CASCADE,
    supplier_name TEXT NOT NULL,
    signature TEXT NOT NULL,
    channel TEXT NOT NULL DEFAULT 'feishu_webhook',
    status TEXT NOT NULL,
    detail TEXT,
    sent_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_suppliers_name ON suppliers(tenant_id, normalized_name);
CREATE INDEX IF NOT EXISTS idx_projects_supplier ON cooperation_projects(tenant_id, supplier_id, status);
CREATE INDEX IF NOT EXISTS idx_documents_supplier ON ingested_documents(tenant_id, supplier_id, document_type);
CREATE INDEX IF NOT EXISTS idx_documents_project ON ingested_documents(project_id);
CREATE INDEX IF NOT EXISTS idx_documents_hash ON ingested_documents(tenant_id, file_sha256);
CREATE INDEX IF NOT EXISTS idx_documents_receipt_key ON ingested_documents(tenant_id, receipt_key);
CREATE INDEX IF NOT EXISTS idx_evidence_document ON recall_field_evidence(document_id);
CREATE INDEX IF NOT EXISTS idx_reminder_lookup ON recall_reminder_log(tenant_id, project_id, signature, sent_at);
"""


def normalize_supplier_name(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value or "").casefold()
    return "".join(normalized.split())


def normalize_model(value: str | None) -> str:
    if not value:
        return ""
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    return "".join(normalized.split())


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _utc_from_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def init_recall_db(path: Path | str = DB_PATH) -> None:
    target = Path(path)
    resolved = target.resolve()
    with _INGEST_LOCK:
        if target.is_file():
            try:
                stat = target.stat()
                identity = (stat.st_dev, stat.st_ino)
                if _INITIALIZED_DATABASES.get(resolved) == identity:
                    return
            except OSError:
                pass
        init_db(target)
        with connect(target) as conn:
            conn.executescript(RECALL_SCHEMA)
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(ingested_documents)").fetchall()
            }
            if "order_number" not in columns:
                conn.execute("ALTER TABLE ingested_documents ADD COLUMN order_number TEXT")
        try:
            stat = target.stat()
            _INITIALIZED_DATABASES[resolved] = (stat.st_dev, stat.st_ino)
        except OSError:
            pass


def _get_supplier_by_name(conn: sqlite3.Connection, tenant_id: str, supplier_name: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM suppliers WHERE tenant_id = ? AND normalized_name = ?",
        (tenant_id, normalize_supplier_name(supplier_name)),
    ).fetchone()


def _get_or_create_supplier(conn: sqlite3.Connection, tenant_id: str, supplier_name: str, now: str) -> sqlite3.Row:
    normalized = normalize_supplier_name(supplier_name)
    existing = conn.execute(
        "SELECT * FROM suppliers WHERE tenant_id = ? AND normalized_name = ?",
        (tenant_id, normalized),
    ).fetchone()
    if existing is not None:
        return existing
    conn.execute(
        """
        INSERT OR IGNORE INTO suppliers(tenant_id, supplier_name, normalized_name, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (tenant_id, supplier_name.strip(), normalized, now, now),
    )
    return conn.execute(
        "SELECT * FROM suppliers WHERE tenant_id = ? AND normalized_name = ?",
        (tenant_id, normalized),
    ).fetchone()


def _safe_filename(filename: str) -> str:
    return Path(filename).name or "document.pdf"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_feishu_upload_id(tenant_id: str, event: dict[str, Any]) -> str:
    explicit = str(event.get("upload_id") or "").strip()
    if explicit:
        return explicit
    message_id = str(event.get("source_message_id") or "").strip()
    file_key = str(event.get("source_file_key") or "").strip()
    if message_id and file_key:
        return f"feishu:{message_id}:{file_key}"
    raise ValueError("Feishu event requires upload_id or source_message_id + source_file_key")


def _copy_into_storage(
    source_path: Path,
    storage_dir: Path,
    tenant_id: str,
    upload_id: str,
    filename: str,
    file_sha256: str,
) -> Path:
    storage_dir.mkdir(parents=True, exist_ok=True)
    prefix = hashlib.sha256(f"{tenant_id}:{upload_id}".encode("utf-8")).hexdigest()[:16]
    target = storage_dir / f"{prefix}_{_safe_filename(filename)}"
    if not target.exists():
        shutil.copy2(source_path, target)
    return target


def _validate_extraction(extraction: dict[str, Any]) -> dict[str, Any]:
    document_type = str(extraction.get("document_type") or "").strip()
    if document_type not in DOCUMENT_TYPES:
        raise ValueError(f"Unsupported document_type: {document_type}")
    supplier_name = str(extraction.get("supplier_name") or "").strip()
    if not supplier_name:
        raise ValueError("supplier_name is required")
    fields = extraction.get("fields") or []
    if (
        not isinstance(fields, list)
        or not any(
            isinstance(item, dict) and item.get("field_name") == "supplier_name"
            for item in fields
        )
    ):
        raise ValueError("supplier_name evidence is required")
    amount = extraction.get("amount")
    if amount is not None:
        amount = float(amount)
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError("amount must be a positive finite number")
    return {
        "document_type": document_type,
        "supplier_name": supplier_name,
        "contract_number": extraction.get("contract_number"),
        "order_number": extraction.get("order_number"),
        "product_model": extraction.get("product_model"),
        "amount": amount,
        "purchase_date": extraction.get("purchase_date"),
        "payment_date": extraction.get("payment_date"),
        "payer_account": extraction.get("payer_account"),
        "payee_account": extraction.get("payee_account"),
        "receipt_key": extraction.get("receipt_key"),
        "fields": fields,
        "raw": extraction,
    }


def _find_existing_receipt(
    conn: sqlite3.Connection,
    tenant_id: str,
    supplier_id: int,
    receipt_key: str,
) -> sqlite3.Row | None:
    return conn.execute(
        """
        SELECT * FROM ingested_documents
        WHERE tenant_id = ? AND supplier_id = ?
          AND document_type = 'payment_receipt'
          AND receipt_key = ?
          AND removed_at IS NULL AND purged_at IS NULL
        ORDER BY id LIMIT 1
        """,
        (tenant_id, supplier_id, receipt_key),
    ).fetchone()


def _project_anchor_date(project: sqlite3.Row) -> date | None:
    return (
        _parse_date(project["purchase_date"])
        or _parse_date(project["payment_date"])
        or _parse_date(project["created_at"])
    )


def _doc_anchor_date(doc: dict[str, Any]) -> date | None:
    return (
        _parse_date(doc.get("purchase_date"))
        or _parse_date(doc.get("payment_date"))
        or _parse_date(doc.get("received_at"))
    )


def _score_project_candidate(doc: dict[str, Any], project: sqlite3.Row) -> tuple[int, float] | None:
    doc_amount = doc.get("amount")
    project_amount = project["amount"]
    amount_diff = 0.0
    if doc_amount is not None and project_amount is not None:
        amount_diff = abs(float(doc_amount) - float(project_amount))
        if amount_diff > AMOUNT_TOLERANCE:
            return None

    doc_model = normalize_model(doc.get("product_model"))
    project_model = normalize_model(project["product_model"])
    if doc_model and project_model and doc_model != project_model:
        return None

    doc_date = _doc_anchor_date(doc)
    project_date = _project_anchor_date(project)
    if doc_date and project_date:
        days = abs((doc_date - project_date).days)
        if days > GROUP_WINDOW_DAYS:
            return None
    else:
        days = GROUP_WINDOW_DAYS

    return days, amount_diff


def _find_project_for_document(
    conn: sqlite3.Connection,
    tenant_id: str,
    supplier_id: int,
    doc: dict[str, Any],
) -> sqlite3.Row | None:
    projects = conn.execute(
        """
        SELECT p.* FROM cooperation_projects p
        WHERE p.tenant_id = ? AND p.supplier_id = ?
          AND EXISTS (
              SELECT 1 FROM ingested_documents d
              WHERE d.project_id = p.id AND d.removed_at IS NULL AND d.purged_at IS NULL
          )
        ORDER BY p.id DESC
        """,
        (tenant_id, supplier_id),
    ).fetchall()
    scored: list[tuple[tuple[int, float], sqlite3.Row]] = []
    for project in projects:
        existing_types = {
            row["document_type"]
            for row in conn.execute(
                """
                SELECT document_type FROM ingested_documents
                WHERE project_id = ? AND removed_at IS NULL AND purged_at IS NULL
                """,
                (project["id"],),
            )
        }
        # Without a reliable contract number, two documents of the same type
        # may be separate purchases or revisions. Do not guess; finance can
        # merge them explicitly later.
        if doc.get("document_type") in existing_types:
            continue
        score = _score_project_candidate(doc, project)
        if score is not None:
            scored.append((score, project))
    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1]["id"]))
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return None
    return scored[0][1]


def _create_project(conn: sqlite3.Connection, tenant_id: str, supplier_id: int, doc: dict[str, Any], now: str) -> int:
    cursor = conn.execute(
        """
        INSERT INTO cooperation_projects(
            tenant_id, supplier_id, product_model, amount, purchase_date,
            payment_date, status, missing_types_json, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, 'incomplete', ?, ?, ?)
        """,
        (
            tenant_id,
            supplier_id,
            doc.get("product_model"),
            doc.get("amount"),
            doc.get("purchase_date"),
            doc.get("payment_date"),
            json.dumps(list(DOCUMENT_TYPES), ensure_ascii=False),
            now,
            now,
        ),
    )
    return int(cursor.lastrowid)


def _fill_project_fields(conn: sqlite3.Connection, project_id: int, doc: dict[str, Any], now: str) -> None:
    project = conn.execute("SELECT * FROM cooperation_projects WHERE id = ?", (project_id,)).fetchone()
    if project is None:
        return
    updates: dict[str, Any] = {}
    for key in ("product_model", "amount", "purchase_date", "payment_date"):
        if project[key] is None and doc.get(key) is not None:
            updates[key] = doc[key]
    if updates:
        updates["updated_at"] = now
        assignments = ", ".join(f"{key} = ?" for key in updates)
        conn.execute(
            f"UPDATE cooperation_projects SET {assignments} WHERE id = ?",
            (*updates.values(), project_id),
        )


def recompute_project(conn: sqlite3.Connection, project_id: int, now: str | None = None) -> dict[str, Any]:
    now = now or utc_now()
    rows = conn.execute(
        """
        SELECT document_type FROM ingested_documents
        WHERE project_id = ? AND removed_at IS NULL AND purged_at IS NULL
        """,
        (project_id,),
    ).fetchall()
    present = {row["document_type"] for row in rows}
    missing = [kind for kind in DOCUMENT_TYPES if kind not in present]
    status = "complete" if not missing else "incomplete"
    conn.execute(
        """
        UPDATE cooperation_projects
        SET status = ?, missing_types_json = ?, updated_at = ?
        WHERE id = ?
        """,
        (status, json.dumps(missing, ensure_ascii=False), now, project_id),
    )
    return {"project_id": project_id, "status": status, "missing_types": missing}


def process_feishu_event(
    event: dict[str, Any],
    extraction: dict[str, Any],
    *,
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
    storage_dir: Path | str = RECALL_DOCUMENTS_DIR,
) -> dict[str, Any]:
    """Auto-ingest one Feishu file after local extraction; no draft state."""
    source_path = Path(str(event.get("local_source_path") or ""))
    if not source_path.is_file():
        raise FileNotFoundError(f"Source file not found: {source_path}")
    upload_id = make_feishu_upload_id(tenant_id, event)
    filename = _safe_filename(str(event.get("filename") or source_path.name))
    extraction_data = _validate_extraction(extraction)
    now = utc_now()
    received_at = str(event.get("received_at") or now)
    file_sha256 = _sha256_file(source_path)

    with _INGEST_LOCK, connect(Path(db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            "SELECT * FROM ingested_documents WHERE tenant_id = ? AND upload_id = ?",
            (tenant_id, upload_id),
        ).fetchone()
        if existing is not None:
            return {
                "created": False,
                "document_id": int(existing["id"]),
                "project_id": existing["project_id"],
                "upload_id": upload_id,
            }

        supplier = _get_or_create_supplier(conn, tenant_id, extraction_data["supplier_name"], now)
        supplier_id = int(supplier["id"])
        receipt_key = extraction_data.get("receipt_key")
        duplicate_of = None
        project_id = None
        if extraction_data["document_type"] == "payment_receipt":
            receipt_key = receipt_key or file_sha256
            duplicate = _find_existing_receipt(conn, tenant_id, supplier_id, str(receipt_key))
            if duplicate is not None:
                duplicate_of = int(duplicate["id"])
                project_id = duplicate["project_id"]

        stored_path = _copy_into_storage(
            source_path,
            Path(storage_dir),
            tenant_id,
            upload_id,
            filename,
            file_sha256,
        )
        doc_values = {
            "tenant_id": tenant_id,
            "upload_id": upload_id,
            "document_type": extraction_data["document_type"],
            "supplier_id": supplier_id,
            "supplier_name_raw": extraction_data["supplier_name"],
            "source": str(event.get("source") or "feishu"),
            "source_chat_id": event.get("source_chat_id"),
            "source_message_id": event.get("source_message_id"),
            "source_file_key": event.get("source_file_key"),
            "source_sender": event.get("source_sender"),
            "filename": filename,
            "stored_path": str(stored_path),
            "file_sha256": file_sha256,
            "contract_number": extraction_data["contract_number"],
            "order_number": extraction_data["order_number"],
            "product_model": extraction_data["product_model"],
            "amount": extraction_data["amount"],
            "purchase_date": extraction_data["purchase_date"],
            "payment_date": extraction_data["payment_date"],
            "payer_account": extraction_data["payer_account"],
            "payee_account": extraction_data["payee_account"],
            "receipt_key": receipt_key,
            "project_id": project_id,
            "duplicate_of_document_id": duplicate_of,
            "extracted_json": json.dumps(extraction, ensure_ascii=False),
            "received_at": received_at,
            "ingested_at": now,
        }
        assignments = ", ".join(doc_values)
        placeholders = ", ".join("?" for _ in doc_values)
        cursor = conn.execute(
            f"INSERT INTO ingested_documents({assignments}) VALUES({placeholders})",
            tuple(doc_values.values()),
        )
        document_id = int(cursor.lastrowid)

        for field in extraction_data["fields"]:
            raw_bbox = field.get("bbox_json", field.get("bbox", {}))
            bbox_json = raw_bbox if isinstance(raw_bbox, str) else json.dumps(raw_bbox, ensure_ascii=False)
            conn.execute(
                """
                INSERT INTO recall_field_evidence(
                    document_id, field_name, value, page, bbox_json,
                    confidence, crop_path, source_engine, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    str(field.get("field_name") or "unknown"),
                    str(field.get("value") or ""),
                    int(field.get("page") or 1),
                    bbox_json,
                    float(field.get("confidence") or 0.0),
                    field.get("crop_path"),
                    str(field.get("source_engine") or "replay"),
                    now,
                ),
            )

        if duplicate_of is None:
            if project_id is None:
                matched = _find_project_for_document(conn, tenant_id, supplier_id, extraction_data)
                project_id = int(matched["id"]) if matched is not None else _create_project(
                    conn, tenant_id, supplier_id, extraction_data, now
                )
                _fill_project_fields(conn, project_id, extraction_data, now)
            conn.execute(
                "UPDATE ingested_documents SET project_id = ? WHERE id = ?",
                (project_id, document_id),
            )
        elif project_id is None:
            raise RuntimeError("Duplicate receipt refers to a document without a project")

        project_state = recompute_project(conn, project_id, now)
        conn.execute(
            "UPDATE ingested_documents SET project_id = ? WHERE id = ?",
            (project_id, document_id),
        )
        record_audit(
            conn,
            "recall_document_ingested",
            str(event.get("source_sender") or event.get("source") or "feishu"),
            contract_code=extraction_data["contract_number"],
            detail={
                "document_id": document_id,
                "project_id": project_id,
                "document_type": extraction_data["document_type"],
                "supplier_name": extraction_data["supplier_name"],
                "upload_id": upload_id,
                "duplicate_of_document_id": duplicate_of,
            },
            tenant_id=tenant_id,
        )
        if project_state["missing_types"]:
            record_audit(
                conn,
                "recall_missing_evidence_detected",
                "workflow:recall",
                contract_code=extraction_data["contract_number"],
                detail={
                    "project_id": project_id,
                    "missing_types": project_state["missing_types"],
                    "supplier_name": supplier["supplier_name"],
                },
                tenant_id=tenant_id,
            )

    return {
        "created": True,
        "document_id": document_id,
        "project_id": project_id,
        "supplier_id": supplier_id,
        "supplier_name": supplier["supplier_name"],
        "upload_id": upload_id,
        "file_sha256": file_sha256,
        "duplicate_of_document_id": duplicate_of,
        "project_status": project_state["status"],
        "missing_types": project_state["missing_types"],
    }


def _document_dicts(conn: sqlite3.Connection, rows: Iterable[sqlite3.Row]) -> list[dict[str, Any]]:
    row_list = list(rows)
    if not row_list:
        return []
    ids = [int(row["id"]) for row in row_list]
    placeholders = ",".join("?" for _ in ids)
    evidence_rows = conn.execute(
        f"""
        SELECT document_id, field_name, value, page, bbox_json, confidence, crop_path, source_engine
        FROM recall_field_evidence WHERE document_id IN ({placeholders}) ORDER BY id
        """,
        ids,
    ).fetchall()
    evidence_by_document: dict[int, list[dict[str, Any]]] = {}
    for item in evidence_rows:
        try:
            bbox = json.loads(item["bbox_json"])
        except (TypeError, json.JSONDecodeError):
            bbox = {}
        evidence_by_document.setdefault(int(item["document_id"]), []).append(
            {
                "field_name": item["field_name"],
                "value": item["value"],
                "page": item["page"],
                "bbox": bbox if isinstance(bbox, dict) else {},
                "confidence": item["confidence"],
                "crop_path": item["crop_path"],
                "source_engine": item["source_engine"],
            }
        )
    documents = []
    for row in row_list:
        data = dict(row)
        try:
            parsed = json.loads(data.get("extracted_json") or "{}")
            data["extracted"] = parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            data["extracted"] = {}
        data["evidence"] = evidence_by_document.get(int(row["id"]), [])
        documents.append(data)
    return documents


def get_supplier_overview(
    conn: sqlite3.Connection,
    tenant_id: str,
    supplier_name: str,
    *,
    include_removed: bool = False,
) -> dict[str, Any] | None:
    supplier = _get_supplier_by_name(conn, tenant_id, supplier_name)
    if supplier is None:
        return None
    removed_clause = "" if include_removed else " AND removed_at IS NULL AND purged_at IS NULL"
    document_rows = conn.execute(
        f"SELECT * FROM ingested_documents WHERE tenant_id = ? AND supplier_id = ?{removed_clause} ORDER BY id",
        (tenant_id, supplier["id"]),
    ).fetchall()
    docs = _document_dicts(conn, document_rows)
    projects = [dict(row) for row in conn.execute(
        "SELECT * FROM cooperation_projects WHERE tenant_id = ? AND supplier_id = ? ORDER BY id",
        (tenant_id, supplier["id"]),
    ).fetchall()]
    docs_by_project: dict[int, list[dict[str, Any]]] = {}
    for doc in docs:
        if doc.get("project_id") is not None:
            docs_by_project.setdefault(int(doc["project_id"]), []).append(doc)
    project_views: list[dict[str, Any]] = []
    for project in projects:
        project_docs = docs_by_project.get(int(project["id"]), [])
        if not project_docs and not include_removed:
            continue
        project["missing_types"] = json.loads(project.get("missing_types_json") or "[]")
        project["documents"] = project_docs
        project["document_types"] = sorted({doc["document_type"] for doc in project_docs})
        project_views.append(project)
    completed = sum(1 for project in project_views if project["status"] == "complete")
    incomplete = sum(1 for project in project_views if project["status"] != "complete")
    return {
        "supplier": dict(supplier),
        "completed_cooperation_count": completed,
        "incomplete_project_count": incomplete,
        "projects": project_views,
    }


def list_documents(
    conn: sqlite3.Connection,
    tenant_id: str,
    *,
    document_types: Iterable[str] | None = None,
    include_removed: bool = False,
    limit: int = 200,
) -> list[dict[str, Any]]:
    clauses = ["tenant_id = ?"]
    params: list[Any] = [tenant_id]
    if document_types:
        values = [str(item) for item in document_types]
        clauses.append(f"document_type IN ({','.join('?' for _ in values)})")
        params.extend(values)
    if not include_removed:
        clauses.append("removed_at IS NULL AND purged_at IS NULL")
    params.append(max(1, min(int(limit), 500)))
    rows = conn.execute(
        f"SELECT * FROM ingested_documents WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT ?",
        params,
    ).fetchall()
    return _document_dicts(conn, rows)


def list_suppliers(conn: sqlite3.Connection, tenant_id: str, limit: int = 200) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT s.*,
               (SELECT COUNT(*) FROM cooperation_projects p
                WHERE p.supplier_id = s.id AND p.status = 'complete') AS completed_cooperation_count,
               (SELECT COUNT(*) FROM cooperation_projects p
                WHERE p.supplier_id = s.id AND p.status = 'incomplete') AS incomplete_project_count,
               (SELECT COUNT(*) FROM ingested_documents d
                WHERE d.supplier_id = s.id AND d.removed_at IS NULL AND d.purged_at IS NULL) AS active_document_count
        FROM suppliers s
        WHERE s.tenant_id = ?
        ORDER BY s.supplier_name COLLATE NOCASE
        LIMIT ?
        """,
        (tenant_id, max(1, min(int(limit), 500))),
    ).fetchall()
    return [dict(row) for row in rows]


def list_recycle_bin(conn: sqlite3.Connection, tenant_id: str, limit: int = 200) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT * FROM ingested_documents
        WHERE tenant_id = ? AND removed_at IS NOT NULL AND purged_at IS NULL
        ORDER BY removed_at DESC LIMIT ?
        """,
        (tenant_id, max(1, min(int(limit), 500))),
    ).fetchall()
    return _document_dicts(conn, rows)


def remove_document(
    conn: sqlite3.Connection,
    tenant_id: str,
    document_id: int,
    actor: str,
    reason: str | None = None,
) -> dict[str, Any]:
    row = conn.execute(
        "SELECT * FROM ingested_documents WHERE tenant_id = ? AND id = ?",
        (tenant_id, document_id),
    ).fetchone()
    if row is None:
        raise ValueError("document_not_found")
    if row["removed_at"] is not None:
        return {"status": "already_removed", "document_id": document_id}
    now = datetime.now(timezone.utc)
    removed_at = now.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    recycle_until = (now + timedelta(days=RECYCLE_DAYS)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    conn.execute(
        "UPDATE ingested_documents SET removed_at = ?, recycle_until = ? WHERE id = ?",
        (removed_at, recycle_until, document_id),
    )
    project_state = recompute_project(conn, int(row["project_id"])) if row["project_id"] else None
    record_audit(
        conn,
        "recall_document_removed",
        actor,
        contract_code=row["contract_number"],
        detail={"document_id": document_id, "reason": reason, "recycle_until": recycle_until},
        tenant_id=tenant_id,
    )
    return {
        "status": "removed",
        "document_id": document_id,
        "recycle_until": recycle_until,
        "project_state": project_state,
    }


def restore_document(
    conn: sqlite3.Connection,
    tenant_id: str,
    document_id: int,
    actor: str,
) -> dict[str, Any]:
    row = conn.execute(
        "SELECT * FROM ingested_documents WHERE tenant_id = ? AND id = ?",
        (tenant_id, document_id),
    ).fetchone()
    if row is None:
        raise ValueError("document_not_found")
    if row["removed_at"] is None:
        return {"status": "not_removed", "document_id": document_id}
    if row["purged_at"] is not None:
        raise ValueError("document_purged")
    if not Path(row["stored_path"]).is_file():
        raise ValueError("stored_file_not_found")
    deadline = _utc_from_iso(row["recycle_until"])
    if deadline is not None and datetime.now(timezone.utc) > deadline:
        raise ValueError("recycle_window_expired")
    conn.execute(
        "UPDATE ingested_documents SET removed_at = NULL, recycle_until = NULL WHERE id = ?",
        (document_id,),
    )
    project_state = recompute_project(conn, int(row["project_id"])) if row["project_id"] else None
    record_audit(
        conn,
        "recall_document_restored",
        actor,
        contract_code=row["contract_number"],
        detail={"document_id": document_id},
        tenant_id=tenant_id,
    )
    return {"status": "restored", "document_id": document_id, "project_state": project_state}


def purge_expired_documents(
    conn: sqlite3.Connection,
    tenant_id: str,
    *,
    storage_dir: Path | str = RECALL_DOCUMENTS_DIR,
    now: datetime | None = None,
) -> list[int]:
    now = now or datetime.now(timezone.utc)
    rows = conn.execute(
        """
        SELECT id, stored_path, recycle_until FROM ingested_documents
        WHERE tenant_id = ? AND removed_at IS NOT NULL AND purged_at IS NULL
          AND recycle_until IS NOT NULL
        """,
        (tenant_id,),
    ).fetchall()
    storage_root = Path(storage_dir).resolve()
    purged: list[int] = []
    stamp = now.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    for row in rows:
        deadline = _utc_from_iso(row["recycle_until"])
        if deadline is None or deadline > now:
            continue
        path = Path(row["stored_path"])
        try:
            resolved = path.resolve()
            if resolved.is_relative_to(storage_root) and resolved.exists():
                resolved.unlink()
        except OSError:
            continue
        conn.execute("UPDATE ingested_documents SET purged_at = ? WHERE id = ?", (stamp, row["id"]))
        purged.append(int(row["id"]))
    return purged


def search_supplier_overview(
    conn: sqlite3.Connection,
    tenant_id: str,
    supplier_name: str,
    *,
    product_model: str | None = None,
    purchase_date: str | None = None,
    payment_date: str | None = None,
    account_keyword: str | None = None,
) -> dict[str, Any] | None:
    overview = get_supplier_overview(conn, tenant_id, supplier_name)
    if overview is None:
        return None
    model_query = normalize_model(product_model)
    for project in overview["projects"]:
        filtered_docs = []
        for doc in project["documents"]:
            if model_query and model_query not in normalize_model(doc.get("product_model")):
                continue
            if purchase_date and purchase_date not in str(doc.get("purchase_date") or ""):
                continue
            if payment_date and payment_date not in str(doc.get("payment_date") or ""):
                continue
            if account_keyword:
                accounts = f"{doc.get('payer_account') or ''} {doc.get('payee_account') or ''}"
                if account_keyword not in accounts:
                    continue
            filtered_docs.append(doc)
        project["documents"] = filtered_docs
        project["document_types"] = sorted({doc["document_type"] for doc in filtered_docs})
    overview["projects"] = [project for project in overview["projects"] if project["documents"]]
    return overview
