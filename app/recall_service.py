from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .config import DB_PATH, TENANT_ID
from .database import connect, record_audit
from . import recall_store

FINANCE_ROLES = {"finance", "boss"}
READ_ROLES = {"finance", "boss", "agent"}


class RecallPermissionError(PermissionError):
    pass


def _require_role(role: str, allowed: set[str]) -> str:
    normalized = (role or "").strip().lower()
    if normalized not in allowed:
        raise RecallPermissionError(f"role '{role}' is not allowed")
    return normalized


def mask_account(account: str | None) -> str | None:
    if not account:
        return account
    value = str(account)
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}{'*' * (len(value) - 8)}{value[-4:]}"


def _mask_value_for_field(field_name: str, value: Any) -> Any:
    lowered = field_name.lower()
    if isinstance(value, str) and ("account" in lowered or "账号" in lowered or "账户" in lowered):
        return mask_account(value)
    return value


def _sanitize_extracted(extracted: dict[str, Any]) -> dict[str, Any]:
    def sanitize_value(value: Any, key_hint: str = "") -> Any:
        if isinstance(value, dict):
            field_name = str(value.get("field_name") or "")
            field_is_account = any(
                token in field_name.lower() for token in ("account", "账号", "账户")
            )
            result: dict[str, Any] = {}
            for key, item in value.items():
                key_text = str(key)
                key_is_account = any(
                    token in key_text.lower() for token in ("account", "账号", "账户")
                )
                if isinstance(item, str) and (key_is_account or (key_text == "value" and field_is_account)):
                    result[key] = mask_account(item)
                else:
                    result[key] = sanitize_value(item, key_text)
            return result
        if isinstance(value, list):
            return [sanitize_value(item, key_hint) for item in value]
        if isinstance(value, str) and any(
            token in key_hint.lower() for token in ("account", "账号", "账户")
        ):
            return mask_account(value)
        return value

    return sanitize_value(extracted)


def sanitize_document(document: dict[str, Any]) -> dict[str, Any]:
    clean = dict(document)
    clean.pop("stored_path", None)
    clean.pop("extracted_json", None)
    for key in ("payer_account", "payee_account"):
        if clean.get(key):
            clean[key] = mask_account(clean[key])
    if isinstance(clean.get("extracted"), dict):
        clean["extracted"] = _sanitize_extracted(clean["extracted"])
    if isinstance(clean.get("evidence"), list):
        sanitized_evidence = []
        for item in clean["evidence"]:
            item_copy = dict(item)
            item_copy["value"] = _mask_value_for_field(str(item.get("field_name") or ""), item.get("value"))
            sanitized_evidence.append(item_copy)
        clean["evidence"] = sanitized_evidence
    return clean


def sanitize_overview(overview: dict[str, Any]) -> dict[str, Any]:
    clean = json.loads(json.dumps(overview, ensure_ascii=False, default=str))
    clean["projects"] = [
        {
            **project,
            "documents": [sanitize_document(doc) for doc in project.get("documents", [])],
        }
        for project in clean.get("projects", [])
    ]
    return clean


def search_supplier(
    supplier_name: str,
    *,
    role: str,
    product_model: str | None = None,
    purchase_date: str | None = None,
    payment_date: str | None = None,
    account_keyword: str | None = None,
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    _require_role(role, READ_ROLES)
    with connect(Path(db_path)) as conn:
        overview = recall_store.search_supplier_overview(
            conn,
            tenant_id,
            supplier_name,
            product_model=product_model,
            purchase_date=purchase_date,
            payment_date=payment_date,
            account_keyword=account_keyword,
        )
    if overview is None:
        return {"found": False, "supplier_name": supplier_name, "projects": [], "completed_cooperation_count": 0}
    return {"found": True, **sanitize_overview(overview)}


def cooperation_answer(
    supplier_name: str,
    *,
    role: str = "agent",
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    _require_role(role, READ_ROLES)
    with connect(Path(db_path)) as conn:
        overview = recall_store.get_supplier_overview(conn, tenant_id, supplier_name)
    if overview is None:
        return {
            "found": False,
            "supplier_name": supplier_name,
            "completed_cooperation_count": 0,
            "incomplete_project_count": 0,
            "answer": f"没有找到供应商“{supplier_name}”的入库记录，不能计算合作次数。",
            "project_ids": [],
        }
    completed = int(overview["completed_cooperation_count"])
    incomplete = int(overview["incomplete_project_count"])
    if incomplete:
        answer = (
            f"截至当前数据库，与{overview['supplier']['supplier_name']}完成的合作共 {completed} 次；"
            f"另有 {incomplete} 个项目材料不完整，不计入已合作次数。"
        )
    else:
        answer = f"截至当前数据库，与{overview['supplier']['supplier_name']}完成的合作共 {completed} 次。"
    return {
        "found": True,
        "supplier_name": overview["supplier"]["supplier_name"],
        "completed_cooperation_count": completed,
        "incomplete_project_count": incomplete,
        "answer": answer,
        "project_ids": [int(project["id"]) for project in overview["projects"]],
    }


def list_suppliers(
    *,
    role: str,
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    _require_role(role, READ_ROLES)
    with connect(Path(db_path)) as conn:
        suppliers = recall_store.list_suppliers(conn, tenant_id)
    return suppliers


def list_window(
    window: str,
    *,
    role: str,
    supplier_name: str | None = None,
    product_model: str | None = None,
    purchase_date: str | None = None,
    payment_date: str | None = None,
    account_keyword: str | None = None,
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    _require_role(role, READ_ROLES)
    normalized = window.strip().lower()
    mapping = {
        "ingest": None,
        "contracts": ("contract",),
        "electronic": ("purchase_order", "invoice"),
        "payments": ("payment_receipt",),
    }
    with connect(Path(db_path)) as conn:
        if normalized == "suppliers":
            return {"window": normalized, "items": recall_store.list_suppliers(conn, tenant_id)}
        if normalized == "recycle":
            items = recall_store.list_recycle_bin(conn, tenant_id)
            return {"window": normalized, "items": [sanitize_document(item) for item in items]}
        if normalized == "audit":
            rows = conn.execute(
                """
                SELECT id, contract_code, event_type, actor, detail_json, created_at
                FROM audit_events
                WHERE tenant_id = ? AND event_type LIKE 'recall_%'
                ORDER BY id DESC LIMIT 200
                """,
                (tenant_id,),
            ).fetchall()
            items = [
                {
                    "id": row["id"],
                    "contract_code": row["contract_code"],
                    "event_type": row["event_type"],
                    "actor": row["actor"],
                    "detail": json.loads(row["detail_json"] or "{}"),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]
            return {"window": normalized, "items": items}
        if normalized not in mapping:
            raise ValueError(f"Unsupported recall window: {window}")
        if normalized in {"contracts", "electronic", "payments"}:
            if not (supplier_name or "").strip():
                raise ValueError("supplier_name is required for supplier-scoped windows")
            overview = recall_store.search_supplier_overview(
                conn,
                tenant_id,
                supplier_name,
                product_model=product_model,
                purchase_date=purchase_date,
                payment_date=payment_date,
                account_keyword=account_keyword,
            )
            if overview is None:
                return {
                    "window": normalized,
                    "supplier_name": supplier_name,
                    "found": False,
                    "items": [],
                }
            allowed_types = mapping[normalized]
            docs = [
                sanitize_document(doc)
                for project in overview["projects"]
                for doc in project["documents"]
                if allowed_types is None or doc["document_type"] in allowed_types
            ]
            return {
                "window": normalized,
                "supplier_name": overview["supplier"]["supplier_name"],
                "found": True,
                "items": docs,
            }
        docs = recall_store.list_documents(conn, tenant_id, document_types=mapping[normalized])
    return {"window": normalized, "items": [sanitize_document(doc) for doc in docs]}


def reveal_payment_accounts(
    document_id: int,
    *,
    role: str,
    action: str = "view",
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    normalized_role = _require_role(role, FINANCE_ROLES)
    normalized_action = action if action in {"view", "copy"} else "view"
    with connect(Path(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM ingested_documents WHERE tenant_id = ? AND id = ?",
            (tenant_id, document_id),
        ).fetchone()
        if row is None:
            raise ValueError("document_not_found")
        record_audit(
            conn,
            "recall_payment_account_viewed" if normalized_action == "view" else "recall_payment_account_copied",
            f"recall:{normalized_role}",
            contract_code=row["contract_number"],
            detail={"document_id": document_id, "action": normalized_action},
            tenant_id=tenant_id,
        )
        return {
            "document_id": document_id,
            "payer_account": row["payer_account"],
            "payee_account": row["payee_account"],
            "action": normalized_action,
        }


def remove_document(
    document_id: int,
    *,
    role: str,
    reason: str | None = None,
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    normalized_role = _require_role(role, FINANCE_ROLES)
    with connect(Path(db_path)) as conn:
        return recall_store.remove_document(
            conn,
            tenant_id,
            document_id,
            f"recall:{normalized_role}",
            reason=reason,
        )


def restore_document(
    document_id: int,
    *,
    role: str,
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    normalized_role = _require_role(role, FINANCE_ROLES)
    with connect(Path(db_path)) as conn:
        return recall_store.restore_document(
            conn,
            tenant_id,
            document_id,
            f"recall:{normalized_role}",
        )


def purge_expired(
    *,
    role: str,
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
    storage_dir: Path | str = recall_store.RECALL_DOCUMENTS_DIR,
) -> dict[str, Any]:
    normalized_role = _require_role(role, {"boss"})
    with connect(Path(db_path)) as conn:
        purged = recall_store.purge_expired_documents(conn, tenant_id, storage_dir=storage_dir)
        record_audit(
            conn,
            "recall_recycle_purged",
            f"recall:{normalized_role}",
            detail={"document_ids": purged, "count": len(purged)},
            tenant_id=tenant_id,
        )
        return {"purged_document_ids": purged, "count": len(purged)}


def missing_evidence_reminders(
    *,
    role: str = "agent",
    supplier_name: str | None = None,
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    _require_role(role, READ_ROLES)
    params: list[Any] = [tenant_id]
    supplier_clause = ""
    if supplier_name:
        supplier_clause = " AND s.normalized_name = ?"
        params.append(recall_store.normalize_supplier_name(supplier_name))
    with connect(Path(db_path)) as conn:
        rows = conn.execute(
            f"""
            SELECT p.id AS project_id, p.missing_types_json, s.supplier_name,
                   (SELECT COUNT(*) FROM ingested_documents d
                    WHERE d.project_id = p.id AND d.removed_at IS NULL AND d.purged_at IS NULL) AS document_count
            FROM cooperation_projects p
            JOIN suppliers s ON s.id = p.supplier_id
            WHERE p.tenant_id = ? AND p.status = 'incomplete'{supplier_clause}
            ORDER BY p.id DESC
            """,
            tuple(params),
        ).fetchall()
    reminders: list[dict[str, Any]] = []
    for row in rows:
        missing = json.loads(row["missing_types_json"] or "[]")
        labels = [recall_store.DOCUMENT_TYPE_LABELS.get(kind, kind) for kind in missing]
        reminders.append(
            {
                "project_id": row["project_id"],
                "supplier_name": row["supplier_name"],
                "missing_types": missing,
                "missing_labels": labels,
                "document_count": row["document_count"],
                "message": f"供应商 {row['supplier_name']} 的采购项目缺少：{'、'.join(labels)}",
            }
        )
    return reminders


def get_document_file(document_id: int, *, role: str, tenant_id: str = TENANT_ID) -> Path:
    _require_role(role, READ_ROLES)
    with connect() as conn:
        row = conn.execute(
            "SELECT stored_path FROM ingested_documents WHERE tenant_id = ? AND id = ?",
            (tenant_id, document_id),
        ).fetchone()
    if row is None:
        raise ValueError("document_not_found")
    path = Path(row["stored_path"])
    if not path.is_file():
        raise FileNotFoundError("stored_file_not_found")
    return path
