from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Callable

import httpx

from . import recall_agent, recall_retrieval, recall_service, recall_store
from .config import DB_PATH, LOG_DIR, TENANT_ID
from .database import connect


SERVICE_URL = os.getenv("LINKCRUX_SERVICE_URL", "http://127.0.0.1:8775").rstrip("/")
MCP_LOG_PATH = LOG_DIR / "recall_mcp_calls.jsonl"


def _log_call(tool: str, arguments: dict[str, Any], ok: bool, detail: Any) -> None:
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        entry = {
            "tool": tool,
            "arguments": arguments,
            "ok": ok,
            "detail": detail,
        }
        with MCP_LOG_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _service_json(method: str, path: str, *, payload: dict[str, Any] | None = None, timeout: float = 2.0) -> dict[str, Any] | None:
    try:
        headers = {"X-Recall-Role": "finance"}
        with httpx.Client(timeout=timeout, follow_redirects=False) as client:
            response = client.request(method, f"{SERVICE_URL}{path}", headers=headers, json=payload)
        if response.is_success:
            data = response.json()
            return data if isinstance(data, dict) else {"value": data}
    except Exception:
        return None
    return None


def _database_counts() -> dict[str, Any]:
    recall_store.init_recall_db(DB_PATH)
    with connect(DB_PATH) as conn:
        suppliers = conn.execute("SELECT COUNT(*) FROM suppliers WHERE tenant_id = ?", (TENANT_ID,)).fetchone()[0]
        documents = conn.execute(
            "SELECT COUNT(*) FROM ingested_documents WHERE tenant_id = ? AND removed_at IS NULL AND purged_at IS NULL",
            (TENANT_ID,),
        ).fetchone()[0]
        complete = conn.execute(
            "SELECT COUNT(*) FROM cooperation_projects WHERE tenant_id = ? AND status = 'complete'",
            (TENANT_ID,),
        ).fetchone()[0]
        incomplete = conn.execute(
            "SELECT COUNT(*) FROM cooperation_projects WHERE tenant_id = ? AND status = 'incomplete'",
            (TENANT_ID,),
        ).fetchone()[0]
        evidence = conn.execute("SELECT COUNT(*) FROM recall_field_evidence").fetchone()[0]
        audits = conn.execute("SELECT COUNT(*) FROM audit_events WHERE tenant_id = ?", (TENANT_ID,)).fetchone()[0]
    return {
        "suppliers": int(suppliers),
        "active_documents": int(documents),
        "complete_projects": int(complete),
        "incomplete_projects": int(incomplete),
        "field_evidence": int(evidence),
        "audit_events": int(audits),
    }


def tool_get_pipeline_status(_: dict[str, Any]) -> dict[str, Any]:
    remote = _service_json("GET", "/api/recall/agent/status", timeout=1.5)
    return {
        "read_only": True,
        "supplier_isolated": True,
        "database": _database_counts(),
        "retrieval": recall_retrieval.retrieval_status(),
        "service": remote
        or {
            "reachable": False,
            "note": "8775 service is not running; MCP can still run SQLite and BM25-only reads.",
        },
        "tools_cannot": ["write_database", "delete_document", "modify_account", "execute_payment"],
    }


def tool_list_suppliers(_: dict[str, Any]) -> dict[str, Any]:
    items = recall_service.list_suppliers(role="finance")
    return {"read_only": True, "supplier_isolated": True, "items": items}


def _require_text(arguments: dict[str, Any], name: str) -> str:
    value = str(arguments.get(name) or "").strip()
    if not value:
        raise ValueError(f"{name} is required")
    return value


def tool_get_supplier_overview(arguments: dict[str, Any]) -> dict[str, Any]:
    supplier_name = _require_text(arguments, "supplier_name")
    overview = recall_service.search_supplier(supplier_name, role="finance")
    if not overview.get("found"):
        return {"found": False, "supplier_name": supplier_name, "read_only": True}
    return {"found": True, "read_only": True, "strict_supplier_scope": True, **overview}


def tool_search_supplier(arguments: dict[str, Any]) -> dict[str, Any]:
    supplier_name = _require_text(arguments, "supplier_name")
    result = recall_service.search_supplier(
        supplier_name,
        role="finance",
        product_model=str(arguments.get("product_model") or "").strip() or None,
        purchase_date=str(arguments.get("purchase_date") or "").strip() or None,
        payment_date=str(arguments.get("payment_date") or "").strip() or None,
        account_keyword=str(arguments.get("account_keyword") or "").strip() or None,
    )
    return {"read_only": True, "strict_supplier_scope": True, **result}


def tool_get_missing_evidence(arguments: dict[str, Any]) -> dict[str, Any]:
    supplier_name = _require_text(arguments, "supplier_name")
    items = recall_service.missing_evidence_reminders(
        role="finance", supplier_name=supplier_name
    )
    return {"read_only": True, "strict_supplier_scope": True, "items": items}


def tool_recall_evidence(arguments: dict[str, Any]) -> dict[str, Any]:
    query = _require_text(arguments, "query")
    supplier_name = _require_text(arguments, "supplier_name")
    use_sag2 = arguments.get("use_sag2", True)
    if isinstance(use_sag2, str):
        use_sag2 = use_sag2.strip().lower() not in {"0", "false", "no", "off"}
    payload = {"message": query, "supplier_name": supplier_name, "use_sag2": bool(use_sag2)}
    remote = _service_json("POST", "/api/recall/retrieval/evidence", payload=payload, timeout=300.0)
    if remote is not None:
        remote["mcp_transport"] = "web_service"
        remote["read_only"] = True
        remote["strict_supplier_scope"] = True
        return remote
    # No separate model load inside MCP: if the web service is down, degrade explicitly to BM25.
    package = recall_retrieval.build_evidence_package_sync_fallback(
        query,
        supplier_name,
        role="finance",
        use_sag2=False,
    )
    package["mcp_transport"] = "sqlite_bm25_fallback"
    package["service_unavailable"] = True
    package["note"] = (
        "8775 本地模型服务未启动；本次只执行了 SQLite 过滤和 BM25 回退，"
        "没有声称 SAG2 成功，也没有在 MCP 进程里重复加载第二个大模型。"
    )
    return package


def tool_get_document_metadata(arguments: dict[str, Any]) -> dict[str, Any]:
    try:
        document_id = int(arguments.get("document_id"))
    except (TypeError, ValueError) as exc:
        raise ValueError("document_id must be an integer") from exc
    recall_store.init_recall_db(DB_PATH)
    with connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT * FROM ingested_documents WHERE tenant_id = ? AND id = ?",
            (TENANT_ID, document_id),
        ).fetchall()
        documents = recall_store._document_dicts(conn, rows)
    if not documents:
        raise ValueError("document_not_found")
    return {
        "read_only": True,
        "account_masked": True,
        "document": recall_service.sanitize_document(documents[0]),
    }


TOOLS: list[tuple[dict[str, Any], Callable[[dict[str, Any]], dict[str, Any]]]] = [
    (
        {
            "name": "get_pipeline_status",
            "description": "只读查看本地模型、SQLite、BM25、SAG2 与台账数量状态。",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        tool_get_pipeline_status,
    ),
    (
        {
            "name": "list_suppliers",
            "description": "只读列出入库供应商及其完整/不完整项目数量。",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        tool_list_suppliers,
    ),
    (
        {
            "name": "get_supplier_overview",
            "description": "按单一供应商公司名称只读召回合同、订单、发票、付款留底与缺证。",
            "inputSchema": {
                "type": "object",
                "properties": {"supplier_name": {"type": "string"}},
                "required": ["supplier_name"],
                "additionalProperties": False,
            },
        },
        tool_get_supplier_overview,
    ),
    (
        {
            "name": "search_supplier",
            "description": "在单一供应商范围内按型号、日期、账户关键词只读筛选。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "supplier_name": {"type": "string"},
                    "product_model": {"type": "string"},
                    "purchase_date": {"type": "string"},
                    "payment_date": {"type": "string"},
                    "account_keyword": {"type": "string"},
                },
                "required": ["supplier_name"],
                "additionalProperties": False,
            },
        },
        tool_search_supplier,
    ),
    (
        {
            "name": "get_missing_evidence",
            "description": "只读列出指定供应商材料不完整项目及缺失单据类型。",
            "inputSchema": {
                "type": "object",
                "properties": {"supplier_name": {"type": "string"}},
                "required": ["supplier_name"],
                "additionalProperties": False,
            },
        },
        tool_get_missing_evidence,
    ),
    (
        {
            "name": "recall_evidence",
            "description": "只读运行 SQLite ACL 过滤、BM25、SAG2（服务可用时）并返回证据包与引用。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "supplier_name": {"type": "string"},
                    "use_sag2": {"type": "boolean", "default": True},
                },
                "required": ["query", "supplier_name"],
                "additionalProperties": False,
            },
        },
        tool_recall_evidence,
    ),
    (
        {
            "name": "get_document_metadata",
            "description": "按文档 ID 只读查看脱敏元数据与字段证据，不返回文件路径和完整账户。",
            "inputSchema": {
                "type": "object",
                "properties": {"document_id": {"type": "integer"}},
                "required": ["document_id"],
                "additionalProperties": False,
            },
        },
        tool_get_document_metadata,
    ),
]


TOOL_MAP = {schema["name"]: (schema, function) for schema, function in TOOLS}


def _send(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _handle(message: dict[str, Any]) -> dict[str, Any] | None:
    method = message.get("method")
    request_id = message.get("id")
    if request_id is None:
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "contract-recall-readonly", "version": "1.0.0"},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {"tools": [schema for schema, _ in TOOLS]},
        }
    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"resources": []}}
    if method == "prompts/list":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"prompts": []}}
    if method == "tools/call":
        params = message.get("params") or {}
        name = str(params.get("name") or "")
        arguments = params.get("arguments") or {}
        if name not in TOOL_MAP:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"Unknown read-only tool: {name}"},
            }
        _, function = TOOL_MAP[name]
        try:
            result = function(arguments)
            _log_call(name, arguments, True, {"status": result.get("status"), "read_only": True})
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                    "structuredContent": result,
                    "isError": False,
                },
            }
        except Exception as exc:
            _log_call(name, arguments, False, f"{type(exc).__name__}: {exc}")
            error_payload = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(error_payload, ensure_ascii=False)}],
                    "structuredContent": error_payload,
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    recall_store.init_recall_db(DB_PATH)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid JSON"}})
            continue
        try:
            response = _handle(message)
            if response is not None:
                _send(response)
        except Exception as exc:
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": message.get("id"),
                    "error": {
                        "code": -32603,
                        "message": f"Internal error: {type(exc).__name__}: {exc}",
                        "data": traceback.format_exc(limit=4),
                    },
                }
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
