#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATASET_DIR = DATA_DIR / "validation_batch_30"
VERIFY_DIR = DATASET_DIR / "verification"
DB_PATH = DATA_DIR / "contracts.sqlite3"
DOCUMENTS_DIR = DATA_DIR / "recall" / "documents"
UPLOAD_DIR = DATA_DIR / "uploads"
SAG2_TMP_DIR = DATA_DIR / ".tmp_sag2"
TENANT_ID = "linkcrux-demo"
SERVICE_URL = os.getenv("LINKCRUX_SERVICE_URL", "http://127.0.0.1:8775").rstrip("/")
HEADERS = {"X-Recall-Role": "finance"}

os.environ["LINKCRUX_DATA_DIR"] = str(DATA_DIR)
os.environ["LINKCRUX_DB_PATH"] = str(DB_PATH)
os.environ["LINKCRUX_TENANT_ID"] = TENANT_ID
sys.path.insert(0, str(ROOT))

from app import recall_store  # noqa: E402


COMPARE_FIELDS = [
    "document_type",
    "supplier_name",
    "buyer_name",
    "contract_number",
    "invoice_number",
    "order_number",
    "product_model",
    "quantity",
    "unit_price",
    "amount",
    "purchase_date",
    "payment_date",
    "payer_account",
    "payee_account",
    "receipt_key",
]
ACCOUNT_FIELDS = {"payer_account", "payee_account"}
NUMERIC_FIELDS = {"quantity", "unit_price", "amount"}
VISIBLE_FIELDS = {
    "contract": (
        "document_type", "supplier_name", "buyer_name", "contract_number", "product_model",
        "quantity", "unit_price", "amount", "purchase_date", "payee_account",
    ),
    "purchase_order": (
        "document_type", "supplier_name", "buyer_name", "contract_number", "order_number",
        "product_model", "quantity", "unit_price", "amount", "purchase_date", "payee_account",
    ),
    "invoice": (
        "document_type", "supplier_name", "buyer_name", "contract_number", "invoice_number",
        "product_model", "quantity", "unit_price", "amount", "purchase_date",
    ),
    "payment_receipt": (
        "document_type", "supplier_name", "buyer_name", "contract_number", "product_model",
        "amount", "payment_date", "payer_account", "payee_account", "receipt_key",
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def mask_account(value: Any) -> Any:
    if not value:
        return value
    text = str(value)
    if len(text) <= 8:
        return "*" * len(text)
    return f"{text[:4]}{'*' * (len(text) - 8)}{text[-4:]}"


def normalize_compare(field: str, value: Any) -> Any:
    if value is None:
        return None
    if field in NUMERIC_FIELDS:
        try:
            return round(float(value), 4)
        except (TypeError, ValueError):
            return str(value).strip()
    text = unicodedata.normalize("NFKC", str(value)).strip()
    if field in ACCOUNT_FIELDS:
        return "".join(text.split())
    return " ".join(text.split()).casefold()


def values_equal(field: str, expected: Any, actual: Any) -> bool:
    left, right = normalize_compare(field, expected), normalize_compare(field, actual)
    if field in NUMERIC_FIELDS and isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= 0.005
    return left == right


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def remove_file_or_dir(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def reset_active_state() -> None:
    for suffix in ("", "-wal", "-shm", "-journal"):
        remove_file_or_dir(Path(str(DB_PATH) + suffix))
    for directory in (DOCUMENTS_DIR, UPLOAD_DIR, SAG2_TMP_DIR):
        remove_file_or_dir(directory)
        directory.mkdir(parents=True, exist_ok=True)


def api_json(
    client: httpx.Client,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 360.0,
    **kwargs: Any,
) -> tuple[int, dict[str, Any]]:
    response = client.request(
        method,
        path,
        headers=headers or HEADERS,
        timeout=timeout,
        **kwargs,
    )
    try:
        data = response.json()
    except Exception:
        data = {"raw": response.text[:1000]}
    return response.status_code, data if isinstance(data, dict) else {"value": data}


def db_documents() -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM ingested_documents ORDER BY id").fetchall()
    finally:
        conn.close()
    docs = []
    for row in rows:
        item = dict(row)
        item["extracted"] = json.loads(item.get("extracted_json") or "{}")
        docs.append(item)
    return docs


def db_projects() -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT p.*, s.supplier_name,
                   (SELECT COUNT(*) FROM ingested_documents d
                    WHERE d.project_id = p.id AND d.removed_at IS NULL AND d.purged_at IS NULL) AS active_docs
            FROM cooperation_projects p JOIN suppliers s ON s.id = p.supplier_id
            ORDER BY p.id
            """
        ).fetchall()
    finally:
        conn.close()
    result = []
    for row in rows:
        item = dict(row)
        item["missing_types"] = json.loads(item.get("missing_types_json") or "[]")
        result.append(item)
    return result


def call_mcp(
    *,
    tools: list[str],
    complete_supplier: str,
    incomplete_supplier: str,
    complete_query: str,
    first_document_id: int,
) -> dict[str, Any]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(ROOT),
            "LINKCRUX_DATA_DIR": str(DATA_DIR),
            "LINKCRUX_DB_PATH": str(DB_PATH),
            "LINKCRUX_TENANT_ID": TENANT_ID,
            "LINKCRUX_SERVICE_URL": SERVICE_URL,
            "TMPDIR": "/mnt/d/Agent/.tmp",
            "PYTHONPYCACHEPREFIX": "/mnt/d/Agent/.pycache",
        }
    )
    child = subprocess.Popen(
        [sys.executable, "-m", "app.recall_mcp"],
        cwd=str(ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert child.stdin and child.stdout
    next_id = 0

    def send(message: dict[str, Any]) -> None:
        child.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        child.stdin.flush()

    def rpc(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal next_id
        next_id += 1
        request_id = next_id
        send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}})
        while True:
            line = child.stdout.readline()
            if not line:
                error = child.stderr.read() if child.stderr else ""
                raise RuntimeError(f"MCP server closed stdout: {error[-1000:]}")
            message = json.loads(line)
            if message.get("id") == request_id:
                if "error" in message:
                    raise RuntimeError(str(message["error"]))
                return message.get("result") or {}

    def call(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        result = rpc("tools/call", {"name": name, "arguments": arguments or {}})
        if result.get("isError"):
            raise RuntimeError(json.dumps(result, ensure_ascii=False))
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return structured
        for item in result.get("content") or []:
            if item.get("type") == "text":
                return json.loads(item.get("text") or "{}")
        return {}

    try:
        init = rpc(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "validation-30", "version": "1.0.0"},
            },
        )
        send({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        listed = rpc("tools/list", {})
        names = sorted(str(item["name"]) for item in listed.get("tools", []))
        status = call("get_pipeline_status")
        suppliers = call("list_suppliers")
        overview = call("get_supplier_overview", {"supplier_name": complete_supplier})
        missing = call("get_missing_evidence", {"supplier_name": incomplete_supplier})
        evidence = call(
            "recall_evidence",
            {"query": complete_query, "supplier_name": complete_supplier, "use_sag2": True},
        )
        metadata = call("get_document_metadata", {"document_id": first_document_id})
        serialized = json.dumps(
            [status, suppliers, overview, missing, evidence, metadata],
            ensure_ascii=False,
        )
        return {
            "initialized": init,
            "tools": names,
            "forbidden_tool_present": any(
                word in name.lower()
                for name in names
                for word in ("delete", "remove", "write", "update", "payment")
            ),
            "tools_match_expected": set(names) == set(tools),
            "pipeline_status": status,
            "supplier_count": len(suppliers.get("items") or []),
            "complete_overview": {
                "found": overview.get("found"),
                "completed_cooperation_count": overview.get("completed_cooperation_count"),
                "project_count": len(overview.get("projects") or []),
            },
            "incomplete_missing": missing.get("items") or [],
            "evidence": {
                "status": evidence.get("status"),
                "ranking_stage": evidence.get("ranking_stage"),
                "sag2_status": (evidence.get("sag2") or {}).get("status"),
                "mcp_transport": evidence.get("mcp_transport"),
                "citation_count": len(evidence.get("citations") or []),
            },
            "document_metadata": {
                "document_id": (metadata.get("document") or {}).get("id"),
                "supplier_name": (metadata.get("document") or {}).get("supplier_name_raw"),
                "account_masked": "8899********0001" in json.dumps(metadata, ensure_ascii=False)
                or "***" in json.dumps(metadata, ensure_ascii=False),
            },
            "full_account_exposed": bool(re.search(r"8899\d{12}", serialized)),
        }
    finally:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)


def duplicate_receipt_check(source_pdf: Path) -> dict[str, Any]:
    temp_db = VERIFY_DIR / "duplicate_receipt.sqlite3"
    temp_storage = VERIFY_DIR / "duplicate_receipt_docs"
    for suffix in ("", "-wal", "-shm"):
        remove_file_or_dir(Path(str(temp_db) + suffix))
    remove_file_or_dir(temp_storage)
    recall_store.init_recall_db(temp_db)
    supplier = "重复回单测试供应商"
    common = {
        "supplier_name": supplier,
        "contract_number": "DUP-HT-001",
        "product_model": "DUP-MODEL-1",
        "amount": 880.0,
        "purchase_date": "2026-06-01",
        "payment_date": "2026-06-02",
        "fields": [
            {
                "field_name": "supplier_name",
                "value": supplier,
                "page": 1,
                "bbox": {},
                "confidence": 0.99,
                "source_engine": "duplicate-check",
            }
        ],
    }
    results = []
    for index, kind in enumerate(("contract", "purchase_order", "invoice", "payment_receipt"), start=1):
        extraction = {**common, "document_type": kind}
        if kind == "payment_receipt":
            extraction.update(
                {
                    "receipt_key": "DUP-TXN-001",
                    "payer_account": "8800001000",
                    "payee_account": "8800002000",
                }
            )
        results.append(
            recall_store.process_feishu_event(
                {
                    "upload_id": f"dup-original-{index}",
                    "filename": f"{kind}.pdf",
                    "local_source_path": str(source_pdf),
                    "source": "duplicate-check",
                    "source_sender": "tester",
                },
                extraction,
                tenant_id="duplicate-check",
                db_path=temp_db,
                storage_dir=temp_storage,
            )
        )
    duplicate = recall_store.process_feishu_event(
        {
            "upload_id": "dup-duplicate-receipt",
            "filename": "duplicate_receipt.pdf",
            "local_source_path": str(source_pdf),
            "source": "duplicate-check",
            "source_sender": "tester",
        },
        {**common, "document_type": "payment_receipt", "receipt_key": "DUP-TXN-001"},
        tenant_id="duplicate-check",
        db_path=temp_db,
        storage_dir=temp_storage,
    )
    conn = sqlite3.connect(str(temp_db))
    conn.row_factory = sqlite3.Row
    try:
        count = conn.execute("SELECT COUNT(*) FROM ingested_documents").fetchone()[0]
        project = conn.execute("SELECT status FROM cooperation_projects").fetchone()
    finally:
        conn.close()
    return {
        "original_receipt_project": results[-1]["project_status"],
        "duplicate_of_document_id": duplicate.get("duplicate_of_document_id"),
        "duplicate_created_row": duplicate.get("created"),
        "document_count_with_duplicate_upload": int(count),
        "project_status": project["status"] if project else None,
        "passed": bool(
            results[-1]["project_status"] == "complete"
            and duplicate.get("duplicate_of_document_id") is not None
            and int(count) == 5
            and project["status"] == "complete"
        ),
    }


def build_markdown(report: dict[str, Any]) -> str:
    accuracy = report["extraction"]["accuracy"]
    lines = [
        "# 合同召回 30 份验证报告",
        "",
        f"- 验证时间：{report['generated_at']}",
        f"- 结论：{'全部通过' if report['all_passed'] else '存在失败项'}",
        f"- 数据集：{report['dataset']['documents']} 份纯图片 PDF / {report['dataset']['suppliers']} 家供应商",
        f"- 项目：{report['dataset']['complete_projects']} 个完整项目，{report['dataset']['incomplete_projects']} 个缺证项目",
        f"- 字段准确率：{accuracy['overall_accuracy_percent']:.2f}%（{accuracy['correct_fields']}/{accuracy['compared_fields']}）",
        f"- 文档全字段正确率：{accuracy['document_accuracy_percent']:.2f}%（{accuracy['fully_correct_documents']}/{accuracy['documents_compared']}）",
        f"- 总耗时：{report['timing']['total_seconds']:.1f} 秒；上传平均耗时：{report['timing']['average_upload_seconds']:.2f} 秒/份",
        "",
        "## 抽取引擎证据",
        "",
        f"- Qwen3-VL 4-bit 加载耗时：{report['model']['load_seconds']} 秒，峰值显存：{report['model']['peak_gpu_mb']} MB",
        f"- VLM 主抽取：{report['extraction']['engine_counts'].get('primary_vlm_documents', 0)}/30；OCR 兜底：{report['extraction']['engine_counts'].get('ocr_fallback_documents', 0)}",
        f"- OCR 交叉校验：{report['extraction']['engine_counts'].get('ocr_crosschecked_documents', 0)} 份；纠正字段：{report['extraction']['engine_counts'].get('ocr_corrected_fields_total', 0)} 个",
        f"- 抽取引擎分布：{json.dumps(report['extraction']['engine_name_counts'], ensure_ascii=False)}",
        "",
        "## 字段准确率",
        "",
        "| 字段 | 正确 | 比较 | 准确率 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for field, stats in report["extraction"]["accuracy"]["per_field"].items():
        lines.append(
            f"| {field} | {stats['correct']} | {stats['compared']} | {stats['accuracy_percent']:.2f}% |"
        )
    lines += [
        "",
        "## 数据库、权限与业务不变量",
        "",
    ]
    for name, check in report["checks"].items():
        marker = "通过" if check["passed"] else "失败"
        lines.append(f"- {marker}：{name} — {json.dumps(check.get('detail'), ensure_ascii=False)}")
    if report["extraction"]["mismatches"]:
        lines += ["", "## 字段差异明细", ""]
        for item in report["extraction"]["mismatches"]:
            lines.append(f"- {item['filename']} · {item['field']}：期望 `{item['expected']}`，实际 `{item['actual']}`")
    lines += [
        "",
        "## 检索与 Agent 验收",
        "",
        f"- BM25：{report['retrieval']['bm25']['status']}，候选 {report['retrieval']['bm25']['candidate_count']}，阶段 {report['retrieval']['bm25']['ranking_stage']}",
        f"- SAG2：{report['retrieval']['sag2']['status']}，候选 {report['retrieval']['sag2']['candidate_count']}，阶段 {report['retrieval']['sag2']['ranking_stage']}，耗时 {report['retrieval']['sag2']['elapsed_ms']} ms",
        f"- 完整供应商 Agent：{report['agent']['complete_chat']['status']}，合作次数 {report['agent']['complete_chat']['completed_cooperation_count']}，证据阶段 {report['agent']['complete_chat']['ranking_stage']}",
        f"- 缺证供应商 Agent：{report['agent']['incomplete_chat']['status']}，缺证项目 {report['agent']['incomplete_chat']['incomplete_project_count']}，缺失 {report['agent']['incomplete_chat']['missing_labels']}",
        f"- 自由对话：模型使用 {report['agent']['general_chat']['used_model']}，回答：{report['agent']['general_chat']['answer']}",
        f"- MCP：{report['mcp']['verified_tool_count']} 个只读工具，recall_evidence 传输 {report['mcp']['evidence_transport']}，SAG2 {report['mcp']['evidence_sag2_status']}",
        "",
        "## 风险边界",
        "",
        "- 30 份 PDF 是本地系统验收资料，不是现实交易合同、发票或付款凭证。",
        "- 本地角色头 `X-Recall-Role` 是原型 ACL，不替代生产登录、SSO 和真实 RBAC。",
        "- 飞书长连接收件仍未接入；本地 PDF 上传与 Webhook 提醒是两条独立链路。",
        "- 本系统只读取和解释留底资料，不执行付款，也不判定供应商资信风险。",
    ]
    return "\n".join(lines) + "\n"


def build_dashboard(report: dict[str, Any]) -> str:
    checks = report["checks"]
    check_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td class=\"{'ok' if item['passed'] else 'fail'}\">{'PASS' if item['passed'] else 'FAIL'}</td><td>{html.escape(json.dumps(item.get('detail'), ensure_ascii=False))}</td></tr>"
        for name, item in checks.items()
    )
    field_rows = "".join(
        f"<tr><td>{html.escape(field)}</td><td>{stats['correct']}/{stats['compared']}</td><td>{stats['accuracy_percent']:.2f}%</td></tr>"
        for field, stats in report["extraction"]["accuracy"]["per_field"].items()
    )
    accuracy = report["extraction"]["accuracy"]
    status_label = "全部通过" if report["all_passed"] else "存在失败"
    status_class = "ok" if report["all_passed"] else "fail"
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>30 份合同验证证据</title>
<style>
@font-face{{font-family:"RecallNotoSC";src:url("NotoSansSC-VF.ttf") format("truetype");font-weight:100 900;font-style:normal;}}
body{{margin:0;background:#f4f0e8;color:#24211c;font-family:"RecallNotoSC","Microsoft YaHei","PingFang SC",sans-serif;padding:28px 34px;}}
h1{{margin:0 0 6px;font-size:28px}} .sub{{color:#746e64;margin-bottom:18px}}
.banner{{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0 18px}}
.metric{{background:#fffdf8;border:1px solid #cfc4b4;border-radius:12px;padding:12px 15px;min-width:150px}}
.metric b{{display:block;font-size:22px;margin-top:3px}} .grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
.card{{background:#fffdf8;border:1px solid #d8cebf;border-radius:14px;padding:15px 17px;box-shadow:0 8px 22px rgba(50,42,31,.05)}}
h2{{margin:0 0 10px;font-size:17px}} table{{width:100%;border-collapse:collapse;font-size:12px}}
th,td{{border-bottom:1px solid #e7dfd3;padding:7px 6px;text-align:left;vertical-align:top}} th{{color:#746e64;font-weight:650}}
.ok{{color:#2e6b4e;font-weight:750}} .fail{{color:#a83b30;font-weight:750}}
.big{{font-size:29px;font-weight:800;color:#2f6f68}} .mono{{font-family:Consolas,monospace}}
</style></head><body>
<h1>30 份合同 / 发票 / 订单 / 付款回单验证证据</h1>
<div class="sub">真实 HTTP 上传 → Qwen3-VL 4-bit 主抽取 → 确定性校验 / OCR 交叉检查 → SQLite → BM25 → SAG2 → MCP → Agent · {html.escape(report['generated_at'])}</div>
<div class="banner">
  <div class="metric"><span>最终验收</span><b class="{status_class}">{status_label}</b></div>
  <div class="metric"><span>字段准确率</span><b class="big">{accuracy['overall_accuracy_percent']:.2f}%</b></div>
  <div class="metric"><span>全字段正确文档</span><b>{accuracy['fully_correct_documents']}/{accuracy['documents_compared']}</b></div>
  <div class="metric"><span>VLM / OCR 兜底</span><b>{report['extraction']['engine_counts'].get('primary_vlm_documents',0)} / {report['extraction']['engine_counts'].get('ocr_fallback_documents',0)}</b></div>
  <div class="metric"><span>模型加载 / 峰值显存</span><b>{report['model']['load_seconds']}s / {report['model']['peak_gpu_mb']}MB</b></div>
  <div class="metric"><span>平均上传耗时</span><b>{report['timing']['average_upload_seconds']:.2f}s</b></div>
</div>
<div class="grid">
  <div class="card"><h2>字段准确率</h2><table><tr><th>字段</th><th>正确/比较</th><th>准确率</th></tr>{field_rows}</table></div>
  <div class="card"><h2>验收检查</h2><table><tr><th>检查项</th><th>结果</th><th>真实证据</th></tr>{check_rows}</table></div>
</div>
<div class="card" style="margin-top:16px"><h2>检索与主从 Agent</h2>
<p>BM25：{html.escape(report['retrieval']['bm25']['status'])} · 候选 {report['retrieval']['bm25']['candidate_count']}。
SAG2：{html.escape(report['retrieval']['sag2']['status'])} · 候选 {report['retrieval']['sag2']['candidate_count']} · {report['retrieval']['sag2']['elapsed_ms']} ms。</p>
<p>主 Agent 完整供应商问答：{html.escape(report['agent']['complete_chat']['answer'])}；证据排序阶段 {html.escape(report['agent']['complete_chat']['ranking_stage'])}。</p>
<p>MCP 工具 {report['mcp']['verified_tool_count']} 个，全为只读；完整账户是否暴露：{report['mcp']['full_account_exposed']}。</p></div>
</body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Reset active D-drive DB and document storage before validation")
    args = parser.parse_args()

    started = time.perf_counter()
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = DATASET_DIR / "ground_truth.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["documents"]
    if len(records) != 30:
        raise RuntimeError(f"expected 30 records, got {len(records)}")
    if args.reset:
        reset_active_state()

    upload_log = VERIFY_DIR / "upload_results.jsonl"
    upload_log.write_text("", encoding="utf-8")
    upload_results: list[dict[str, Any]] = []
    checks: dict[str, dict[str, Any]] = {}

    def record_check(name: str, passed: bool, detail: Any = None) -> None:
        checks[name] = {"passed": bool(passed), "detail": detail}

    with httpx.Client(base_url=SERVICE_URL, follow_redirects=False) as client:
        health_code, health = api_json(client, "GET", "/api/health", headers={}, timeout=10)
        record_check("service_health", health_code == 200 and health.get("status") == "ok", health)

        warm_started = time.perf_counter()
        warm_code, warm = api_json(
            client,
            "POST",
            "/api/recall/agent/warmup",
            json={},
            timeout=600,
        )
        warm_seconds = round(time.perf_counter() - warm_started, 3)
        record_check(
            "qwen3vl_loaded",
            warm_code == 200 and warm.get("status") == "ready" and (warm.get("model") or {}).get("loaded"),
            {"seconds": warm_seconds, "model": warm.get("model")},
        )

        for position, item in enumerate(records, start=1):
            expected = item["expected"]
            pdf_path = Path(item["file"])
            upload_id = f"val30-{position:02d}-{item['sha256'][:10]}"
            attempts = 0
            state_code = 0
            result: dict[str, Any] = {}
            error_text = ""
            for attempt in range(1, 3):
                attempts = attempt
                try:
                    with pdf_path.open("rb") as stream:
                        state_code, result = api_json(
                            client,
                            "POST",
                            "/api/recall/upload",
                            data={"upload_id": upload_id},
                            files={"file": (pdf_path.name, stream, "application/pdf")},
                            timeout=600,
                        )
                    if state_code == 200 and result.get("status") in {"ingested", "already_ingested"}:
                        break
                    error_text = json.dumps(result, ensure_ascii=False)[:1000]
                except Exception as exc:
                    state_code = 0
                    error_text = f"{type(exc).__name__}: {exc}"
                time.sleep(1)
            entry = {
                "index": position,
                "filename": item["filename"],
                "upload_id": upload_id,
                "http_status": state_code,
                "attempts": attempts,
                "status": result.get("status"),
                "document_id": result.get("document_id"),
                "project_id": result.get("project_id"),
                "supplier_name": result.get("supplier_name") or expected["supplier_name"],
                "project_status": result.get("project_status"),
                "missing_types": result.get("missing_types"),
                "extraction_seconds": result.get("extraction_seconds"),
                "extraction_engine": result.get("extraction_engine"),
                "extraction_quality": result.get("extraction_quality"),
                "error": error_text or None,
            }
            upload_results.append(entry)
            with upload_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(
                f"[{position:02d}/30] {item['filename']} HTTP={state_code} "
                f"engine={entry['extraction_engine']} time={entry['extraction_seconds']}s",
                flush=True,
            )

        record_check(
            "all_30_uploads_succeeded",
            len(upload_results) == 30
            and all(item["http_status"] == 200 and item["status"] == "ingested" for item in upload_results),
            {"success": sum(1 for item in upload_results if item["status"] == "ingested")},
        )

        status_code, system_status = api_json(client, "GET", "/api/recall/agent/status")
        model = system_status.get("model") or {}
        record_check(
            "model_is_qwen3vl_4b_4bit",
            status_code == 200
            and model.get("loaded") is True
            and model.get("model_id") == "Qwen/Qwen3-VL-4B-Instruct"
            and model.get("load_4bit") is True,
            {
                "model_id": model.get("model_id"),
                "path": model.get("model_path"),
                "load_4bit": model.get("load_4bit"),
                "load_seconds": model.get("load_seconds"),
                "peak_gpu_mb": model.get("peak_gpu_mb"),
            },
        )

        employees_code, _ = api_json(client, "GET", "/api/recall/suppliers", headers={"X-Recall-Role": "employee"})
        finance_code, suppliers_response = api_json(client, "GET", "/api/recall/suppliers")
        supplier_names = sorted(item["supplier_name"] for item in suppliers_response.get("items") or [])
        expected_suppliers = sorted({item["expected"]["supplier_name"] for item in records})
        record_check(
            "acl_employee_denied_finance_allowed",
            employees_code == 403 and finance_code == 200 and len(supplier_names) == 10,
            {"employee_status": employees_code, "finance_status": finance_code, "suppliers": supplier_names},
        )
        record_check(
            "supplier_names_exact_no_synthetic_label",
            supplier_names == expected_suppliers and not any("合成" in name for name in supplier_names),
            supplier_names,
        )

        # Compare database extraction against ground truth.
        sources = {item["upload_id"]: item for item in upload_results}
        actual_docs = db_documents()
        actual_by_upload = {doc["upload_id"]: doc for doc in actual_docs}
        per_field = {field: {"correct": 0, "compared": 0} for field in COMPARE_FIELDS}
        mismatches: list[dict[str, Any]] = []
        fully_correct = 0
        compared_documents = 0
        for item in records:
            position = item["index"]
            upload_id = f"val30-{position:02d}-{item['sha256'][:10]}"
            doc = actual_by_upload.get(upload_id)
            expected = item["expected"]
            if doc is None:
                mismatches.append(
                    {"filename": item["filename"], "field": "database_row", "expected": "present", "actual": "missing"}
                )
                continue
            compared_documents += 1
            extraction = doc.get("extracted") or {}
            doc_correct = True
            visible_fields = VISIBLE_FIELDS.get(str(expected.get("document_type")), ())
            for field in visible_fields:
                if expected.get(field) is None:
                    continue
                per_field[field]["compared"] += 1
                actual_value = extraction.get(field)
                if values_equal(field, expected.get(field), actual_value):
                    per_field[field]["correct"] += 1
                else:
                    doc_correct = False
                    shown_expected = mask_account(expected.get(field)) if field in ACCOUNT_FIELDS else expected.get(field)
                    shown_actual = mask_account(actual_value) if field in ACCOUNT_FIELDS else actual_value
                    if len(mismatches) < 80:
                        mismatches.append(
                            {
                                "filename": item["filename"],
                                "document_id": doc["id"],
                                "field": field,
                                "expected": shown_expected,
                                "actual": shown_actual,
                            }
                        )
            # Confirm the structured columns used by search match extraction.
            expected_order_number = (
                expected.get("order_number")
                if expected.get("document_type") == "purchase_order"
                else None
            )
            column_ok = (
                doc.get("document_type") == expected.get("document_type")
                and doc.get("supplier_name_raw") == expected.get("supplier_name")
                and doc.get("contract_number") == expected.get("contract_number")
                and doc.get("order_number") == expected_order_number
                and doc.get("product_model") == expected.get("product_model")
                and values_equal("amount", expected.get("amount"), doc.get("amount"))
            )
            if not column_ok:
                doc_correct = False
                mismatches.append(
                    {
                        "filename": item["filename"],
                        "document_id": doc["id"],
                        "field": "sqlite_columns",
                        "expected": "structured columns match ground truth",
                        "actual": "mismatch",
                    }
                )
            if doc_correct:
                fully_correct += 1

        per_field_report: dict[str, Any] = {}
        total_correct = 0
        total_compared = 0
        for field, stats in per_field.items():
            total_correct += stats["correct"]
            total_compared += stats["compared"]
            per_field_report[field] = {
                **stats,
                "accuracy_percent": round((stats["correct"] / stats["compared"] * 100), 4)
                if stats["compared"]
                else 0.0,
            }
        overall_accuracy = round((total_correct / total_compared * 100), 4) if total_compared else 0.0
        doc_accuracy = round((fully_correct / compared_documents * 100), 4) if compared_documents else 0.0

        engine_name_counts = Counter(
            str(doc.get("extracted", {}).get("extraction_engine") or "unknown") for doc in actual_docs
        )
        primary_vlm_documents = 0
        ocr_fallback_documents = 0
        ocr_crosschecked_documents = 0
        ocr_corrected_fields_total = 0
        corrected_field_counts: Counter[str] = Counter()
        for doc in actual_docs:
            quality = (doc.get("extracted") or {}).get("quality") or {}
            fallback = bool(quality.get("fallback_used"))
            if fallback:
                ocr_fallback_documents += 1
            else:
                primary_vlm_documents += 1
            cross = quality.get("ocr_cross_check") or {}
            if cross.get("ran"):
                ocr_crosschecked_documents += 1
            corrected = cross.get("corrected_fields") or []
            ocr_corrected_fields_total += len(corrected)
            corrected_field_counts.update(str(field) for field in corrected)

        projects = db_projects()
        supplier_doc_counts = Counter(item["expected"]["supplier_name"] for item in records)
        expected_complete_suppliers = {name for name, count in supplier_doc_counts.items() if count == 4}
        expected_incomplete_suppliers = {name for name, count in supplier_doc_counts.items() if count == 2}
        complete_projects = [project for project in projects if project["status"] == "complete"]
        incomplete_projects = [project for project in projects if project["status"] == "incomplete"]
        complete_supplier_names = {project["supplier_name"] for project in complete_projects}
        incomplete_supplier_names = {project["supplier_name"] for project in incomplete_projects}
        incomplete_missing = {
            project["supplier_name"]: sorted(project["missing_types"]) for project in incomplete_projects
        }

        record_check(
            "document_count_30_and_supplier_count_10",
            len(actual_docs) == 30 and len(supplier_names) == 10,
            {"documents": len(actual_docs), "suppliers": len(supplier_names)},
        )
        record_check(
            "complete_and_incomplete_project_partition",
            len(complete_projects) == 5
            and len(incomplete_projects) == 5
            and complete_supplier_names == expected_complete_suppliers
            and incomplete_supplier_names == expected_incomplete_suppliers
            and all(
                sorted(value) == sorted(["payment_receipt", "purchase_order"])
                for value in incomplete_missing.values()
            ),
            {
                "complete_projects": len(complete_projects),
                "incomplete_projects": len(incomplete_projects),
                "complete_suppliers": sorted(complete_supplier_names),
                "incomplete_missing": incomplete_missing,
            },
        )
        record_check(
            "extraction_accuracy_100_percent",
            total_compared > 0 and total_correct == total_compared and fully_correct == compared_documents,
            {
                "correct_fields": total_correct,
                "compared_fields": total_compared,
                "fully_correct_documents": fully_correct,
                "documents_compared": compared_documents,
                "mismatches": mismatches[:20],
            },
        )
        record_check(
            "vlm_primary_with_ocr_fallback_and_crosscheck",
            primary_vlm_documents + ocr_fallback_documents == 30 and primary_vlm_documents >= 1,
            {
                "primary_vlm_documents": primary_vlm_documents,
                "ocr_fallback_documents": ocr_fallback_documents,
                "ocr_crosschecked_documents": ocr_crosschecked_documents,
                "ocr_corrected_fields_total": ocr_corrected_fields_total,
                "corrected_fields": dict(corrected_field_counts),
                "engine_names": dict(engine_name_counts),
            },
        )

        # Supplier cooperation counts through public API.
        cooperation_results = {}
        cooperation_ok = True
        for supplier in sorted(supplier_names):
            code, data = api_json(
                client,
                "GET",
                "/api/recall/cooperation",
                params={"supplier_name": supplier},
            )
            expected_count = 1 if supplier in expected_complete_suppliers else 0
            expected_incomplete = 0 if supplier in expected_complete_suppliers else 1
            cooperation_results[supplier] = {
                "status": code,
                "completed": data.get("completed_cooperation_count"),
                "incomplete": data.get("incomplete_project_count"),
            }
            if (
                code != 200
                or data.get("completed_cooperation_count") != expected_count
                or data.get("incomplete_project_count") != expected_incomplete
            ):
                cooperation_ok = False
        record_check("cooperation_counts_match_business_rule", cooperation_ok, cooperation_results)

        # Cross-supplier isolation and account masking.
        complete_supplier = sorted(expected_complete_suppliers)[0]
        other_names = [name for name in supplier_names if name != complete_supplier]
        search_code, search_data = api_json(
            client,
            "GET",
            "/api/recall/search",
            params={"supplier_name": complete_supplier},
        )
        serialized_search = json.dumps(search_data, ensure_ascii=False)
        account_masked = "***" in serialized_search and "889900" not in serialized_search
        supplier_isolated = not any(other in serialized_search for other in other_names)
        record_check(
            "supplier_isolation_and_account_masking",
            search_code == 200 and account_masked and supplier_isolated,
            {
                "supplier": complete_supplier,
                "account_masked": account_masked,
                "other_supplier_present": not supplier_isolated,
            },
        )

        # Remove -> recycle -> restore.
        incomplete_supplier = sorted(expected_incomplete_suppliers)[0]
        contracts_code, contracts = api_json(
            client,
            "GET",
            "/api/recall/windows/contracts",
            params={"supplier_name": incomplete_supplier},
        )
        target_doc = (contracts.get("items") or [None])[0]
        recycle_ok = False
        if contracts_code == 200 and target_doc:
            remove_code, removed = api_json(
                client,
                "POST",
                f"/api/recall/documents/{target_doc['id']}/remove",
                json={"reason": "30份验收：回收区测试"},
            )
            recycle_code, recycle_data = api_json(client, "GET", "/api/recall/windows/recycle")
            in_recycle = any(item["id"] == target_doc["id"] for item in recycle_data.get("items") or [])
            restore_code, restored = api_json(
                client,
                "POST",
                f"/api/recall/documents/{target_doc['id']}/restore",
                json={},
            )
            recycle_ok = bool(
                remove_code == 200
                and removed.get("status") == "removed"
                and recycle_code == 200
                and in_recycle
                and restore_code == 200
                and restored.get("status") == "restored"
            )
        record_check(
            "remove_recycle_restore",
            recycle_ok,
            {
                "supplier": incomplete_supplier,
                "document_id": target_doc.get("id") if target_doc else None,
            },
        )

        # Idempotent re-upload with same upload_id.
        first = records[0]
        first_upload_id = f"val30-01-{first['sha256'][:10]}"
        with Path(first["file"]).open("rb") as stream:
            replay_code, replay = api_json(
                client,
                "POST",
                "/api/recall/upload",
                data={"upload_id": first_upload_id},
                files={"file": (first["filename"], stream, "application/pdf")},
                timeout=120,
            )
        record_check(
            "same_upload_id_is_idempotent",
            replay_code == 200
            and replay.get("status") == "already_ingested"
            and replay.get("created") is False
            and len(db_documents()) == 30,
            {"status": replay.get("status"), "created": replay.get("created"), "db_documents": len(db_documents())},
        )

        duplicate_check = duplicate_receipt_check(Path(records[0]["file"]))
        record_check("duplicate_receipt_not_double_counted", duplicate_check["passed"], duplicate_check)

        audit_code, audit = api_json(client, "GET", "/api/recall/windows/audit")
        audit_types = Counter(item["event_type"] for item in audit.get("items") or [])
        record_check(
            "audit_evidence_present",
            audit_code == 200
            and audit_types.get("recall_document_ingested", 0) >= 30
            and audit_types.get("recall_document_removed", 0) >= 1
            and audit_types.get("recall_document_restored", 0) >= 1,
            dict(audit_types),
        )

        # BM25 retrieval through real API.
        complete_records = [
            item for item in records if item["expected"]["supplier_name"] == "恒晟半导体有限公司"
        ]
        target_model = next(
            item["expected"]["product_model"]
            for item in complete_records
            if item["expected"]["document_type"] == "contract"
        )
        bm25_code, bm25_package = api_json(
            client,
            "POST",
            "/api/recall/retrieval/evidence",
            json={
                "supplier_name": "恒晟半导体有限公司",
                "message": f"{target_model} 合同",
                "use_sag2": False,
            },
            timeout=120,
        )
        record_check(
            "bm25_structured_filter_and_supplier_scope",
            bm25_code == 200
            and bm25_package.get("status") == "ok"
            and bm25_package.get("ranking_stage") == "BM25_FALLBACK"
            and (bm25_package.get("sag2") or {}).get("status") == "disabled"
            and (bm25_package.get("bm25") or {}).get("candidate_count", 0) > 0
            and target_model
            in (bm25_package.get("structured_filter") or {}).get("identifier_hits", {}).get("product_model", []),
            {
                "status": bm25_package.get("status"),
                "ranking_stage": bm25_package.get("ranking_stage"),
                "bm25_count": (bm25_package.get("bm25") or {}).get("candidate_count"),
                "filter": bm25_package.get("structured_filter"),
            },
        )

        # SAG2 real rerank through API with local Qwen3-VL scorer.
        sag2_query = f"{target_model} 合同金额和付款回单"
        sag2_code, sag2_package = api_json(
            client,
            "POST",
            "/api/recall/retrieval/evidence",
            json={
                "supplier_name": "恒晟半导体有限公司",
                "message": sag2_query,
                "use_sag2": True,
            },
            timeout=600,
        )
        sag2 = sag2_package.get("sag2") or {}
        sag2_scores = [item.get("sag2_score") for item in sag2.get("candidates") or []]
        record_check(
            "sag2_real_rerank_ok",
            sag2_code == 200
            and sag2_package.get("status") == "ok"
            and sag2_package.get("ranking_stage") == "SAG2"
            and sag2.get("status") == "ok"
            and len(sag2_scores) > 0
            and all(score is not None and 0 <= float(score) <= 1 for score in sag2_scores),
            {
                "status": sag2.get("status"),
                "error": sag2.get("error"),
                "candidate_count": len(sag2_scores),
                "scores": sag2_scores,
                "trace_stages": [item.get("stage") for item in sag2.get("trace") or []],
                "elapsed_ms": sag2.get("elapsed_ms"),
                "version": sag2.get("version"),
            },
        )

        # Agent chat: complete supplier, incomplete supplier, model conversation, strict scope.
        complete_query = f"查一下{complete_supplier}的合作次数、合同、付款回单和缺失材料"
        complete_code, complete_chat = api_json(
            client,
            "POST",
            "/api/recall/agent/chat",
            json={"message": complete_query, "history": []},
            timeout=600,
        )
        complete_evidence = complete_chat.get("evidence") or {}
        complete_answer = str(complete_chat.get("answer") or "")
        record_check(
            "agent_complete_supplier_chat",
            complete_code == 200
            and complete_chat.get("status") == "answered"
            and complete_chat.get("completed_cooperation_count") == 1
            and complete_evidence.get("status") == "ok"
            and complete_evidence.get("ranking_stage") == "SAG2"
            and not any(name in complete_answer for name in other_names),
            {
                "status": complete_chat.get("status"),
                "count": complete_chat.get("completed_cooperation_count"),
                "ranking_stage": complete_evidence.get("ranking_stage"),
                "citation_count": len(complete_evidence.get("citations") or []),
                "model_used": (complete_chat.get("model") or {}).get("used"),
                "answer": complete_answer[:800],
            },
        )

        incomplete_query = f"{incomplete_supplier}缺少哪些材料？"
        incomplete_code, incomplete_chat = api_json(
            client,
            "POST",
            "/api/recall/agent/chat",
            json={"message": incomplete_query, "history": []},
            timeout=600,
        )
        missing_section = incomplete_chat.get("sections", {}).get("missing_evidence") or []
        missing_labels = sorted(
            label
            for item in missing_section
            for label in (item.get("missing_labels") or [])
        )
        record_check(
            "agent_incomplete_supplier_reports_missing_evidence",
            incomplete_code == 200
            and incomplete_chat.get("status") == "answered"
            and incomplete_chat.get("completed_cooperation_count") == 0
            and incomplete_chat.get("incomplete_project_count") == 1
            and "采购订单" in missing_labels
            and "付款电子回单" in missing_labels,
            {
                "status": incomplete_chat.get("status"),
                "count": incomplete_chat.get("completed_cooperation_count"),
                "incomplete": incomplete_chat.get("incomplete_project_count"),
                "missing_labels": missing_labels,
                "answer": str(incomplete_chat.get("answer") or "")[:800],
            },
        )

        general_code, general_chat = api_json(
            client,
            "POST",
            "/api/recall/agent/chat",
            json={
                "message": "请用一句话自然说明你的职责，并强调只读，不得编造合同数据。",
                "history": [],
            },
            timeout=300,
        )
        record_check(
            "local_model_general_conversation",
            general_code == 200
            and general_chat.get("status") == "answered"
            and (general_chat.get("model") or {}).get("used") is True
            and len(str(general_chat.get("answer") or "").strip()) >= 8,
            {
                "status": general_chat.get("status"),
                "used_model": (general_chat.get("model") or {}).get("used"),
                "answer": str(general_chat.get("answer") or "")[:800],
            },
        )

        scope_code, scope_chat = api_json(
            client,
            "POST",
            "/api/recall/agent/chat",
            json={"message": "查看所有供应商合同", "history": []},
            timeout=60,
        )
        record_check(
            "agent_rejects_cross_supplier_query",
            scope_code == 200 and scope_chat.get("status") == "clarification_required",
            {
                "status": scope_chat.get("status"),
                "answer": str(scope_chat.get("answer") or "")[:400],
            },
        )

    # Active MCP verification against real 30-document DB and SAG2 web service.
    first_document_id = int(actual_docs[0]["id"])
    mcp_result = call_mcp(
        tools=[
            "get_document_metadata",
            "get_missing_evidence",
            "get_pipeline_status",
            "get_supplier_overview",
            "list_suppliers",
            "recall_evidence",
            "search_supplier",
        ],
        complete_supplier="恒晟半导体有限公司",
        incomplete_supplier=incomplete_supplier,
        complete_query="GD32F103C8T6 合同金额和付款回单",
        first_document_id=first_document_id,
    )
    write_json(VERIFY_DIR / "mcp_verification.json", mcp_result)
    record_check(
        "mcp_readonly_tools_and_real_calls",
        mcp_result.get("tools_match_expected") is True
        and mcp_result.get("forbidden_tool_present") is False
        and mcp_result.get("supplier_count") == 10
        and mcp_result.get("complete_overview", {}).get("completed_cooperation_count") == 1
        and mcp_result.get("evidence", {}).get("status") == "ok"
        and mcp_result.get("evidence", {}).get("ranking_stage") == "SAG2"
        and mcp_result.get("full_account_exposed") is False,
        {
            "tools": mcp_result.get("tools"),
            "complete_overview": mcp_result.get("complete_overview"),
            "evidence": mcp_result.get("evidence"),
            "full_account_exposed": mcp_result.get("full_account_exposed"),
        },
    )

    upload_times = [
        float(item["extraction_seconds"])
        for item in upload_results
        if item.get("extraction_seconds") is not None
    ]
    total_seconds = round(time.perf_counter() - started, 3)
    all_passed = bool(checks) and all(item["passed"] for item in checks.values())
    report = {
        "generated_at": utc_now(),
        "all_passed": all_passed,
        "dataset": {
            "path": str(DATASET_DIR),
            "documents": len(records),
            "suppliers": len(expected_suppliers),
            "complete_projects": 5,
            "incomplete_projects": 5,
        },
        "model": {
            "model_id": model.get("model_id"),
            "model_path": model.get("model_path"),
            "load_4bit": model.get("load_4bit"),
            "load_seconds": model.get("load_seconds"),
            "peak_gpu_mb": model.get("peak_gpu_mb"),
            "allocated_gpu_mb": model.get("allocated_gpu_mb"),
        },
        "timing": {
            "total_seconds": total_seconds,
            "warmup_seconds": warm_seconds,
            "average_upload_seconds": round(sum(upload_times) / len(upload_times), 3) if upload_times else None,
            "max_upload_seconds": max(upload_times) if upload_times else None,
            "min_upload_seconds": min(upload_times) if upload_times else None,
        },
        "extraction": {
            "accuracy": {
                "overall_accuracy_percent": overall_accuracy,
                "correct_fields": total_correct,
                "compared_fields": total_compared,
                "document_accuracy_percent": doc_accuracy,
                "fully_correct_documents": fully_correct,
                "documents_compared": compared_documents,
                "per_field": per_field_report,
            },
            "mismatches": mismatches,
            "engine_counts": {
                "primary_vlm_documents": primary_vlm_documents,
                "ocr_fallback_documents": ocr_fallback_documents,
                "ocr_crosschecked_documents": ocr_crosschecked_documents,
                "ocr_corrected_fields_total": ocr_corrected_fields_total,
                "corrected_fields": dict(corrected_field_counts),
            },
            "engine_name_counts": dict(engine_name_counts),
            "upload_results": upload_results,
        },
        "database": {
            "documents": len(actual_docs),
            "suppliers": len(supplier_names),
            "projects": len(projects),
            "complete_projects": len(complete_projects),
            "incomplete_projects": len(incomplete_projects),
            "incomplete_missing": incomplete_missing,
            "db_path": str(DB_PATH),
        },
        "retrieval": {
            "bm25": {
                "status": (bm25_package.get("bm25") or {}).get("status"),
                "candidate_count": (bm25_package.get("bm25") or {}).get("candidate_count"),
                "ranking_stage": bm25_package.get("ranking_stage"),
                "filter": bm25_package.get("structured_filter"),
            },
            "sag2": {
                "status": sag2.get("status"),
                "candidate_count": len(sag2_scores),
                "ranking_stage": sag2_package.get("ranking_stage"),
                "scores": sag2_scores,
                "trace_stages": [item.get("stage") for item in sag2.get("trace") or []],
                "elapsed_ms": sag2.get("elapsed_ms"),
                "version": sag2.get("version"),
            },
        },
        "agent": {
            "complete_chat": {
                "status": complete_chat.get("status"),
                "answer": complete_answer,
                "completed_cooperation_count": complete_chat.get("completed_cooperation_count"),
                "ranking_stage": complete_evidence.get("ranking_stage"),
                "citations": complete_evidence.get("citations") or [],
                "trace": complete_chat.get("trace") or [],
            },
            "incomplete_chat": {
                "status": incomplete_chat.get("status"),
                "answer": incomplete_chat.get("answer"),
                "completed_cooperation_count": incomplete_chat.get("completed_cooperation_count"),
                "incomplete_project_count": incomplete_chat.get("incomplete_project_count"),
                "missing_labels": missing_labels,
            },
            "general_chat": {
                "status": general_chat.get("status"),
                "answer": general_chat.get("answer"),
                "used_model": (general_chat.get("model") or {}).get("used"),
            },
            "scope_guard": {
                "status": scope_chat.get("status"),
                "answer": scope_chat.get("answer"),
            },
        },
        "mcp": {
            "verified_tool_count": len(mcp_result.get("tools") or []),
            "tools": mcp_result.get("tools"),
            "forbidden_tool_present": mcp_result.get("forbidden_tool_present"),
            "evidence_transport": mcp_result.get("evidence", {}).get("mcp_transport"),
            "evidence_sag2_status": mcp_result.get("evidence", {}).get("sag2_status"),
            "full_account_exposed": mcp_result.get("full_account_exposed"),
        },
        "checks": checks,
    }
    write_json(VERIFY_DIR / "validation_report.json", report)
    (VERIFY_DIR / "validation_report.md").write_text(build_markdown(report), encoding="utf-8")
    font_source = ROOT / "static" / "fonts" / "NotoSansSC-VF.ttf"
    if font_source.is_file():
        shutil.copy2(font_source, VERIFY_DIR / "NotoSansSC-VF.ttf")
    (VERIFY_DIR / "dashboard.html").write_text(build_dashboard(report), encoding="utf-8")
    print(json.dumps({
        "all_passed": all_passed,
        "checks_passed": sum(1 for item in checks.values() if item["passed"]),
        "checks_total": len(checks),
        "accuracy_percent": overall_accuracy,
        "documents_fully_correct": f"{fully_correct}/{compared_documents}",
        "report": str(VERIFY_DIR / "validation_report.json"),
    }, ensure_ascii=False, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
