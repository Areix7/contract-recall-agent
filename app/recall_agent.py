from __future__ import annotations

import asyncio
import copy
import datetime as dt
import json
import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .config import DB_PATH, TENANT_ID
from . import feishu, recall_notifications, recall_retrieval, recall_service, recall_store
from .model_settings import discover_models, load_model_settings
from .qwen3vl_agent_model import get_agent_model

ELECTRONIC_TYPES = {"purchase_order", "invoice", "payment_receipt"}
_RESPONSE_CACHE: OrderedDict[tuple[Any, ...], tuple[float, dict[str, Any]]] = OrderedDict()
_RESPONSE_CACHE_LOCK = threading.Lock()
_RESPONSE_CACHE_SIZE = max(8, int(os.getenv("LINKCRUX_RESPONSE_CACHE_SIZE", "128")))
_RESPONSE_CACHE_TTL = max(1.0, float(os.getenv("LINKCRUX_RESPONSE_CACHE_TTL", "300")))


def _database_cache_token(db_path: Path | str) -> tuple[Any, ...]:
    target = Path(db_path).resolve()
    parts: list[Any] = [str(target)]
    for path in (target, Path(str(target) + "-wal")):
        try:
            stat = path.stat()
            parts.append((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino))
        except OSError:
            parts.append((str(path), None))
    return tuple(parts)


def _response_cache_key(
    message: str,
    *,
    supplier_name: str | None,
    history: list[dict[str, Any]] | None,
    use_model: bool | None,
    db_path: Path | str,
) -> tuple[Any, ...]:
    model = get_agent_model().status()
    contextual = any(word in message for word in ("它", "其", "这家", "那家", "这个", "那个", "刚才", "上面"))
    history_key = (
        tuple((str(item.get("role") or ""), str(item.get("content") or "")[:500]) for item in (history or [])[-10:])
        if contextual
        else ()
    )
    return (
        _database_cache_token(db_path),
        message.strip(),
        str(supplier_name or "").strip(),
        _model_enabled(use_model),
        model.get("model_id"),
        model.get("model_path"),
        bool(model.get("load_4bit")),
        history_key,
    )


def _response_cache_get(key: tuple[Any, ...]) -> dict[str, Any] | None:
    now = time.monotonic()
    with _RESPONSE_CACHE_LOCK:
        entry = _RESPONSE_CACHE.get(key)
        if entry is None:
            return None
        expires_at, response = entry
        if expires_at <= now:
            _RESPONSE_CACHE.pop(key, None)
            return None
        _RESPONSE_CACHE.move_to_end(key)
        return copy.deepcopy(response)


def _response_cache_put(key: tuple[Any, ...], response: dict[str, Any]) -> None:
    if response.get("status") != "answered" or not response.get("supplier_name"):
        return
    with _RESPONSE_CACHE_LOCK:
        _RESPONSE_CACHE[key] = (time.monotonic() + _RESPONSE_CACHE_TTL, copy.deepcopy(response))
        _RESPONSE_CACHE.move_to_end(key)
        while len(_RESPONSE_CACHE) > _RESPONSE_CACHE_SIZE:
            _RESPONSE_CACHE.popitem(last=False)


def clear_response_cache() -> None:
    with _RESPONSE_CACHE_LOCK:
        _RESPONSE_CACHE.clear()


def _supplier_list(tenant_id: str, db_path: Path | str) -> list[dict[str, Any]]:
    return recall_service.list_suppliers(role="agent", tenant_id=tenant_id, db_path=db_path)


def _match_supplier(message: str, suppliers: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, list[str]]:
    normalized_message = recall_store.normalize_supplier_name(message)

    def aliases(name: str) -> set[str]:
        normalized = recall_store.normalize_supplier_name(name)
        values = {normalized}
        without_parentheses = re.sub(r"[\(（][^\)）]*[\)）]", "", normalized)
        values.add(without_parentheses)
        for value in list(values):
            stripped = re.sub(
                r"(股份有限公司|有限责任公司|有限公司|公司)$",
                "",
                value,
            )
            if len(stripped) >= 2:
                values.add(stripped)
        return {value for value in values if len(value) >= 2}

    scored: list[tuple[int, dict[str, Any]]] = []
    for supplier in suppliers:
        hits = [alias for alias in aliases(supplier["supplier_name"]) if alias in normalized_message]
        if hits:
            scored.append((max(len(alias) for alias in hits), supplier))
    if scored:
        best_score = max(score for score, _ in scored)
        top = [supplier for score, supplier in scored if score == best_score]
        unique = {supplier["supplier_name"]: supplier for supplier in top}
        if len(unique) == 1:
            return next(iter(unique.values())), []
        return None, [supplier["supplier_name"] for supplier in unique.values()]
    return None, [supplier["supplier_name"] for supplier in suppliers]


def _wants(message: str) -> dict[str, bool]:
    text = message.lower()
    return {
        "count": any(word in text for word in ("几次", "多少次", "合作", "次数", "几回")),
        "contracts": any(word in text for word in ("合同", "协议")),
        "electronic": any(word in text for word in ("电子单", "电子合同单", "订单", "发票", "回单", "凭证")),
        "missing": any(word in text for word in ("缺", "没有对应", "少", "漏")),
        "payment": any(word in text for word in ("付款", "账户", "付款时间")),
        "all": any(word in text for word in ("全部", "所有", "完整", "一起")),
        "history": any(word in text for word in ("前几次", "历次", "历史", "哪些合作", "哪几笔", "采购项目")),
    }


def _looks_like_business_query(message: str, wants: dict[str, bool]) -> bool:
    if any(wants[key] for key in ("count", "electronic", "missing", "payment", "all", "history")):
        return True
    compact = re.sub(r"\s+", "", message)
    subject = any(
        word in compact
        for word in ("供应商", "采购", "合同", "订单", "发票", "回单", "付款", "账户", "凭证", "项目")
    )
    action = any(
        word in compact
        for word in ("查", "找", "列出", "显示", "给我", "最近", "历史", "哪些", "多少", "几次", "有没有", "缺", "上传", "入库", "调出", "返回")
    )
    return subject and action


def _facts_from_overview(overview: dict[str, Any]) -> dict[str, Any]:
    documents = [
        doc
        for project in overview.get("projects", [])
        for doc in project.get("documents", [])
    ]
    contracts = [doc for doc in documents if doc["document_type"] == "contract"]
    electronic = [doc for doc in documents if doc["document_type"] in ELECTRONIC_TYPES]
    reminders = []
    for project in reversed(overview.get("projects", [])):
        if project.get("status") == "complete":
            continue
        missing = list(project.get("missing_types") or [])
        labels = [recall_store.DOCUMENT_TYPE_LABELS.get(kind, kind) for kind in missing]
        reminders.append(
            {
                "project_id": project["id"],
                "supplier_name": overview["supplier"]["supplier_name"],
                "missing_types": missing,
                "missing_labels": labels,
                "document_count": len(project.get("documents", [])),
                "message": f"供应商 {overview['supplier']['supplier_name']} 的采购项目缺少：{'、'.join(labels)}",
            }
        )
    completed = int(overview.get("completed_cooperation_count") or 0)
    incomplete = int(overview.get("incomplete_project_count") or 0)
    supplier = overview["supplier"]["supplier_name"]
    cooperation = {
        "found": True,
        "supplier_name": supplier,
        "completed_cooperation_count": completed,
        "incomplete_project_count": incomplete,
        "answer": (
            f"截至当前数据库，与{supplier}完成的合作共 {completed} 次；"
            f"另有 {incomplete} 个项目材料不完整，不计入已合作次数。"
            if incomplete
            else f"截至当前数据库，与{supplier}完成的合作共 {completed} 次。"
        ),
        "project_ids": [int(project["id"]) for project in overview.get("projects", [])],
    }
    return {
        "contracts": contracts,
        "electronic": electronic,
        "reminders": reminders,
        "cooperation": cooperation,
    }


def _project_summaries(overview: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for project in overview.get("projects", []):
        result.append(
            {
                "id": project["id"],
                "status": project["status"],
                "product_model": project.get("product_model"),
                "amount": project.get("amount"),
                "purchase_date": project.get("purchase_date"),
                "payment_date": project.get("payment_date"),
                "missing_types": project.get("missing_types") or [],
                "document_types": project.get("document_types") or [],
                "documents": [
                    {
                        "id": doc["id"],
                        "document_type": doc["document_type"],
                        "filename": doc["filename"],
                        "duplicate_of_document_id": doc.get("duplicate_of_document_id"),
                    }
                    for doc in project.get("documents", [])
                ],
            }
        )
    return result


def _deterministic_answer(
    supplier_name: str,
    cooperation: dict[str, Any],
    reminders: list[dict[str, Any]],
    contracts: list[dict[str, Any]],
    electronic: list[dict[str, Any]],
    wants: dict[str, bool],
) -> str:
    lines = [cooperation["answer"]]
    if wants["electronic"] or wants["missing"] or wants["all"] or wants["payment"]:
        if reminders:
            for reminder in reminders:
                labels = "、".join(reminder.get("missing_labels") or [])
                lines.append(f"项目 #{reminder['project_id']} 缺少：{labels}。")
        else:
            lines.append("当前没有发现材料不完整的项目。")
    if wants["contracts"] or wants["all"]:
        lines.append(f"共召回 {len(contracts)} 份合同资料。")
        if not contracts:
            lines.append("该供应商名下目前没有采购合同记录。")
    if wants["electronic"] or wants["payment"] or wants["all"]:
        if electronic:
            counts: dict[str, int] = {}
            for doc in electronic:
                counts[doc["document_type"]] = counts.get(doc["document_type"], 0) + 1
            parts = []
            for kind, label in (
                ("purchase_order", "采购订单"),
                ("invoice", "增值税发票"),
                ("payment_receipt", "付款电子回单"),
            ):
                if counts.get(kind):
                    parts.append(f"{label} {counts[kind]} 份")
            lines.append("电子单据：" + "、".join(parts) + "。")
        else:
            lines.append("该供应商名下目前没有采购订单、发票或付款电子回单记录。")
    return " ".join(lines)


def _model_answer_is_safe(
    answer: str,
    cooperation: dict[str, Any],
    reminders: list[dict[str, Any]],
    other_suppliers: list[str],
    *,
    require_count: bool = True,
    require_missing: bool = True,
) -> bool:
    if not answer or len(answer.strip()) < 4:
        return False
    if any(name and name in answer for name in other_suppliers):
        return False
    count = int(cooperation["completed_cooperation_count"])
    if require_count and not re.search(rf"(?<!\d){count}(?!\d)", answer):
        return False
    for reminder in reminders if require_missing else []:
        labels = reminder.get("missing_labels") or []
        if labels and not all(label in answer for label in labels):
            return False
    return True


def _explicit_counts_in_answer(answer: str) -> set[int]:
    counts = {int(value) for value in re.findall(r"(?<!\d)(\d+)\s*次", answer)}
    chinese = {
        "零": 0,
        "一": 1,
        "二": 2,
        "两": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
        "十": 10,
    }
    for token in re.findall(r"([零一二两三四五六七八九十]+)\s*次", answer):
        if token in chinese:
            counts.add(chinese[token])
    return counts


def _general_response(message: str, suppliers: list[dict[str, Any]]) -> dict[str, Any] | None:
    compact = re.sub(r"[\s，,。.!！?？~～]+", "", message).lower()
    if compact in {"你好", "您好", "嗨", "哈喽", "在吗", "hi", "hello", "hey"}:
        answer = "你好，我是本地合同召回助手。日常问题和合同资料查询都可以直接问我；业务查询时请直接说出供应商名称。"
        action = "识别为问候"
    elif any(
        token in compact
        for token in ("你是谁", "你叫什么", "自我介绍", "你可以做什么", "你能做什么", "你会什么", "怎么用", "使用说明", "帮助")
    ):
        answer = (
            "我是本地合同召回助手，由一个主 Agent 和两个只读子 Agent 组成："
            "合同调查子 Agent 只读合同与证据，电子单据子 Agent 只读订单、发票、付款回单并检查缺证，主 Agent 负责调度和回答。"
            "你可以直接聊天，也可以指定一个供应商查询合作次数、合同和缺失电子单据。"
            "我只能读取和解释，不能移除、恢复、修改账户或执行付款。"
        )
        action = "说明身份与能力"
    elif any(token in compact for token in ("谢谢", "感谢", "多谢")):
        answer = "不客气。需要查某家供应商的合同、电子单据或合作次数时，直接告诉我供应商名称。"
        action = "回应感谢"
    elif any(token in compact for token in ("再见", "拜拜", "下次见")):
        answer = "好的，需要查合同和电子单据时再叫我。"
        action = "结束对话"
    elif any(token in compact for token in ("今天星期几", "今天几号", "今天日期", "现在几点", "现在时间")):
        now = dt.datetime.now()
        weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
        answer = f"现在是 {now:%Y-%m-%d} {now:%H:%M}，{weekdays[now.weekday()]}。"
        action = "回答日期时间"
    elif "模型" in compact and any(token in compact for token in ("状态", "启动", "加载", "可用", "好了吗")):
        model = get_agent_model().status()
        model_name = str(model.get("model_id") or "本地模型").split("/")[-1]
        if model.get("loaded"):
            answer = f"本地 {model_name} 已加载，可以开始自由对话和回答合同问题。"
            action = "报告模型已加载"
        elif model.get("model_path_exists"):
            answer = f"本地 {model_name} 权重存在，当前尚未加载完成；页面会自动启动模型。"
            action = "报告模型待加载"
        else:
            answer = "本地模型权重目录不存在，请检查 LINKCRUX_RECALL_AGENT_MODEL_PATH。"
            action = "报告模型权重缺失"
    else:
        return None
    return {
        "status": "answered",
        "answer": answer,
        "supplier_name": None,
        "suggested_suppliers": [],
        "sections": {},
        "reminder_results": [],
        "trace": [{"agent": "main_agent", "action": action}],
        "model": {"used": False, "status": get_agent_model().status()},
    }


def _model_enabled(use_model: bool | None) -> bool:
    env_use_model = os.getenv("LINKCRUX_RECALL_AGENT_USE_MODEL", "1").lower() not in {
        "0",
        "false",
        "no",
    }
    return env_use_model if use_model is None else bool(use_model)


async def _general_model_response(
    message: str,
    *,
    history: list[dict[str, Any]] | None,
    use_model: bool | None,
) -> dict[str, Any]:
    model = get_agent_model()
    model_status = model.status()
    model_name = str(model_status.get("model_id") or "本地模型").split("/")[-1]
    if _model_enabled(use_model) and model_status.get("model_path_exists"):
        system_prompt = (
            "你是本地合同召回助手的主 Agent。你既能进行自然、开放的多轮对话，也能查询合同资料。"
            f"当前日期时间是 {dt.datetime.now():%Y-%m-%d %H:%M}。"
            "本轮是普通对话，没有查询供应商业务事实，因此不得编造任何供应商、合同、金额、账户、合作次数或缺失材料。"
            "回答要自然、直接、中文；如果问题超出你的能力，明确说明，不能假装已经执行过操作。"
            "你不能入库、删除、恢复、修改账户或执行付款。"
        )
        try:
            candidate = await asyncio.to_thread(
                model.chat,
                system_prompt,
                message,
                history=history,
                max_new_tokens=320,
            )
            if candidate.strip():
                return {
                    "status": "answered",
                    "answer": candidate.strip(),
                    "supplier_name": None,
                    "suggested_suppliers": [],
                    "sections": {},
                    "reminder_results": [],
                    "trace": [{"agent": "main_agent", "action": "本地模型自由对话"}],
                    "model": {"used": True, "status": model.status()},
                }
        except Exception as exc:
            model_error = f"{type(exc).__name__}: {exc}"
        else:
            model_error = None
    else:
        model_error = None

    answer = (
        f"当前本地模型 {model_name} 尚未启用或未加载，这个普通问题暂时无法回答。"
        "合同业务查询仍然可以直接指定供应商进行。"
    )
    return {
        "status": "answered",
        "answer": answer,
        "supplier_name": None,
        "suggested_suppliers": [],
        "sections": {},
        "reminder_results": [],
        "trace": [{"agent": "main_agent", "action": "自由对话模型不可用"}],
        "model": {
            "used": False,
            "status": model.status(),
            **({"error": model_error} if model_error else {}),
        },
    }


async def chat(
    message: str,
    *,
    role: str = "finance",
    supplier_name: str | None = None,
    history: list[dict[str, Any]] | None = None,
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
    use_model: bool | None = None,
    reminder_sender=None,
) -> dict[str, Any]:
    recall_service._require_role(role, recall_service.FINANCE_ROLES)
    recall_store.init_recall_db(Path(db_path))
    message = (message or "").strip()
    if not message:
        raise ValueError("message is required")

    general = _general_response(message, [])
    if general is not None:
        return general

    wants = _wants(message)
    business_query = _looks_like_business_query(message, wants)
    cache_key = None
    if _model_enabled(use_model) and reminder_sender is None and (business_query or supplier_name):
        cache_key = _response_cache_key(
            message,
            supplier_name=supplier_name,
            history=history,
            use_model=use_model,
            db_path=db_path,
        )
        cached = _response_cache_get(cache_key)
        if cached is not None:
            cached["response_cache_hit"] = True
            return cached

    suppliers = _supplier_list(tenant_id, db_path)
    matched, candidates = _match_supplier(message, suppliers)
    if matched is None and not business_query:
        return await _general_model_response(
            message,
            history=history,
            use_model=use_model,
        )

    selected = None
    if matched is not None:
        selected = matched
    elif supplier_name:
        selected, _ = _match_supplier(str(supplier_name), suppliers)
        if selected is None:
            normalized = recall_store.normalize_supplier_name(str(supplier_name))
            selected = next(
                (item for item in suppliers if item["normalized_name"] == normalized),
                None,
            )
        if selected is None:
            return {
                "status": "clarification_required",
                "answer": f"没有找到供应商“{supplier_name}”。请先确认供应商公司名称。",
                "suggested_suppliers": [item["supplier_name"] for item in suppliers][:10],
                "sections": {},
                "trace": [{"agent": "main_agent", "action": "拒绝跨供应商查询"}],
            }
    elif business_query:
        if candidates:
            answer = "请先指定一个供应商公司名称，我不能跨供应商查询。可选：" + "、".join(candidates[:8])
        else:
            answer = "请先指定供应商公司名称，我不能跨供应商查询。"
        return {
            "status": "clarification_required",
            "answer": answer,
            "suggested_suppliers": candidates[:10],
            "sections": {},
            "trace": [{"agent": "main_agent", "action": "缺少供应商范围，停止查询"}],
        }
    else:
        return await _general_model_response(
            message,
            history=history,
            use_model=use_model,
        )

    canonical_supplier = selected["supplier_name"]
    overview = await asyncio.to_thread(
        recall_service.search_supplier,
        canonical_supplier,
        role="agent",
        tenant_id=tenant_id,
        db_path=db_path,
    )
    facts_bundle = _facts_from_overview(overview)
    contracts = facts_bundle["contracts"]
    electronic = facts_bundle["electronic"]
    reminders = facts_bundle["reminders"]
    cooperation = facts_bundle["cooperation"]
    selected_electronic = electronic
    if wants["payment"] and not (wants["electronic"] or wants["all"]):
        selected_electronic = [
            doc for doc in electronic if doc["document_type"] == "payment_receipt"
        ]

    model_runtime = get_agent_model()
    should_use_model = _model_enabled(use_model)
    try:
        evidence_package = await recall_retrieval.build_evidence_package(
            message,
            canonical_supplier,
            role=role,
            tenant_id=tenant_id,
            db_path=db_path,
            use_sag2=bool(should_use_model and model_runtime.model_path.is_dir()),
        )
    except Exception as exc:
        evidence_package = {
            "status": "failed",
            "query": message,
            "supplier_name": canonical_supplier,
            "ranking_stage": "BM25_FALLBACK",
            "error": f"{type(exc).__name__}: {exc}",
            "citations": [],
            "conflicts": [],
            "missing_evidence": reminders,
            "scope": {"supplier_isolated": True, "account_masked": True, "role": role},
        }

    try:
        reminder_results = await recall_notifications.notify_missing_evidence(
            reminders,
            tenant_id=tenant_id,
            db_path=db_path,
            sender=reminder_sender,
        )
    except Exception as exc:
        reminder_results = [
            {"status": "failed", "detail": f"{type(exc).__name__}: {exc}"}
        ]

    deterministic = _deterministic_answer(
        canonical_supplier, cooperation, reminders, contracts, selected_electronic, wants
    )

    final_answer = deterministic
    used_model = False
    model_error = None
    model_debug = None
    if should_use_model and model_runtime.model_path.is_dir():
        facts = {
            "supplier_name": canonical_supplier,
            "question": message,
            "cooperation": cooperation,
            "missing_evidence": reminders,
            "contracts": [
                {"filename": doc["filename"], "amount": doc.get("amount"), "purchase_date": doc.get("purchase_date")}
                for doc in contracts
            ] if wants["contracts"] or wants["all"] else [],
            "electronic_documents": [
                {
                    "document_type": doc["document_type"],
                    "filename": doc["filename"],
                    "payment_date": doc.get("payment_date"),
                    "amount": doc.get("amount"),
                    "payer_account": doc.get("payer_account"),
                    "payee_account": doc.get("payee_account"),
                }
                for doc in selected_electronic
            ] if wants["electronic"] or wants["payment"] or wants["all"] else [],
            "answer_basis": deterministic,
            "retrieval_evidence": recall_retrieval.compact_for_prompt(evidence_package),
        }
        model_name = str(model_runtime.status().get("model_id") or "本地模型").split("/")[-1]
        system_prompt = (
            "你是本地合同资料召回助手的主 Agent。请基于给定 facts 和对话上下文自然回答用户问题。"
            "只能依据 facts 回答，不得跨供应商，不得编造数字，不得输出完整银行账户。"
            "必须使用中文；问什么就围绕什么回答，可以自然解释，但不得改变确定的合作次数、项目状态和缺失材料名称。"
            "facts 中的 retrieval_evidence 是 SQLite 过滤、BM25、SAG2 与证据包的真实结果；引用时只能引用其中存在的文件名、字段和缺失材料。"
            "如果 ranking_stage 是 BM25_FALLBACK 或 status 不是 ok，不得声称 SAG2 重排成功。"
            f"当前加载的本地模型是 {model_name}。"
        )
        try:
            candidate = await asyncio.to_thread(
                model_runtime.chat,
                system_prompt,
                json.dumps(facts, ensure_ascii=False),
                history=history,
                cache_material={
                    "kind": "business",
                    "system": system_prompt,
                    "facts": facts,
                },
                max_new_tokens=360,
            )
            other_suppliers = [
                item["supplier_name"]
                for item in suppliers
                if item["supplier_name"] != canonical_supplier
            ]
            candidate_safe = _model_answer_is_safe(
                candidate,
                cooperation,
                reminders,
                other_suppliers,
                require_count=False,
                require_missing=False,
            )
            expected_count = int(cooperation["completed_cooperation_count"])
            explicit_counts = _explicit_counts_in_answer(candidate)
            count_conflict = bool(explicit_counts and expected_count not in explicit_counts)
            if candidate_safe and not count_conflict:
                require_count = bool(wants["count"] or not any(wants.values()))
                require_missing = bool(wants["missing"] or wants["electronic"] or wants["all"])
                if require_count and expected_count not in explicit_counts:
                    candidate = f"{candidate} {cooperation['answer']}"
                if require_missing:
                    missing_lines = []
                    for reminder in reminders:
                        labels = reminder.get("missing_labels") or []
                        if labels and not all(label in candidate for label in labels):
                            missing_lines.append(
                                f"项目 #{reminder['project_id']} 缺少：{'、'.join(labels)}。"
                            )
                    if missing_lines:
                        candidate = f"{candidate} " + " ".join(missing_lines)
                if canonical_supplier not in candidate:
                    candidate = f"{canonical_supplier}：{candidate}"
                if (
                    wants["count"]
                    and cooperation["incomplete_project_count"]
                    and "不计入" not in candidate
                ):
                    candidate += " 材料不完整的项目不计入已合作次数。"
                final_answer = candidate
                used_model = True
            elif os.getenv("LINKCRUX_RECALL_AGENT_DEBUG", "0") == "1":
                model_debug = candidate[:1200]
        except Exception as exc:
            model_error = f"{type(exc).__name__}: {exc}"

    sections: dict[str, Any] = {
        "projects": _project_summaries(overview)
        if (
            wants["history"]
            or not any(wants.values())
            or (
                wants["count"]
                and not wants["contracts"]
                and not wants["electronic"]
                and not wants["missing"]
                and not wants["payment"]
            )
        )
        else [],
        "contracts": contracts if (wants["contracts"] or wants["all"]) else [],
        "electronic_documents": selected_electronic if (wants["electronic"] or wants["payment"] or wants["all"]) else [],
        "missing_evidence": reminders if (wants["missing"] or wants["electronic"] or wants["all"] or reminders) else [],
    }
    model_status = model_runtime.status()
    if model_error is not None:
        model_status["last_error"] = model_error
    model_name = str(model_status.get("model_id") or "本地模型").split("/")[-1]
    trace = [
        {"agent": "main_agent", "action": "识别问题并锁定单一供应商", "supplier": canonical_supplier},
        {
            "agent": "main_agent",
            "action": f"本地 {model_name} 生成最终回答" if used_model else "规则模板生成最终回答",
        },
        {"agent": "contract_subagent", "action": "只读查询合同与证据", "count": len(contracts)},
        {"agent": "electronic_subagent", "action": "只读查询订单、发票、付款回单与缺证", "count": len(selected_electronic), "missing_projects": len(reminders)},
        {
            "agent": "retrieval_workflow",
            "action": f"SQLite ACL 过滤 → BM25 → {evidence_package.get('ranking_stage', 'BM25_FALLBACK')} → 证据包",
            "count": len(evidence_package.get("citations") or []),
        },
        {"agent": "workflow", "action": "24小时去重后处理飞书缺单提醒", "results": reminder_results},
    ]
    result = {
        "status": "answered",
        "supplier_name": canonical_supplier,
        "answer": final_answer,
        "completed_cooperation_count": cooperation["completed_cooperation_count"],
        "incomplete_project_count": cooperation["incomplete_project_count"],
        "sections": sections,
        "evidence": evidence_package,
        "reminder_results": reminder_results,
        "trace": trace,
        "model": {
            "used": used_model,
            "status": model_status,
            **({"candidate_rejected": model_debug} if model_debug else {}),
        },
    }
    if cache_key is not None:
        _response_cache_put(cache_key, result)
    return result


def status() -> dict[str, Any]:
    model = get_agent_model().status()
    ingest = feishu.ingest_status()
    return {
        "model": model,
        "use_model": _model_enabled(None),
        "read_only": True,
        "agents": ["main_agent", "contract_subagent", "electronic_subagent"],
        "pipeline": [
            "knowledge_sources",
            "sqlite_acl_filter",
            "bm25",
            "sag2",
            "evidence_package",
            "main_agent",
            "mcp_readonly_tools",
            "workflow_audit",
            "obsidian_retrospective",
        ],
        "retrieval": recall_retrieval.retrieval_status(),
        "strict_supplier_scope": True,
        "feishu_ingest_configured": bool(ingest["connected"]),
        "feishu_ingest_credentials_saved": bool(ingest["credentials_saved"]),
        "feishu_ingest_detail": ingest["detail"],
    }


def model_settings_view() -> dict[str, Any]:
    configured = load_model_settings()
    return {
        "current": get_agent_model().status(),
        "configured": configured,
        "available": discover_models(configured),
    }


async def configure_model(
    role: str,
    *,
    model_id: str,
    model_path: str,
    load_4bit: bool = True,
    reload: bool = True,
) -> dict[str, Any]:
    recall_service._require_role(role, recall_service.FINANCE_ROLES)
    try:
        model_status = await asyncio.to_thread(
            get_agent_model().configure,
            model_id=model_id,
            model_path=model_path,
            load_4bit=load_4bit,
            reload=reload,
        )
        clear_response_cache()
        if reload and not model_status.get("loaded"):
            return {
                "status": "failed",
                "detail": model_status.get("last_error") or "模型切换后加载失败",
                "model": model_status,
            }
        return {
            "status": "ready" if model_status.get("loaded") else "configured",
            "model": model_status,
        }
    except Exception as exc:
        return {
            "status": "failed",
            "detail": f"{type(exc).__name__}: {exc}",
            "model": get_agent_model().status(),
        }


async def reload_model(role: str = "finance") -> dict[str, Any]:
    recall_service._require_role(role, recall_service.FINANCE_ROLES)
    model_status = await asyncio.to_thread(get_agent_model().reload)
    clear_response_cache()
    return {
        "status": "ready" if model_status.get("loaded") else "failed",
        "detail": model_status.get("last_error"),
        "model": model_status,
    }


async def warmup_model(role: str = "finance") -> dict[str, Any]:
    recall_service._require_role(role, recall_service.FINANCE_ROLES)
    started = time.perf_counter()
    model_status = await asyncio.to_thread(get_agent_model().warmup)
    return {
        "status": "ready",
        "seconds": round(time.perf_counter() - started, 3),
        "model": model_status,
    }
