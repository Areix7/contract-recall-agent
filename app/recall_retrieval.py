from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import os
import re
import time
import unicodedata
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from . import recall_service, recall_store
from .config import DATA_DIR, DB_PATH, TENANT_ID
from .document_extractor import _extract_json_object
from .qwen3vl_agent_model import get_agent_model
from .runtime_cache import TTLCache, database_token, env_cache

DOCUMENT_TYPE_LABELS = {
    "contract": "采购合同",
    "purchase_order": "采购订单",
    "invoice": "增值税发票",
    "payment_receipt": "付款电子回单",
}
_CJK_RUN = re.compile(r"[\u3400-\u9fff]+")
_LATIN_TOKEN = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")
_STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "或", "请问", "查", "一下", "查询", "帮我", "看看",
    "什么", "哪些", "哪个", "是否", "有没有", "怎么", "多少", "这份", "这个",
}
_EVIDENCE_CACHE: TTLCache = env_cache("LINKCRUX_EVIDENCE_CACHE", default_size=128, default_ttl=300.0)


def _bool_value(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off", ""}
    return bool(value)


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _normalize(value: Any) -> str:
    return unicodedata.normalize("NFKC", str(value or "")).casefold().strip()


def tokenize_text(value: str) -> list[str]:
    text = _normalize(value)
    tokens = _LATIN_TOKEN.findall(text)
    for run in _CJK_RUN.findall(text):
        if len(run) <= 6 and run not in _STOPWORDS:
            tokens.append(run)
        tokens.extend(char for char in run if char not in _STOPWORDS)
        tokens.extend(run[i:i + 2] for i in range(max(0, len(run) - 1)))
    return [token for token in dict.fromkeys(tokens) if token and token not in _STOPWORDS]


def _tail(value: Any, limit: int) -> str:
    text = str(value or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _build_passages(overview: dict[str, Any]) -> list[dict[str, Any]]:
    supplier = str(overview["supplier"]["supplier_name"])
    passages: list[dict[str, Any]] = []
    seen: set[int] = set()
    for project in overview.get("projects", []):
        missing = project.get("missing_types") or []
        missing_labels = "、".join(DOCUMENT_TYPE_LABELS.get(kind, kind) for kind in missing)
        for doc in project.get("documents", []):
            document_id = int(doc["id"])
            if document_id in seen:
                continue
            seen.add(document_id)
            extracted = doc.get("extracted") if isinstance(doc.get("extracted"), dict) else {}
            doc_type = str(doc.get("document_type") or "")
            label = DOCUMENT_TYPE_LABELS.get(doc_type, doc_type)
            order_number = extracted.get("order_number") or ""
            invoice_number = extracted.get("invoice_number") or ""
            values = {
                "供应商": supplier,
                "采购方": extracted.get("buyer_name") or "",
                "单据类型": label,
                "文件名": doc.get("filename"),
                "合同编号": doc.get("contract_number"),
                "订单编号": order_number,
                "发票号码": invoice_number,
                "产品型号": doc.get("product_model"),
                "数量": extracted.get("quantity"),
                "单价": extracted.get("unit_price"),
                "金额": doc.get("amount"),
                "采购日期": doc.get("purchase_date"),
                "付款日期": doc.get("payment_date"),
                "付款方脱敏账户": doc.get("payer_account"),
                "收款方脱敏账户": doc.get("payee_account"),
                "回单编号": doc.get("receipt_key"),
                "项目状态": "完整" if project.get("status") == "complete" else "材料不完整",
                "缺失材料": missing_labels,
            }
            content = "\n".join(f"{key}：{value}" for key, value in values.items() if value not in (None, "")) or f"文件名：{document_id}"
            identity = doc.get("contract_number") or order_number or invoice_number or doc.get("receipt_key") or doc.get("filename")
            metadata = {
                "document_id": document_id,
                "project_id": int(project["id"]),
                "filename": doc.get("filename"),
                "document_type": doc_type,
                "contract_number": doc.get("contract_number"),
                "invoice_number": invoice_number,
                "order_number": order_number,
                "product_model": doc.get("product_model"),
                "amount": doc.get("amount"),
                "purchase_date": doc.get("purchase_date"),
                "payment_date": doc.get("payment_date"),
                "receipt_key": doc.get("receipt_key"),
                "project_status": project.get("status"),
                "missing_types": missing,
            }
            passages.append(
                {
                    "source_id": str(document_id),
                    "document_id": document_id,
                    "project_id": int(project["id"]),
                    "title": f"{label} · {supplier} · {identity}",
                    "content": content,
                    "metadata": metadata,
                }
            )
    return passages


def _structured_filter(query: str, passages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    compact_query = re.sub(r"[\s：:，,。/_-]+", "", _normalize(query))
    fields = ("contract_number", "invoice_number", "order_number", "receipt_key", "product_model")
    hits: dict[str, list[str]] = {}
    for field in fields:
        values = {str(p["metadata"].get(field)) for p in passages if p["metadata"].get(field)}
        matched = [
            value
            for value in sorted(values, key=len, reverse=True)
            if len(re.sub(r"[\s：:，,。/_-]+", "", _normalize(value))) >= 4
            and re.sub(r"[\s：:，,。/_-]+", "", _normalize(value)) in compact_query
        ]
        if matched:
            hits[field] = matched
    requested_types = [
        doc_type
        for keywords, doc_type in (
            (("合同",), "contract"),
            (("采购订单", "订单"), "purchase_order"),
            (("增值税发票", "发票"), "invoice"),
            (("付款电子回单", "电子回单", "回单", "付款留底"), "payment_receipt"),
        )
        if any(keyword in query for keyword in keywords)
    ]
    if hits:
        filtered = [
            p for p in passages
            if any(str(p["metadata"].get(field)) in values for field, values in hits.items())
        ]
        mode = "exact_identifier"
    elif requested_types:
        filtered = [p for p in passages if p["metadata"].get("document_type") in requested_types]
        mode = "document_type"
    else:
        filtered, mode = list(passages), "supplier_scope"
    if not filtered:
        filtered, mode = list(passages), "supplier_scope_fallback"
    return filtered, {
        "mode": mode,
        "identifier_hits": hits,
        "document_types": requested_types,
        "input_count": len(passages),
        "filtered_count": len(filtered),
        "supplier_isolated": True,
    }


def _bm25_rank(query: str, passages: list[dict[str, Any]], *, limit: int = 8) -> list[dict[str, Any]]:
    if not passages:
        return []
    corpus = [tokenize_text(f"{item['title']}\n{item['content']}") for item in passages]
    query_tokens = tokenize_text(query) or [_normalize(query)]
    scores = BM25Okapi(corpus).get_scores(query_tokens)
    ranked = sorted(zip(passages, scores, strict=True), key=lambda pair: (-float(pair[1]), int(pair[0]["document_id"])))[:max(1, limit)]
    return [
        {**passage, "bm25_score": round(float(score), 6), "bm25_rank": rank}
        for rank, (passage, score) in enumerate(ranked, start=1)
    ]


class LocalSAG2Scorer:
    def __init__(self) -> None:
        self.model = get_agent_model()

    async def score(
        self, query: str, candidates: list[dict[str, Any]], evidence: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        model_id = str(self.model.status().get("model_id") or "local-model")
        evidence_payload = [
            {"title": _tail(item.get("title"), 140), "score": item.get("previous_jev_score")}
            for item in evidence[:6]
        ]
        scores: dict[str, Any] = {}
        batches = []
        remaining = list(candidates)
        for attempt in range(1, 3):
            candidate_payload = [
                {"id": str(item["id"]), "title": _tail(item.get("title"), 160), "passage": _tail(item.get("content"), 900)}
                for item in remaining
            ]
            ids = [str(item["id"]) for item in remaining]
            prompt = (
                "你是 SAG2 有限候选重排器。判断每个候选是否直接提供回答原问题所需的事实证据。"
                "只输出一个合法 JSON 对象，key 必须是候选 id 字符串，value 必须是 0 到 1 的数字。"
                f"必须为以下每个 id 输出一项，不得遗漏或增加 id：{json.dumps(ids, ensure_ascii=False)}。"
                "不要 Markdown，不要解释。\n"
                f"原问题：{query}\n已检索证据：{json.dumps(evidence_payload, ensure_ascii=False)}\n"
                f"候选：{json.dumps(candidate_payload, ensure_ascii=False)}\n输出示例：{{\"1\":0.93,\"2\":0.12}}"
            )
            output = await asyncio.to_thread(
                self.model.chat,
                "你只输出严格 JSON，数字代表候选对问题的直接证据价值，不能省略任何 id。",
                prompt,
                cache_material={"kind": "sag2_score", "attempt": attempt, "query": query, "ids": ids, "candidates": candidate_payload, "evidence": evidence_payload},
                max_new_tokens=300,
            )
            scores.update(_extract_json_object(output))
            batches.append({"candidate_count": len(remaining), "estimated_input_tokens": None, "request_attempts": 1, "http_attempts": 0, "failed_attempts": {}, "input_tokens": None, "output_tokens": None, "model": model_id})
            remaining = [item for item in remaining if str(item["id"]) not in scores]
            if not remaining:
                break
        if remaining:
            raise ValueError(f"SAG2 scorer omitted candidates: {[str(item['id']) for item in remaining]}")
        normalized: dict[str, float] = {}
        for item in candidates:
            key = str(item["id"])
            value = float(scores[key])
            if not 0 <= value <= 1:
                raise ValueError(f"SAG2 score out of range for {key}: {value}")
            normalized[key] = value
        scored = [{**item, "jev_score": normalized[str(item["id"])], "jev_model": model_id} for item in candidates]
        usage = {
            "requests": len(batches),
            "judgments": len(candidates),
            "input_tokens": None,
            "output_tokens": None,
            "batches": batches,
        }
        return scored, usage


async def _sag2_rerank(
    query: str,
    bm25_candidates: list[dict[str, Any]],
    *,
    candidate_k: int = 8,
    seed_k: int = 2,
    max_hops: int = 1,
    expansion_term_limit: int = 8,
) -> dict[str, Any]:
    base = {
        "algorithm": "SAG2", "version": _version("zleap-sag2"), "candidates": [], "trace": [],
        "jev_usage": {}, "elapsed_ms": 0.0, "error": None,
    }
    if not bm25_candidates:
        return {**base, "status": "skipped"}
    index_path = DATA_DIR / ".tmp_sag2" / f"index-{uuid.uuid4().hex}.sqlite3"
    index = None
    started = time.perf_counter()
    try:
        from zleap.sag2 import LancePassage, SQLiteIndex

        passages = [
            LancePassage(
                title=str(item["title"]),
                content=str(item["content"]),
                metadata={**item["metadata"], "bm25_rank": item.get("bm25_rank"), "bm25_score": item.get("bm25_score")},
                source_id=str(item["source_id"]),
            )
            for item in bm25_candidates
        ]
        digest = hashlib.sha256(
            json.dumps([(item["source_id"], item["title"], item["content"]) for item in bm25_candidates], ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()
        index = SQLiteIndex.create(index_path, passages, corpus_digest=digest, metadata={"module": "contract-recall-agent", "scope": "supplier_candidates"})
        raw = await index.search(
            query,
            scorer=LocalSAG2Scorer(),
            candidate_k=max(1, min(candidate_k, len(passages))),
            seed_k=max(1, min(seed_k, len(passages))),
            max_hops=max(0, min(max_hops, 2)),
            expansion_term_limit=max(1, expansion_term_limit),
        )
        by_source = {str(item["source_id"]): item for item in bm25_candidates}
        by_order = dict(enumerate(bm25_candidates, start=1))
        normalized = []
        for rank, candidate in enumerate(raw.get("candidates") or [], start=1):
            original = by_source.get(str(candidate.get("source_id") or ""))
            if original is None:
                with suppress(TypeError, ValueError):
                    original = by_order.get(int(candidate.get("id")))
            if original is not None:
                normalized.append({
                    **original,
                    "sag2_rank": rank,
                    "sag2_score": float(candidate.get("jev_score") or 0.0),
                    "fusion_score": candidate.get("fusion_score"),
                    "hop": candidate.get("hop"),
                    "jev_model": candidate.get("jev_model"),
                })
        return {
            **base,
            "status": "ok",
            "algorithm": raw.get("algorithm", "SAG2"),
            "candidates": normalized,
            "baseline": raw.get("baseline") or [],
            "trace": raw.get("trace") or [],
            "jev_usage": raw.get("jev_usage") or {},
            "elapsed_ms": raw.get("elapsed_ms", round((time.perf_counter() - started) * 1000, 2)),
        }
    except Exception as exc:
        return {**base, "status": "failed", "elapsed_ms": round((time.perf_counter() - started) * 1000, 2), "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if index is not None:
            with suppress(Exception):
                index.close()
        for suffix in ("", "-wal", "-shm", "-journal"):
            with suppress(OSError):
                Path(str(index_path) + suffix).unlink(missing_ok=True)


def _missing_evidence(overview: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "project_id": int(project["id"]),
            "status": project.get("status"),
            "missing_types": list(project.get("missing_types") or []),
            "missing_labels": [DOCUMENT_TYPE_LABELS.get(kind, kind) for kind in project.get("missing_types") or []],
            "document_count": len(project.get("documents") or []),
        }
        for project in overview.get("projects", [])
        if project.get("missing_types")
    ]


def _conflicts(overview: dict[str, Any]) -> list[dict[str, Any]]:
    conflicts = []
    for project in overview.get("projects", []):
        docs = project.get("documents") or []
        if len(docs) < 2:
            continue
        for field, tolerance in (("contract_number", 0.0), ("product_model", 0.0), ("amount", 0.01)):
            observed = [
                {"document_id": int(doc["id"]), "filename": doc.get("filename"), "value": doc.get(field)}
                for doc in docs if doc.get(field) not in (None, "")
            ]
            distinct: list[Any] = []
            for item in observed:
                value = item["value"]
                if not any(
                    abs(float(value) - float(existing)) <= tolerance
                    if isinstance(value, (int, float)) and isinstance(existing, (int, float))
                    else _normalize(value) == _normalize(existing)
                    for existing in distinct
                ):
                    distinct.append(value)
            if len(distinct) > 1:
                conflicts.append({"project_id": int(project["id"]), "field": field, "values": observed})
    return conflicts


def _citations(final_candidates: list[dict[str, Any]], docs_by_id: dict[int, dict[str, Any]], *, limit: int = 6) -> list[dict[str, Any]]:
    citations, seen = [], set()
    for candidate in final_candidates:
        document_id = int(candidate["document_id"])
        doc = docs_by_id.get(document_id)
        if document_id in seen or doc is None:
            continue
        seen.add(document_id)
        citations.append({
            "document_id": document_id,
            "project_id": candidate.get("project_id"),
            "filename": doc.get("filename"),
            "document_type": doc.get("document_type"),
            "rank": candidate.get("sag2_rank", candidate.get("bm25_rank")),
            "score": candidate.get("sag2_score", candidate.get("bm25_score")),
            "fields": [
                {"field": f.get("field_name"), "value": f.get("value"), "page": f.get("page"), "confidence": f.get("confidence"), "source_engine": f.get("source_engine")}
                for f in (doc.get("evidence") or [])[:10]
            ],
        })
        if len(citations) >= limit:
            break
    return citations


def _candidate_view(item: dict[str, Any], *, with_content: bool = False) -> dict[str, Any]:
    view = {"document_id": item["document_id"], "project_id": item["project_id"], "title": item["title"]}
    if with_content:
        view["content"] = _tail(item["content"], 900)
    for key in ("bm25_rank", "bm25_score", "sag2_rank", "sag2_score", "hop"):
        if item.get(key) is not None:
            view[key] = item.get(key)
    return view


async def _build_evidence_package_uncached(
    query: str,
    supplier_name: str,
    *,
    role: str,
    tenant_id: str,
    db_path: Path | str,
    use_sag2: bool,
    bm25_limit: int,
    sag2_limit: int,
    overview: dict[str, Any] | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    if overview is None:
        overview = await asyncio.to_thread(
            recall_service.search_supplier, supplier_name, role=role, tenant_id=tenant_id, db_path=db_path
        )
    if not overview.get("found"):
        return {
            "status": "not_found", "query": query, "supplier_name": supplier_name,
            "scope": {"tenant_id": tenant_id, "role": role, "supplier_isolated": True},
            "error": "supplier_not_found", "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        }
    canonical = str(overview["supplier"]["supplier_name"])
    passages = _build_passages(overview)
    filtered, filter_info = _structured_filter(query, passages)
    bm25 = _bm25_rank(query, filtered, limit=bm25_limit)
    sag2 = await _sag2_rerank(
        query, bm25, candidate_k=sag2_limit, seed_k=min(2, max(1, len(bm25))),
        max_hops=min(1, int(os.getenv("LINKCRUX_SAG2_MAX_HOPS", "1"))),
        expansion_term_limit=max(4, int(os.getenv("LINKCRUX_SAG2_EXPANSION_TERMS", "8"))),
    ) if use_sag2 else {
        "status": "disabled", "algorithm": "SAG2", "version": _version("zleap-sag2"),
        "candidates": [], "trace": [], "jev_usage": {}, "elapsed_ms": 0.0, "error": None,
    }
    final = sag2["candidates"] if sag2["status"] == "ok" and sag2["candidates"] else bm25
    stage = "SAG2" if final is sag2["candidates"] else "BM25_FALLBACK"
    docs_by_id = {int(doc["id"]): doc for project in overview.get("projects", []) for doc in project.get("documents", [])}
    citations = _citations(final, docs_by_id)
    top_score = final[0].get("sag2_score", final[0].get("bm25_score")) if final else None
    return {
        "status": "ok" if final else "no_candidates",
        "query": query,
        "supplier_name": canonical,
        "scope": {
            "tenant_id": tenant_id, "role": role, "supplier_isolated": True, "account_masked": True,
            "document_count": len(passages),
            "complete_project_count": int(overview.get("completed_cooperation_count") or 0),
            "incomplete_project_count": int(overview.get("incomplete_project_count") or 0),
        },
        "structured_filter": filter_info,
        "bm25": {
            "status": "ok" if bm25 else "empty", "candidate_count": len(bm25),
            "candidates": [_candidate_view(item, with_content=True) for item in bm25],
        },
        "sag2": {
            **{key: value for key, value in sag2.items() if key != "candidates"},
            "candidate_count": len(sag2["candidates"]),
            "candidates": [_candidate_view(item, with_content=True) for item in sag2["candidates"]],
        },
        "ranking_stage": stage,
        "final_candidates": [_candidate_view(item) for item in final],
        "citations": citations,
        "confidence": {
            "ranking_stage": stage, "top_score": top_score, "calibrated": stage == "SAG2",
            "note": "SAG2 score is a model judgment on the supplied candidates, not a legal guarantee.",
        },
        "conflicts": _conflicts(overview),
        "missing_evidence": _missing_evidence(overview),
        "versions": {
            "rank-bm25": _version("rank-bm25"), "zleap-sag2": _version("zleap-sag2"),
            "qwen3vl_model": get_agent_model().status().get("model_id"),
        },
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
    }


async def build_evidence_package(
    query: str,
    supplier_name: str,
    *,
    role: str = "agent",
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
    use_sag2: bool | None = None,
    bm25_limit: int = 8,
    sag2_limit: int = 8,
    overview: dict[str, Any] | None = None,
) -> dict[str, Any]:
    query = str(query or "").strip()
    supplier_name = str(supplier_name or "").strip()
    if not query:
        raise ValueError("query is required")
    if not supplier_name:
        raise ValueError("supplier_name is required")
    sag2_enabled = _bool_value(use_sag2, os.getenv("LINKCRUX_ENABLE_SAG2", "1").lower() not in {"0", "false", "no"})
    model = get_agent_model().status()
    key = (
        database_token(db_path), query.casefold(), recall_store.normalize_supplier_name(supplier_name),
        (role or "").lower(), tenant_id, sag2_enabled, bm25_limit, sag2_limit,
        os.getenv("LINKCRUX_SAG2_MAX_HOPS", "1"), os.getenv("LINKCRUX_SAG2_EXPANSION_TERMS", "8"),
        model.get("model_id"), model.get("model_path"), bool(model.get("load_4bit")),
    )
    cached = _EVIDENCE_CACHE.get(key)
    if cached is not None:
        return cached
    package = await _build_evidence_package_uncached(
        query, supplier_name, role=role, tenant_id=tenant_id, db_path=db_path,
        use_sag2=sag2_enabled, bm25_limit=bm25_limit, sag2_limit=sag2_limit, overview=overview,
    )
    if package.get("status") in {"ok", "no_candidates"} and (package.get("sag2") or {}).get("status") != "failed":
        _EVIDENCE_CACHE.put(key, package)
    return package


def clear_evidence_cache() -> None:
    _EVIDENCE_CACHE.clear()


def compact_for_prompt(package: dict[str, Any]) -> dict[str, Any]:
    if package.get("status") == "not_found":
        return {"status": "not_found", "supplier_name": package.get("supplier_name")}
    return {
        "status": package.get("status"), "query": package.get("query"), "supplier_name": package.get("supplier_name"),
        "ranking_stage": package.get("ranking_stage"), "top_candidates": package.get("final_candidates", [])[:5],
        "citations": package.get("citations", [])[:4], "conflicts": package.get("conflicts", []),
        "missing_evidence": package.get("missing_evidence", []),
    }


def retrieval_status() -> dict[str, Any]:
    return {
        "modules": ["sqlite_acl_filter", "bm25", "sag2", "evidence_package"],
        "bm25_available": True, "sag2_available": _version("zleap-sag2") is not None,
        "sag2_enabled": os.getenv("LINKCRUX_ENABLE_SAG2", "1").lower() not in {"0", "false", "no"},
        "versions": {"rank-bm25": _version("rank-bm25"), "zleap-sag2": _version("zleap-sag2")},
        "temporary_index_dir": str(DATA_DIR / ".tmp_sag2"),
        "supplier_isolated": True, "read_only": True,
    }


def build_evidence_package_sync_fallback(
    query: str, supplier_name: str, *, role: str = "finance", tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH, use_sag2: bool = False,
) -> dict[str, Any]:
    return asyncio.run(build_evidence_package(query, supplier_name, role=role, tenant_id=tenant_id, db_path=db_path, use_sag2=use_sag2))
