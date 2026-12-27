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
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from . import recall_service
from .config import DATA_DIR, DB_PATH, TENANT_ID
from .qwen3vl_agent_model import get_agent_model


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
    "什么", "哪些", "哪个", "是否", "有没有", "怎么", "多少", "一下", "这份", "这个",
}


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _normalize(value: Any) -> str:
    return unicodedata.normalize("NFKC", str(value or "")).casefold().strip()


def tokenize_text(value: str) -> list[str]:
    """Hybrid tokenizer: keeps chip/contract identifiers intact and indexes Chinese bigrams."""
    text = _normalize(value)
    tokens: list[str] = []
    tokens.extend(_LATIN_TOKEN.findall(text))
    for run in _CJK_RUN.findall(text):
        if len(run) <= 6 and run not in _STOPWORDS:
            tokens.append(run)
        tokens.extend(char for char in run if char not in _STOPWORDS)
        tokens.extend(run[index:index + 2] for index in range(max(0, len(run) - 1)))
    return [token for token in dict.fromkeys(tokens) if token and token not in _STOPWORDS]


def _tail(value: Any, limit: int) -> str:
    text = str(value or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _build_passages(overview: dict[str, Any]) -> list[dict[str, Any]]:
    supplier_name = str(overview["supplier"]["supplier_name"])
    passages: list[dict[str, Any]] = []
    seen: set[int] = set()
    for project in overview.get("projects", []):
        for doc in project.get("documents", []):
            document_id = int(doc["id"])
            if document_id in seen:
                continue
            seen.add(document_id)
            extracted = doc.get("extracted") if isinstance(doc.get("extracted"), dict) else {}
            document_type = str(doc.get("document_type") or "")
            label = DOCUMENT_TYPE_LABELS.get(document_type, document_type)
            buyer_name = extracted.get("buyer_name") or ""
            order_number = extracted.get("order_number") or ""
            invoice_number = extracted.get("invoice_number") or ""
            missing_labels = [
                DOCUMENT_TYPE_LABELS.get(kind, kind)
                for kind in (project.get("missing_types") or [])
            ]
            fields = [
                ("供应商", supplier_name),
                ("采购方", buyer_name),
                ("单据类型", label),
                ("文件名", doc.get("filename")),
                ("合同编号", doc.get("contract_number")),
                ("订单编号", order_number),
                ("发票号码", invoice_number),
                ("产品型号", doc.get("product_model")),
                ("数量", extracted.get("quantity")),
                ("单价", extracted.get("unit_price")),
                ("金额", doc.get("amount")),
                ("采购日期", doc.get("purchase_date")),
                ("付款日期", doc.get("payment_date")),
                ("付款方脱敏账户", doc.get("payer_account")),
                ("收款方脱敏账户", doc.get("payee_account")),
                ("回单编号", doc.get("receipt_key")),
                ("项目状态", "完整" if project.get("status") == "complete" else "材料不完整"),
                ("缺失材料", "、".join(missing_labels)),
            ]
            content = "\n".join(
                f"{key}：{value}" for key, value in fields if value not in (None, "")
            )
            if not content:
                content = f"文件名：{doc.get('filename') or document_id}"
            identity = (
                doc.get("contract_number")
                or order_number
                or invoice_number
                or doc.get("receipt_key")
                or doc.get("filename")
            )
            title = f"{label} · {supplier_name} · {identity}"
            passages.append(
                {
                    "source_id": str(document_id),
                    "document_id": document_id,
                    "project_id": int(project["id"]),
                    "title": title,
                    "content": content,
                    "metadata": {
                        "document_id": document_id,
                        "project_id": int(project["id"]),
                        "filename": doc.get("filename"),
                        "document_type": document_type,
                        "contract_number": doc.get("contract_number"),
                        "invoice_number": invoice_number,
                        "order_number": order_number,
                        "product_model": doc.get("product_model"),
                        "amount": doc.get("amount"),
                        "purchase_date": doc.get("purchase_date"),
                        "payment_date": doc.get("payment_date"),
                        "receipt_key": doc.get("receipt_key"),
                        "project_status": project.get("status"),
                        "missing_types": project.get("missing_types") or [],
                    },
                }
            )
    return passages


def _structured_filter(query: str, passages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    compact_query = re.sub(r"[\s：:，,。/_-]+", "", _normalize(query))
    identifier_hits: dict[str, list[str]] = {
        "contract_number": [],
        "invoice_number": [],
        "order_number": [],
        "receipt_key": [],
        "product_model": [],
    }
    for field in identifier_hits:
        values = {
            str(item["metadata"].get(field))
            for item in passages
            if item["metadata"].get(field)
        }
        for value in sorted(values, key=len, reverse=True):
            compact_value = re.sub(r"[\s：:，,。/_-]+", "", _normalize(value))
            if len(compact_value) >= 4 and compact_value in compact_query:
                identifier_hits[field].append(value)
    requested_types = []
    for keywords, document_type in (
        (("合同",), "contract"),
        (("采购订单", "订单"), "purchase_order"),
        (("增值税发票", "发票"), "invoice"),
        (("付款电子回单", "电子回单", "回单", "付款留底"), "payment_receipt"),
    ):
        if any(keyword in query for keyword in keywords):
            requested_types.append(document_type)

    active_identifier_hits = {key: values for key, values in identifier_hits.items() if values}
    if active_identifier_hits:
        filtered = []
        for passage in passages:
            meta = passage["metadata"]
            if any(str(meta.get(field)) in values for field, values in active_identifier_hits.items()):
                filtered.append(passage)
        mode = "exact_identifier"
    elif requested_types:
        filtered = [
            passage
            for passage in passages
            if passage["metadata"].get("document_type") in requested_types
        ]
        mode = "document_type"
    else:
        filtered = list(passages)
        mode = "supplier_scope"
    if not filtered:
        filtered = list(passages)
        mode = "supplier_scope_fallback"
    return filtered, {
        "mode": mode,
        "identifier_hits": active_identifier_hits,
        "document_types": requested_types,
        "input_count": len(passages),
        "filtered_count": len(filtered),
        "supplier_isolated": True,
    }


def _bm25_rank(query: str, passages: list[dict[str, Any]], *, limit: int = 8) -> list[dict[str, Any]]:
    if not passages:
        return []
    corpus = [tokenize_text(f"{item['title']}\n{item['content']}") for item in passages]
    query_tokens = tokenize_text(query)
    if not query_tokens:
        query_tokens = [_normalize(query)]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(query_tokens)
    ranked = sorted(
        zip(passages, scores),
        key=lambda pair: (-float(pair[1]), int(pair[0]["document_id"])),
    )[: max(1, limit)]
    result = []
    for rank, (passage, score) in enumerate(ranked, start=1):
        result.append(
            {
                **passage,
                "bm25_score": round(float(score), 6),
                "bm25_rank": rank,
            }
        )
    return result


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*", "", (text or "").strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    for match in re.finditer(r"\{", cleaned):
        depth = 0
        in_string = False
        escaped = False
        for index in range(match.start(), len(cleaned)):
            char = cleaned[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(cleaned[match.start():index + 1])
                        if isinstance(value, dict):
                            return value
                    except json.JSONDecodeError:
                        break
    raise ValueError("SAG2 scorer output did not contain a JSON object")


class LocalSAG2Scorer:
    """SAG2 scorer adapter backed by the single local Qwen3-VL model."""

    def __init__(self) -> None:
        self.model = get_agent_model()
        self._calls = 0

    async def score(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        evidence: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        self._calls += 1
        model_id = str(self.model.status().get("model_id") or "local-model")
        candidate_payload = [
            {
                "id": str(item["id"]),
                "title": _tail(item.get("title"), 160),
                "passage": _tail(item.get("content"), 900),
            }
            for item in candidates
        ]
        evidence_payload = [
            {"title": _tail(item.get("title"), 140), "score": item.get("previous_jev_score")}
            for item in evidence[:6]
        ]
        prompt = (
            "你是 SAG2 有限候选重排器。判断每个候选是否直接提供回答原问题所需的事实证据。"
            "只输出一个合法 JSON 对象，key 必须是候选 id 的字符串，value 必须是 0 到 1 的数字。"
            "不要 Markdown，不要解释，不要遗漏候选。\n"
            f"原问题：{query}\n"
            f"已检索证据：{json.dumps(evidence_payload, ensure_ascii=False)}\n"
            f"候选：{json.dumps(candidate_payload, ensure_ascii=False)}\n"
            "输出示例：{\"1\":0.93,\"2\":0.12}"
        )
        try:
            output = await asyncio.to_thread(
                self.model.chat,
                "你只输出严格 JSON，数字代表候选对问题的直接证据价值。",
                prompt,
                cache_material={
                    "kind": "sag2_score",
                    "query": query,
                    "candidates": candidate_payload,
                    "evidence": evidence_payload,
                },
                max_new_tokens=260,
            )
            scores = _extract_json_object(output)
            normalized_scores: dict[str, float] = {}
            missing = []
            for item in candidates:
                key = str(item["id"])
                raw_value = scores.get(key)
                if raw_value is None:
                    missing.append(key)
                    continue
                value = float(raw_value)
                if value < 0 or value > 1:
                    raise ValueError(f"SAG2 score out of range for {key}: {value}")
                normalized_scores[key] = value
            if missing:
                raise ValueError(f"SAG2 scorer omitted candidates: {missing}")
        except Exception:
            self._calls -= 1
            raise

        scored = []
        for item in candidates:
            scored.append(
                {
                    **item,
                    "jev_score": normalized_scores[str(item["id"])],
                    "jev_model": model_id,
                }
            )
        usage = {
            "requests": 1,
            "judgments": len(candidates),
            "input_tokens": None,
            "output_tokens": None,
            "batches": [
                {
                    "candidate_count": len(candidates),
                    "estimated_input_tokens": None,
                    "request_attempts": 1,
                    "http_attempts": 0,
                    "failed_attempts": {},
                    "input_tokens": None,
                    "output_tokens": None,
                    "model": model_id,
                }
            ],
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
    if not bm25_candidates:
        return {
            "status": "skipped",
            "algorithm": "SAG2",
            "version": _version("zleap-sag2"),
            "candidates": [],
            "trace": [],
            "elapsed_ms": 0.0,
            "error": None,
        }
    index_path = DATA_DIR / ".tmp_sag2" / f"index-{uuid.uuid4().hex}.sqlite3"
    index = None
    started = time.perf_counter()
    try:
        from zleap.sag2 import LancePassage, SQLiteIndex

        passage_rows = []
        for index_number, item in enumerate(bm25_candidates, start=1):
            passage_rows.append((index_number, item))
        passage_objects = [
            LancePassage(
                title=str(item["title"]),
                content=str(item["content"]),
                metadata={
                    **item["metadata"],
                    "bm25_rank": item.get("bm25_rank"),
                    "bm25_score": item.get("bm25_score"),
                },
                source_id=str(item["source_id"]),
            )
            for _, item in passage_rows
        ]
        digest_source = json.dumps(
            [(item["source_id"], item["title"], item["content"]) for _, item in passage_rows],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()
        index = SQLiteIndex.create(
            index_path,
            passage_objects,
            corpus_digest=digest,
            metadata={"module": "contract-recall-agent", "scope": "supplier_candidates"},
        )
        scorer = LocalSAG2Scorer()
        raw_result = await index.search(
            query,
            scorer=scorer,
            candidate_k=max(1, min(candidate_k, len(passage_objects))),
            seed_k=max(1, min(seed_k, len(passage_objects))),
            max_hops=max(0, min(max_hops, 2)),
            expansion_term_limit=max(1, expansion_term_limit),
        )
        by_order = {position: item for position, item in enumerate(bm25_candidates, start=1)}
        by_source = {str(item["source_id"]): item for item in bm25_candidates}
        normalized = []
        for rank, candidate in enumerate(raw_result.get("candidates") or [], start=1):
            source_id = str(candidate.get("source_id") or "")
            original = by_source.get(source_id)
            if original is None:
                try:
                    original = by_order.get(int(candidate.get("id")))
                except (TypeError, ValueError):
                    original = None
            if original is None:
                continue
            normalized.append(
                {
                    **original,
                    "sag2_rank": rank,
                    "sag2_score": float(candidate.get("jev_score") or 0.0),
                    "fusion_score": candidate.get("fusion_score"),
                    "hop": candidate.get("hop"),
                    "jev_model": candidate.get("jev_model"),
                }
            )
        return {
            "status": "ok",
            "algorithm": raw_result.get("algorithm", "SAG2"),
            "version": _version("zleap-sag2"),
            "candidates": normalized,
            "baseline": raw_result.get("baseline") or [],
            "trace": raw_result.get("trace") or [],
            "jev_usage": raw_result.get("jev_usage") or {},
            "elapsed_ms": raw_result.get("elapsed_ms", round((time.perf_counter() - started) * 1000, 2)),
            "error": None,
        }
    except Exception as exc:
        return {
            "status": "failed",
            "algorithm": "SAG2",
            "version": _version("zleap-sag2"),
            "candidates": [],
            "trace": [],
            "jev_usage": {},
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if index is not None:
            try:
                index.close()
            except Exception:
                pass
        for suffix in ("", "-wal", "-shm", "-journal"):
            target = Path(str(index_path) + suffix)
            try:
                if target.exists():
                    target.unlink()
            except OSError:
                pass


def _missing_evidence(overview: dict[str, Any]) -> list[dict[str, Any]]:
    missing: list[dict[str, Any]] = []
    for project in overview.get("projects", []):
        kinds = list(project.get("missing_types") or [])
        if not kinds:
            continue
        missing.append(
            {
                "project_id": int(project["id"]),
                "status": project.get("status"),
                "missing_types": kinds,
                "missing_labels": [DOCUMENT_TYPE_LABELS.get(kind, kind) for kind in kinds],
                "document_count": len(project.get("documents") or []),
            }
        )
    return missing


def _conflicts(overview: dict[str, Any]) -> list[dict[str, Any]]:
    conflicts: list[dict[str, Any]] = []
    for project in overview.get("projects", []):
        docs = project.get("documents") or []
        if len(docs) < 2:
            continue
        for field, tolerance in (("contract_number", 0), ("product_model", 0), ("amount", 0.01)):
            observed = []
            for doc in docs:
                value = doc.get(field)
                if value in (None, ""):
                    continue
                observed.append(
                    {
                        "document_id": int(doc["id"]),
                        "filename": doc.get("filename"),
                        "value": value,
                    }
                )
            distinct: list[Any] = []
            for item in observed:
                value = item["value"]
                duplicate = False
                for existing in distinct:
                    if isinstance(value, (int, float)) and isinstance(existing, (int, float)):
                        duplicate = abs(float(value) - float(existing)) <= tolerance
                    else:
                        duplicate = _normalize(value) == _normalize(existing)
                    if duplicate:
                        break
                if not duplicate:
                    distinct.append(value)
            if len(distinct) > 1:
                conflicts.append(
                    {
                        "project_id": int(project["id"]),
                        "field": field,
                        "values": observed,
                    }
                )
    return conflicts


def _citations(
    final_candidates: list[dict[str, Any]],
    docs_by_id: dict[int, dict[str, Any]],
    *,
    limit: int = 6,
) -> list[dict[str, Any]]:
    citations = []
    seen: set[int] = set()
    for candidate in final_candidates:
        document_id = int(candidate["document_id"])
        if document_id in seen:
            continue
        seen.add(document_id)
        doc = docs_by_id.get(document_id)
        if doc is None:
            continue
        evidence_fields = []
        for field in (doc.get("evidence") or [])[:10]:
            evidence_fields.append(
                {
                    "field": field.get("field_name"),
                    "value": field.get("value"),
                    "page": field.get("page"),
                    "confidence": field.get("confidence"),
                    "source_engine": field.get("source_engine"),
                }
            )
        citations.append(
            {
                "document_id": document_id,
                "project_id": candidate.get("project_id"),
                "filename": doc.get("filename"),
                "document_type": doc.get("document_type"),
                "rank": candidate.get("sag2_rank", candidate.get("bm25_rank")),
                "score": candidate.get("sag2_score", candidate.get("bm25_score")),
                "fields": evidence_fields,
            }
        )
        if len(citations) >= limit:
            break
    return citations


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
) -> dict[str, Any]:
    """Supplier-scoped SQLite ACL filter -> BM25 -> SAG2 -> evidence package."""
    started = time.perf_counter()
    normalized_query = str(query or "").strip()
    normalized_supplier = str(supplier_name or "").strip()
    if not normalized_query:
        raise ValueError("query is required")
    if not normalized_supplier:
        raise ValueError("supplier_name is required")
    if use_sag2 is None:
        use_sag2 = os.getenv("LINKCRUX_ENABLE_SAG2", "1").lower() not in {"0", "false", "no"}
    overview = await asyncio.to_thread(
        recall_service.search_supplier,
        normalized_supplier,
        role=role,
        tenant_id=tenant_id,
        db_path=db_path,
    )
    if not overview.get("found"):
        return {
            "status": "not_found",
            "query": normalized_query,
            "supplier_name": normalized_supplier,
            "scope": {"tenant_id": tenant_id, "role": role, "supplier_isolated": True},
            "error": "supplier_not_found",
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        }
    canonical_supplier = str(overview["supplier"]["supplier_name"])
    passages = _build_passages(overview)
    filtered_passages, filter_info = _structured_filter(normalized_query, passages)
    bm25_candidates = _bm25_rank(normalized_query, filtered_passages, limit=bm25_limit)
    if use_sag2:
        sag2_result = await _sag2_rerank(
            normalized_query,
            bm25_candidates,
            candidate_k=sag2_limit,
            seed_k=min(2, max(1, len(bm25_candidates))),
            max_hops=min(1, int(os.getenv("LINKCRUX_SAG2_MAX_HOPS", "1"))),
            expansion_term_limit=max(4, int(os.getenv("LINKCRUX_SAG2_EXPANSION_TERMS", "8"))),
        )
    else:
        sag2_result = {
            "status": "disabled",
            "algorithm": "SAG2",
            "version": _version("zleap-sag2"),
            "candidates": [],
            "trace": [],
            "elapsed_ms": 0.0,
            "error": None,
        }
    if sag2_result["status"] == "ok" and sag2_result["candidates"]:
        final_candidates = sag2_result["candidates"]
        ranking_stage = "SAG2"
    else:
        final_candidates = bm25_candidates
        ranking_stage = "BM25_FALLBACK"
    docs_by_id: dict[int, dict[str, Any]] = {}
    for project in overview.get("projects", []):
        for doc in project.get("documents", []):
            docs_by_id[int(doc["id"])] = doc
    citations = _citations(final_candidates, docs_by_id)
    conflicts = _conflicts(overview)
    missing = _missing_evidence(overview)
    top_candidate = final_candidates[0] if final_candidates else None
    top_score = None
    if top_candidate is not None:
        top_score = top_candidate.get("sag2_score", top_candidate.get("bm25_score"))
    package = {
        "status": "ok" if final_candidates else "no_candidates",
        "query": normalized_query,
        "supplier_name": canonical_supplier,
        "scope": {
            "tenant_id": tenant_id,
            "role": role,
            "supplier_isolated": True,
            "account_masked": True,
            "document_count": len(passages),
            "complete_project_count": int(overview.get("completed_cooperation_count") or 0),
            "incomplete_project_count": int(overview.get("incomplete_project_count") or 0),
        },
        "structured_filter": filter_info,
        "bm25": {
            "status": "ok" if bm25_candidates else "empty",
            "candidate_count": len(bm25_candidates),
            "candidates": [
                {
                    "document_id": item["document_id"],
                    "project_id": item["project_id"],
                    "title": item["title"],
                    "content": _tail(item["content"], 900),
                    "bm25_rank": item["bm25_rank"],
                    "bm25_score": item["bm25_score"],
                }
                for item in bm25_candidates
            ],
        },
        "sag2": {
            **sag2_result,
            "candidate_count": len(sag2_result.get("candidates") or []),
            "candidates": [
                {
                    "document_id": item["document_id"],
                    "project_id": item["project_id"],
                    "title": item["title"],
                    "content": _tail(item["content"], 900),
                    "sag2_rank": item.get("sag2_rank"),
                    "sag2_score": item.get("sag2_score"),
                    "hop": item.get("hop"),
                    "bm25_rank": item.get("bm25_rank"),
                    "bm25_score": item.get("bm25_score"),
                }
                for item in (sag2_result.get("candidates") or [])
            ],
        },
        "ranking_stage": ranking_stage,
        "final_candidates": [
            {
                "document_id": item["document_id"],
                "project_id": item["project_id"],
                "title": item["title"],
                "sag2_rank": item.get("sag2_rank"),
                "sag2_score": item.get("sag2_score"),
                "bm25_rank": item.get("bm25_rank"),
                "bm25_score": item.get("bm25_score"),
            }
            for item in final_candidates
        ],
        "citations": citations,
        "confidence": {
            "ranking_stage": ranking_stage,
            "top_score": top_score,
            "calibrated": ranking_stage == "SAG2",
            "note": "SAG2 score is a model judgment on the supplied candidates, not a legal guarantee.",
        },
        "conflicts": conflicts,
        "missing_evidence": missing,
        "versions": {
            "rank-bm25": _version("rank-bm25"),
            "zleap-sag2": _version("zleap-sag2"),
            "qwen3vl_model": get_agent_model().status().get("model_id"),
        },
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
    }
    return package


def compact_for_prompt(package: dict[str, Any]) -> dict[str, Any]:
    """Return only the evidence needed by the main answer model."""
    if package.get("status") == "not_found":
        return {"status": "not_found", "supplier_name": package.get("supplier_name")}
    return {
        "status": package.get("status"),
        "query": package.get("query"),
        "supplier_name": package.get("supplier_name"),
        "ranking_stage": package.get("ranking_stage"),
        "top_candidates": package.get("final_candidates", [])[:5],
        "citations": package.get("citations", [])[:4],
        "conflicts": package.get("conflicts", []),
        "missing_evidence": package.get("missing_evidence", []),
    }


def retrieval_status() -> dict[str, Any]:
    return {
        "modules": ["sqlite_acl_filter", "bm25", "sag2", "evidence_package"],
        "bm25_available": True,
        "sag2_available": _version("zleap-sag2") is not None,
        "sag2_enabled": os.getenv("LINKCRUX_ENABLE_SAG2", "1").lower() not in {"0", "false", "no"},
        "versions": {
            "rank-bm25": _version("rank-bm25"),
            "zleap-sag2": _version("zleap-sag2"),
        },
        "temporary_index_dir": str(DATA_DIR / ".tmp_sag2"),
        "supplier_isolated": True,
        "read_only": True,
    }


def build_evidence_package_sync_fallback(
    query: str,
    supplier_name: str,
    *,
    role: str = "finance",
    tenant_id: str = TENANT_ID,
    db_path: Path | str = DB_PATH,
    use_sag2: bool = False,
) -> dict[str, Any]:
    """Synchronous adapter used by the stdio MCP process; SAG2 stays disabled."""
    return asyncio.run(
        build_evidence_package(
            query,
            supplier_name,
            role=role,
            tenant_id=tenant_id,
            db_path=db_path,
            use_sag2=use_sag2,
        )
    )
