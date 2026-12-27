from __future__ import annotations

import json
import os
import re
import shutil
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any

import pymupdf

from .qwen3vl_agent_model import get_agent_model


EXTRACTION_ENGINE = "qwen3-vl-4b-instruct"
DOCUMENT_TYPES = {"contract", "purchase_order", "invoice", "payment_receipt"}

SYSTEM_PROMPT = """你是严格的制造业采购合同、采购订单、增值税发票和付款电子回单字段抽取器。
只根据图片中可见的文字和表格抽取字段。只输出一个合法 JSON 对象，不要 Markdown，不要代码块，不要解释。
看不清、没有出现的字段填 null，禁止猜测。"""

USER_PROMPT = """请识别这几页图片属于哪一种单据，并抽取下列字段：

document_type: contract | purchase_order | invoice | payment_receipt 四选一。
supplier_name: 卖方/供应商公司的完整名称。
buyer_name: 买方/采购方公司的完整名称。
contract_number: 合同编号。发票和订单也填它所引用的合同编号；如果图片没有引用合同编号则填 null。
invoice_number: 发票号码，只有发票填写，其他单据填 null。
order_number: 采购订单编号，只有订单填写，其他单据填 null。
product_model: 产品型号或物料型号。
quantity: 数量，纯数字，不要单位。
unit_price: 单价，纯数字，不要货币符号。
amount: 总金额/价税合计，纯数字，不要货币符号。
purchase_date: 合同签订日、订单日期或发票开票日期，格式 YYYY-MM-DD。
payment_date: 付款日期，格式 YYYY-MM-DD，没有则 null。
付款电子回单上的“交易日期”必须填入 payment_date；其他单据没有付款日期填 null。
payer_account: 付款账户，没有则 null。
payee_account: 收款账户，没有则 null。
receipt_key: 付款回单编号/银行流水号，没有则 null。

严格输出这个 JSON 结构：
{"document_type":"invoice","supplier_name":"...","buyer_name":"...","contract_number":"...","invoice_number":"...","order_number":null,"product_model":"...","quantity":1,"unit_price":1.0,"amount":1.0,"purchase_date":"2026-01-01","payment_date":null,"payer_account":null,"payee_account":null,"receipt_key":null}"""


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for start in [match.start() for match in re.finditer(r"\{", cleaned)]:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(cleaned)):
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
                        parsed = json.loads(cleaned[start:index + 1])
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break
    raise ValueError("model output did not contain a valid JSON object")


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    text = unicodedata.normalize("NFKC", str(value)).strip().strip("：:，,。")
    text = re.sub(
        r"^(供应商|卖方|销售方|收款方|买方|购买方|采购方|付款方|合同编号|订单编号|发票号码|产品型号)\s*[:：]\s*",
        "",
        text,
    )
    text = re.sub(r"\s+", "", text) if text and not any(ch.isascii() and ch.isalnum() for ch in text) else text
    return text or None


def _normalize_document_type(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    mapping = {
        "contract": "contract",
        "采购合同": "contract",
        "合同": "contract",
        "purchase_order": "purchase_order",
        "采购订单": "purchase_order",
        "订单": "purchase_order",
        "invoice": "invoice",
        "增值税发票": "invoice",
        "增值税专用发票": "invoice",
        "电子发票": "invoice",
        "发票": "invoice",
        "payment_receipt": "payment_receipt",
        "付款电子回单": "payment_receipt",
        "电子回单": "payment_receipt",
        "付款回单": "payment_receipt",
        "银行回单": "payment_receipt",
    }
    return mapping.get(text)


def _normalize_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = unicodedata.normalize("NFKC", str(value)).strip().replace(",", "").replace("，", "")
    text = re.sub(r"[¥￥$元人民币CNYRMB\s]", "", text, flags=re.IGNORECASE)
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def _normalize_date(value: Any) -> str | None:
    if value is None or value == "":
        return None
    text = unicodedata.normalize("NFKC", str(value)).strip()
    match = re.search(r"(\d{4})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})", text)
    if not match:
        return None
    try:
        return date(int(match.group(1)), int(match.group(2)), int(match.group(3))).isoformat()
    except ValueError:
        return None


def _evidence(field_name: str, value: Any, *, page: int = 1, confidence: float = 0.95) -> dict[str, Any] | None:
    if value is None or value == "":
        return None
    return {
        "field_name": field_name,
        "value": str(value),
        "page": page,
        "bbox": {},
        "confidence": confidence,
        "source_engine": EXTRACTION_ENGINE,
    }


def normalize_extraction(raw: dict[str, Any], *, attempts: int = 1) -> dict[str, Any]:
    document_type = _normalize_document_type(raw.get("document_type"))
    supplier_name = _clean_text(raw.get("supplier_name"))
    if document_type not in DOCUMENT_TYPES:
        raise ValueError(f"invalid document_type: {raw.get('document_type')!r}")
    if not supplier_name:
        raise ValueError("supplier_name is missing")
    amount = _normalize_number(raw.get("amount"))
    if amount is None:
        raise ValueError("amount is missing")
    quantity = _normalize_number(raw.get("quantity"))
    unit_price = _normalize_number(raw.get("unit_price"))
    if quantity is not None and quantity.is_integer():
        quantity = int(quantity)
    buyer_name = _clean_text(raw.get("buyer_name"))
    contract_number = _clean_text(raw.get("contract_number"))
    invoice_number = _clean_text(raw.get("invoice_number"))
    order_number = _clean_text(raw.get("order_number"))
    product_model = _clean_text(raw.get("product_model"))
    purchase_date = _normalize_date(raw.get("purchase_date"))
    payment_date = _normalize_date(raw.get("payment_date"))
    payer_account = _clean_text(raw.get("payer_account"))
    payee_account = _clean_text(raw.get("payee_account"))
    receipt_key = _clean_text(raw.get("receipt_key"))
    contract_number = re.sub(r"\s+", "", contract_number) if contract_number else contract_number
    invoice_number = re.sub(r"\s+", "", invoice_number) if invoice_number else invoice_number
    receipt_key = re.sub(r"\s+", "", receipt_key) if receipt_key else receipt_key
    if order_number:
        order_number = re.sub(r"\s+", "", order_number)
        order_number = re.sub(r"^P0(?=[-/])", "PO", order_number, flags=re.IGNORECASE)
    if product_model:
        product_model = re.sub(r"\s+", "", str(product_model))
    if payer_account:
        payer_account = re.sub(r"\s+", "", str(payer_account))
    if payee_account:
        payee_account = re.sub(r"\s+", "", str(payee_account))
    if document_type == "payment_receipt":
        if payment_date is None and purchase_date is not None:
            payment_date = purchase_date
        purchase_date = None
        quantity = None
        unit_price = None

    fields: list[dict[str, Any]] = []
    values = {
        "supplier_name": supplier_name,
        "buyer_name": buyer_name,
        "contract_number": contract_number,
        "invoice_number": invoice_number,
        "order_number": order_number,
        "product_model": product_model,
        "quantity": quantity,
        "unit_price": unit_price,
        "amount": amount,
        "purchase_date": purchase_date,
        "payment_date": payment_date,
        "payer_account": payer_account,
        "payee_account": payee_account,
        "receipt_key": receipt_key,
    }
    for field_name, value in values.items():
        if value is not None:
            item = _evidence(field_name, value)
            if item:
                fields.append(item)

    return {
        "document_type": document_type,
        "supplier_name": supplier_name,
        "buyer_name": buyer_name,
        "contract_number": contract_number,
        "invoice_number": invoice_number,
        "order_number": order_number,
        "product_model": product_model,
        "quantity": quantity,
        "unit_price": unit_price,
        "amount": amount,
        "purchase_date": purchase_date,
        "payment_date": payment_date,
        "payer_account": payer_account,
        "payee_account": payee_account,
        "receipt_key": receipt_key,
        "fields": fields,
        "raw": raw,
        "extraction_engine": EXTRACTION_ENGINE,
        "extraction_attempts": attempts,
        "quality": {"valid": True, "issues": [], "fallback_used": False},
    }


def validate_extraction(extraction: dict[str, Any]) -> list[str]:
    """Run deterministic post-extraction checks before allowing SQLite ingestion."""
    issues: list[str] = []
    document_type = extraction.get("document_type")
    supplier = str(extraction.get("supplier_name") or "").strip()
    amount = extraction.get("amount")
    if document_type not in DOCUMENT_TYPES:
        issues.append("document_type_invalid")
    if len(supplier) < 2:
        issues.append("supplier_name_missing")
    if amount is None or float(amount) <= 0:
        issues.append("amount_missing_or_nonpositive")
    quantity = extraction.get("quantity")
    unit_price = extraction.get("unit_price")
    if amount is not None and quantity is not None and unit_price is not None:
        expected = float(quantity) * float(unit_price)
        if abs(expected - float(amount)) > max(0.05, abs(float(amount)) * 0.015):
            issues.append(
                f"amount_conflict:quantity*unit_price={expected:.2f},amount={float(amount):.2f}"
            )
    if document_type == "contract" and not extraction.get("contract_number"):
        issues.append("contract_number_missing")
    if document_type == "purchase_order" and not (
        extraction.get("contract_number") or extraction.get("order_number")
    ):
        issues.append("order_or_contract_number_missing")
    if document_type == "invoice" and not (
        extraction.get("invoice_number") or extraction.get("contract_number")
    ):
        issues.append("invoice_and_contract_number_missing")
    if document_type == "payment_receipt" and not extraction.get("receipt_key"):
        issues.append("receipt_key_missing")
    return issues


def render_pdf_pages(pdf_path: Path | str, *, dpi: int = 120, max_pages: int = 2, output_dir: Path | None = None) -> list[Path]:
    source = Path(pdf_path)
    target_dir = output_dir or (source.parent / "_pages")
    target_dir.mkdir(parents=True, exist_ok=True)
    images: list[Path] = []
    with pymupdf.open(source) as document:
        for page_index in range(min(len(document), max_pages)):
            page = document[page_index]
            pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
            image_path = target_dir / f"page-{page_index + 1}.png"
            pixmap.save(str(image_path))
            images.append(image_path)
    if not images:
        raise ValueError(f"PDF has no pages: {source}")
    return images


def _ocr_lines(images: list[Path]) -> tuple[list[str], dict[str, list[dict[str, Any]]], float]:
    """Run RapidOCR on local D-drive page images and return readable lines with boxes."""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception as exc:  # pragma: no cover - environment specific
        raise RuntimeError(f"RapidOCR unavailable: {type(exc).__name__}: {exc}") from exc

    engine = RapidOCR()
    page_lines: dict[str, list[dict[str, Any]]] = {}
    all_lines: list[str] = []
    confidences: list[float] = []
    for page_number, image_path in enumerate(images, start=1):
        result, _ = engine(str(image_path))
        parsed: list[dict[str, Any]] = []
        for item in result or []:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            box, text, confidence = item[0], str(item[1]).strip(), item[2]
            if not text:
                continue
            try:
                points = [[float(point[0]), float(point[1])] for point in box]
            except Exception:
                points = [[0.0, float(len(parsed) * 20)], [0.0, float(len(parsed) * 20 + 10)]]
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]
            entry = {
                "text": text,
                "confidence": float(confidence),
                "x": min(xs),
                "y": sum(ys) / len(ys),
                "page": page_number,
            }
            parsed.append(entry)
            all_lines.append(text)
            confidences.append(entry["confidence"])
        parsed.sort(key=lambda item: (round(item["y"] / 8), item["x"]))
        page_lines[str(page_number)] = parsed
    average = sum(confidences) / len(confidences) if confidences else 0.0
    return all_lines, page_lines, average


def _right_value(page_lines: list[dict[str, Any]], label_entry: dict[str, Any]) -> str | None:
    candidates = []
    for item in page_lines:
        if item is label_entry:
            continue
        if item["page"] != label_entry["page"]:
            continue
        if abs(item["y"] - label_entry["y"]) > 14:
            continue
        if item["x"] <= label_entry["x"] + 10:
            continue
        candidates.append(item)
    if not candidates:
        return None
    ordered = sorted(candidates, key=lambda item: item["x"])
    return "".join(str(item["text"]).strip() for item in ordered).strip() or None


def _parse_invoice_table(page_lines: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    result: dict[str, str] = {}
    targets = {"规格型号": "product_model", "数量": "quantity", "单价": "unit_price", "金额": "amount"}
    for entries in page_lines.values():
        header_candidates = []
        for entry in entries:
            compact = unicodedata.normalize("NFKC", entry["text"]).replace(" ", "")
            if compact in targets:
                header_candidates.append((compact, entry))
        if len(header_candidates) < 3:
            continue
        header_candidates.sort(key=lambda item: item[1]["y"])
        header_y = header_candidates[0][1]["y"]
        header_map: dict[str, dict[str, Any]] = {}
        for label, entry in header_candidates:
            if abs(entry["y"] - header_y) <= 14:
                header_map[label] = entry
        if "规格型号" not in header_map or "数量" not in header_map or "金额" not in header_map:
            continue
        data_entries = [
            entry for entry in entries
            if header_y + 18 <= entry["y"] <= header_y + 140
        ]
        if not data_entries:
            continue
        data_y = min(data_entries, key=lambda entry: entry["y"])["y"]
        row_entries = [entry for entry in data_entries if abs(entry["y"] - data_y) <= 14]
        for label, header_entry in header_map.items():
            candidates = [
                entry for entry in row_entries
                if abs(entry["x"] - header_entry["x"]) <= 55
            ]
            if candidates:
                value = min(candidates, key=lambda entry: abs(entry["x"] - header_entry["x"]))["text"].strip()
                result[targets[label]] = value
        if result:
            break
    return result


def parse_ocr_extraction(lines: list[str], page_lines: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Deterministically parse the simple two-column forms used for local validation."""
    raw: dict[str, Any] = {}
    joined = "\n".join(lines)
    if "付款电子回单" in joined or "电子回单" in joined:
        raw["document_type"] = "payment_receipt"
    elif "增值税" in joined and "发票" in joined:
        raw["document_type"] = "invoice"
    elif "采购订单" in joined:
        raw["document_type"] = "purchase_order"
    elif "采购合同" in joined or "合同" in joined:
        raw["document_type"] = "contract"

    label_fields = {
        "合同编号": "contract_number",
        "关联合同编号": "contract_number",
        "订单编号": "order_number",
        "发票号码": "invoice_number",
        "采购方": "buyer_name",
        "购买方": "buyer_name",
        "付款方": "buyer_name",
        "供应方": "supplier_name",
        "供应商": "supplier_name",
        "销售方": "supplier_name",
        "卖方": "supplier_name",
        "收款方": "supplier_name",
        "签订日期": "purchase_date",
        "订购日期": "purchase_date",
        "开票日期": "purchase_date",
        "交易日期": "payment_date",
        "产品型号": "product_model",
        "规格型号": "product_model",
        "数量": "quantity",
        "单价": "unit_price",
        "单价（含税）": "unit_price",
        "合同总金额（含税）": "amount",
        "订单金额": "amount",
        "价税合计（小写）": "amount",
        "价税合计": "amount",
        "交易金额": "amount",
        "金额": "amount",
        "付款账号": "payer_account",
        "收款账号": "payee_account",
        "收款账户": "payee_account",
        "回单编号": "receipt_key",
    }

    def set_field(field: str, value: str | None) -> None:
        if value is None or raw.get(field):
            return
        cleaned = value.strip().strip("：:，,。")
        if cleaned:
            raw[field] = cleaned

    ordered_labels = sorted(label_fields.items(), key=lambda item: len(item[0]), reverse=True)
    table_header_labels = {"项目名称", "规格型号", "数量", "单价", "金额"}
    for page_number, entries in page_lines.items():
        for entry in entries:
            text = unicodedata.normalize("NFKC", entry["text"]).strip()
            compact = text.replace(" ", "")
            same_row_headers = [
                item for item in entries
                if abs(item["y"] - entry["y"]) <= 14
                and unicodedata.normalize("NFKC", item["text"]).replace(" ", "") in table_header_labels
            ]
            if compact in table_header_labels and len(same_row_headers) >= 2:
                continue
            for label, field in ordered_labels:
                normalized_label = unicodedata.normalize("NFKC", label).replace(" ", "")
                if not compact.startswith(normalized_label):
                    continue
                suffix = compact[len(normalized_label):].lstrip("：:")
                if suffix and not re.fullmatch(r"[（(][^）)]*[）)]", suffix):
                    set_field(field, suffix)
                else:
                    right = _right_value(entries, entry)
                    if right:
                        set_field(field, right)
                break
            if "价税合计" in compact and ("¥" in compact or "￥" in compact):
                match = re.search(r"[¥￥]\s*([\d,]+(?:\.\d+)?)", compact)
                if match:
                    set_field("amount", match.group(1))

    invoice_table = _parse_invoice_table(page_lines)
    if invoice_table:
        for field in ("product_model", "quantity", "unit_price", "amount"):
            if invoice_table.get(field):
                raw[field] = invoice_table[field]
    small_total = re.search(
        r"价税合计\s*[（(]\s*小写\s*[）)][^¥￥\d]*[¥￥]?\s*([\d,]+(?:\.\d+)?)",
        unicodedata.normalize("NFKC", joined),
    )
    if small_total:
        raw["amount"] = small_total.group(1)

    # OCR sometimes splits a number into multiple boxes (e.g. "60(0PCS").
    if isinstance(raw.get("quantity"), str):
        qty_text = unicodedata.normalize("NFKC", raw["quantity"])
        qty_text = re.split(r"(?i)PCS|个|件|套|只|台", qty_text)[0]
        qty_text = re.sub(r"[^\d.]", "", qty_text)
        if qty_text:
            raw["quantity"] = qty_text
    if isinstance(raw.get("product_model"), str):
        raw["product_model"] = unicodedata.normalize("NFKC", raw["product_model"]).replace(" ", "")

    # If OCR loses a decimal point on unit price, derive it deterministically from amount / quantity.
    amount_value = _normalize_number(raw.get("amount"))
    quantity_value = _normalize_number(raw.get("quantity"))
    unit_value = _normalize_number(raw.get("unit_price"))
    if amount_value and quantity_value and quantity_value != 0:
        expected = amount_value / quantity_value
        if unit_value is None or abs(unit_value - expected) > max(0.02, abs(expected) * 0.01):
            raw["unit_price"] = f"{expected:.6f}"

    # When OCR merges label+value into one line, recover common inline patterns.
    if not raw.get("supplier_name"):
        match = re.search(r"(?:供应方|供应商|销售方|卖方|收款方)[：:]\s*([^\n]+)", joined)
        if match:
            set_field("supplier_name", match.group(1))
    for key in ("contract_number", "order_number", "invoice_number", "product_model"):
        if not raw.get(key):
            pattern = {
                "contract_number": r"(?:关联)?合同编号[：:]?\s*([A-Za-z0-9./-]+)",
                "order_number": r"订单编号[：:]?\s*([A-Za-z0-9./-]+)",
                "invoice_number": r"发票号码[：:]?\s*([A-Za-z0-9./-]+)",
                "product_model": r"(?:产品型号|规格型号)[：:]?\s*([A-Za-z0-9._/-]+)",
            }[key]
            match = re.search(pattern, joined, flags=re.IGNORECASE)
            if match:
                set_field(key, match.group(1))
    return raw


_CROSS_CHECK_FIELDS = (
    "supplier_name",
    "buyer_name",
    "contract_number",
    "order_number",
    "invoice_number",
    "product_model",
    "quantity",
    "unit_price",
    "amount",
    "purchase_date",
    "payment_date",
    "payer_account",
    "payee_account",
    "receipt_key",
)


def _field_values_match(field: str, left: Any, right: Any) -> bool:
    if left in (None, "") or right in (None, ""):
        return left in (None, "") and right in (None, "")
    if field in {"amount", "unit_price"}:
        try:
            return abs(float(left) - float(right)) <= 0.005
        except (TypeError, ValueError):
            return False
    if field == "quantity":
        try:
            return float(left) == float(right)
        except (TypeError, ValueError):
            return False
    clean = lambda value: re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(value))).casefold()
    return clean(left) == clean(right)


def _cross_check_with_ocr(
    images: list[Path],
    extraction: dict[str, Any],
    raw: dict[str, Any],
    *,
    attempts: int,
) -> dict[str, Any]:
    """Use high-confidence OCR as an independent check of critical VLM fields."""
    try:
        lines, page_lines, average_confidence = _ocr_lines(images)
        ocr_raw = parse_ocr_extraction(lines, page_lines)
        ocr_extraction = normalize_extraction(ocr_raw, attempts=1)
        ocr_issues = validate_extraction(ocr_extraction)
        if ocr_issues or average_confidence < 0.85:
            extraction.setdefault("quality", {})["ocr_cross_check"] = {
                "ran": True,
                "passed": False,
                "average_confidence": round(average_confidence, 4),
                "issues": ocr_issues,
                "corrected_fields": [],
            }
            return extraction
        merged_raw = dict(raw)
        corrected: list[str] = []
        disagreements: list[str] = []
        ocr_authoritative_fields = {
            "payer_account",
            "payee_account",
            "product_model",
            "quantity",
            "unit_price",
            "amount",
            "contract_number",
            "invoice_number",
            "order_number",
            "receipt_key",
            "purchase_date",
            "payment_date",
        }
        for field in _CROSS_CHECK_FIELDS:
            ocr_value = ocr_extraction.get(field)
            if ocr_value in (None, ""):
                continue
            if not _field_values_match(field, extraction.get(field), ocr_value):
                # On clean validation forms OCR is deterministic for identifiers,
                # numeric cells and account numbers. Supplier/buyer names stay with
                # the primary VLM; all disagreements remain recorded for audit.
                if field in ocr_authoritative_fields:
                    merged_raw[field] = ocr_value
                    corrected.append(field)
                else:
                    disagreements.append(field)
        if corrected:
            extraction = normalize_extraction(merged_raw, attempts=attempts)
            extraction["extraction_engine"] = f"{EXTRACTION_ENGINE}+ocr-crosscheck"
        extraction["quality"] = {
            "valid": True,
            "issues": [],
            "fallback_used": False,
            "ocr_cross_check": {
                "ran": True,
                "passed": True,
                "average_confidence": round(average_confidence, 4),
                "corrected_fields": corrected,
                "disagreements": disagreements,
            },
        }
        return extraction
    except Exception as exc:
        extraction.setdefault("quality", {})["ocr_cross_check"] = {
            "ran": False,
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "corrected_fields": [],
        }
        return extraction


def extract_document(pdf_path: Path | str, *, dpi: int = 120, max_attempts: int = 2, keep_pages: bool = False) -> dict[str, Any]:
    source = Path(pdf_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    page_dir = source.parent / "_pages" / source.stem
    if page_dir.exists():
        shutil.rmtree(page_dir)
    model = get_agent_model()
    last_error: Exception | None = None
    last_output = ""
    last_issues: list[str] = []
    best_images: list[Path] = []
    for attempt in range(1, max_attempts + 1):
        attempt_dpi = dpi if attempt == 1 else max(dpi + 40, 160)
        images = render_pdf_pages(source, dpi=attempt_dpi, max_pages=2, output_dir=page_dir)
        best_images = images
        prompt = USER_PROMPT
        if last_error is not None:
            prompt += f"\n\n上一次抽取失败：{last_error}。请逐字重新读取图片，只输出完整 JSON，确保 supplier_name 和 amount 不为 null。"
        elif last_issues:
            prompt += f"\n\n上一次结果未通过确定性检查：{'；'.join(last_issues)}。请重新逐字核对图片后输出完整 JSON。"
        try:
            output = model.chat(
                SYSTEM_PROMPT,
                prompt,
                images=images,
                max_new_tokens=650,
            )
            last_output = output
            raw = _extract_json_object(output)
            extraction = normalize_extraction(raw, attempts=attempt)
            issues = validate_extraction(extraction)
            if not issues:
                extraction["quality"] = {
                    "valid": True,
                    "issues": [],
                    "fallback_used": False,
                }
                if os.getenv("LINKCRUX_EXTRACTION_OCR_CROSSCHECK", "1").lower() not in {
                    "0",
                    "false",
                    "no",
                }:
                    extraction = _cross_check_with_ocr(
                        images,
                        extraction,
                        raw,
                        attempts=attempt,
                    )
                if not keep_pages:
                    shutil.rmtree(page_dir, ignore_errors=True)
                return extraction
            last_issues = issues
            last_error = ValueError("; ".join(issues))
        except Exception as exc:
            last_error = exc

    # Fallback: deterministic OCR pass + merge only on missing/invalid fields.
    ocr_error: Exception | None = None
    try:
        images = best_images or render_pdf_pages(source, dpi=max(dpi, 160), max_pages=2, output_dir=page_dir)
        lines, page_lines, average_confidence = _ocr_lines(images)
        ocr_raw = parse_ocr_extraction(lines, page_lines)
        try:
            previous_raw = _extract_json_object(last_output) if last_output else {}
        except Exception:
            previous_raw = {}
        merged = dict(previous_raw)
        for key, value in ocr_raw.items():
            if merged.get(key) in (None, "") or key in {
                "document_type", "supplier_name", "amount", "purchase_date", "payment_date",
                "payer_account", "payee_account", "receipt_key", "contract_number",
                "invoice_number", "order_number", "product_model", "quantity", "unit_price",
            }:
                merged[key] = value
        extraction = normalize_extraction(merged, attempts=max_attempts)
        issues = validate_extraction(extraction)
        if issues:
            raise ValueError("OCR fallback still failed validation: " + "; ".join(issues))
        extraction["extraction_engine"] = f"{EXTRACTION_ENGINE}+rapidocr-fallback"
        extraction["quality"] = {
            "valid": True,
            "issues": last_issues,
            "fallback_used": True,
            "ocr_average_confidence": round(average_confidence, 4),
            "ocr_text_excerpt": "\n".join(lines)[:2000],
        }
        for field in extraction.get("fields", []):
            if field.get("source_engine") == EXTRACTION_ENGINE:
                field["source_engine"] = extraction["extraction_engine"]
        if not keep_pages:
            shutil.rmtree(page_dir, ignore_errors=True)
        return extraction
    except Exception as exc:
        ocr_error = exc

    if not keep_pages:
        shutil.rmtree(page_dir, ignore_errors=True)
    raise ValueError(
        f"document extraction failed after {max_attempts} VLM attempts + OCR fallback: "
        f"vlm={last_error}; ocr={ocr_error}; output={last_output[:500]}"
    )
