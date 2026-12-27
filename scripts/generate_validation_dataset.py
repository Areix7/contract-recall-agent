#!/usr/bin/env python3
"""Generate 30 image-only local validation PDFs for the Qwen3-VL pipeline."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import pymupdf


BUYER = "华东智能制造有限公司"
COMPLETE_SUPPLIERS = [
    ("华东精密电子有限公司", ["STM32F407VET6", "GD32F303RET6"]),
    ("启越微电子有限公司", ["ESP32-S3-WROOM-1", "STM32G431CBT6"]),
    ("恒晟半导体有限公司", ["GD32F103C8T6", "STM32F103RCT6"]),
    ("嘉诚元器件有限公司", ["ADS1115IDGSR", "LM358DR"]),
    ("蓝海芯科电子有限公司", ["W25Q64JVSSIQ", "CH340C"]),
]
INCOMPLETE_SUPPLIERS = [
    ("德润传感技术有限公司", "MPU6050"),
    ("联创微系统有限公司", "RK3568"),
    ("中科智联电子有限公司", "ESP32-C3-MINI-1"),
    ("博远电子科技有限公司", "TPS5430DDAR"),
    ("华芯电子元件有限公司", "STM32H743VIT6"),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_text(
    page: pymupdf.Page,
    point: pymupdf.Point,
    text: str,
    size: float = 11,
    color=(0.08, 0.12, 0.16),
    fontname: str = "china-s",
) -> None:
    page.insert_text(point, text, fontname=fontname, fontsize=size, color=color)


def add_table(page: pymupdf.Page, top: float, rows: list[tuple[str, str]], width: float = 495) -> float:
    y = top
    for label, value in rows:
        height = 30
        page.draw_rect(pymupdf.Rect(50, y, 50 + width, y + height), color=(0.72, 0.77, 0.82), fill=(0.97, 0.98, 0.99))
        page.draw_rect(pymupdf.Rect(50, y, 180, y + height), color=(0.72, 0.77, 0.82), fill=(0.92, 0.95, 0.97))
        add_text(page, pymupdf.Point(60, y + 20), label, size=11, color=(0.18, 0.24, 0.30))
        add_text(page, pymupdf.Point(190, y + 20), value, size=11)
        y += height
    return y


def create_text_page(truth: dict[str, Any]) -> pymupdf.Document:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    doc_type = truth["document_type"]
    titles = {
        "contract": "采购合同",
        "purchase_order": "采购订单",
        "invoice": "增值税专用发票",
        "payment_receipt": "付款电子回单",
    }
    title = titles[doc_type]
    page.draw_rect(pymupdf.Rect(0, 0, 595, 76), fill=(0.08, 0.18, 0.30), color=None)
    add_text(page, pymupdf.Point(50, 46), title, size=24, color=(1, 1, 1))
    add_text(page, pymupdf.Point(420, 44), "本地验收资料", size=11, color=(0.83, 0.90, 0.96))
    y = 105
    if doc_type == "contract":
        rows = [
            ("合同编号", truth["contract_number"]),
            ("采购方", truth["buyer_name"]),
            ("供应方", truth["supplier_name"]),
            ("签订日期", truth["purchase_date"]),
            ("产品型号", truth["product_model"]),
            ("数量", f"{truth['quantity']} PCS"),
            ("单价（含税）", f"¥{truth['unit_price']:.2f}"),
            ("合同总金额（含税）", f"¥{truth['amount']:.2f}"),
            ("收款账户", truth["payee_account"]),
        ]
        y = add_table(page, y, rows)
        add_text(page, pymupdf.Point(50, y + 34), "第一条 采购标的与质量要求", size=13)
        add_text(page, pymupdf.Point(50, y + 58), "供方应按照本合同约定的型号、数量、质量标准交付货物，并提供合格证明。", size=10)
        add_text(page, pymupdf.Point(50, y + 82), "第二条 交付与验收", size=13)
        add_text(page, pymupdf.Point(50, y + 106), "采购方在收货后按订单及技术规格进行验收；验收合格后进入付款流程。", size=10)
        add_text(page, pymupdf.Point(50, y + 130), "第三条 付款", size=13)
        add_text(page, pymupdf.Point(50, y + 154), f"付款方式为对公转账，收款账户：{truth['payee_account']}。", size=10)
    elif doc_type == "purchase_order":
        rows = [
            ("订单编号", truth["order_number"]),
            ("关联合同编号", truth["contract_number"]),
            ("采购方", truth["buyer_name"]),
            ("供应方", truth["supplier_name"]),
            ("订购日期", truth["purchase_date"]),
            ("产品型号", truth["product_model"]),
            ("数量", f"{truth['quantity']} PCS"),
            ("单价", f"¥{truth['unit_price']:.2f}"),
            ("订单金额", f"¥{truth['amount']:.2f}"),
            ("收款账户", truth["payee_account"]),
        ]
        y = add_table(page, y, rows)
        add_text(page, pymupdf.Point(50, y + 34), "订单说明：请按合同约定的型号、数量和交期执行。", size=11)
    elif doc_type == "invoice":
        y = add_table(page, y, [
            ("发票号码", truth["invoice_number"]),
            ("开票日期", truth["purchase_date"]),
            ("购买方", truth["buyer_name"]),
            ("销售方", truth["supplier_name"]),
            ("关联合同编号", truth["contract_number"]),
        ])
        y += 16
        page.draw_rect(pymupdf.Rect(50, y, 545, y + 32), fill=(0.90, 0.94, 0.97), color=(0.55, 0.63, 0.70))
        add_text(page, pymupdf.Point(60, y + 21), "项目名称", size=10)
        add_text(page, pymupdf.Point(160, y + 21), "规格型号", size=10)
        add_text(page, pymupdf.Point(365, y + 21), "数量", size=10)
        add_text(page, pymupdf.Point(428, y + 21), "单价", size=10)
        add_text(page, pymupdf.Point(486, y + 21), "金额", size=10)
        y += 32
        page.draw_rect(pymupdf.Rect(50, y, 545, y + 34), color=(0.55, 0.63, 0.70))
        add_text(page, pymupdf.Point(60, y + 22), "电子元器件", size=10)
        add_text(page, pymupdf.Point(160, y + 22), truth["product_model"], size=10, fontname="helv")
        add_text(page, pymupdf.Point(365, y + 22), str(truth["quantity"]), size=10, fontname="helv")
        add_text(page, pymupdf.Point(428, y + 22), f"{truth['unit_price']:.2f}", size=10, fontname="helv")
        add_text(page, pymupdf.Point(486, y + 22), f"{truth['amount']:.2f}", size=10, fontname="helv")
        y += 62
        add_text(page, pymupdf.Point(350, y), f"价税合计（大写）：人民币 {truth['amount']:.2f} 元", size=12)
        add_text(page, pymupdf.Point(350, y + 26), f"价税合计（小写）：¥{truth['amount']:.2f}", size=12)
        add_text(page, pymupdf.Point(50, y + 62), "开票说明：本发票为本地系统验收用图像样本。", size=10)
    else:
        rows = [
            ("回单编号", truth["receipt_key"]),
            ("交易日期", truth["payment_date"]),
            ("付款方", truth["buyer_name"]),
            ("收款方", truth["supplier_name"]),
            ("付款账号", truth["payer_account"]),
            ("收款账号", truth["payee_account"]),
            ("交易金额", f"¥{truth['amount']:.2f}"),
            ("关联合同编号", truth["contract_number"]),
            ("产品型号", truth["product_model"]),
            ("摘要", "采购货款"),
        ]
        y = add_table(page, y, rows)
        add_text(page, pymupdf.Point(50, y + 34), "回单状态：交易成功", size=12, color=(0.05, 0.45, 0.22))
    add_text(page, pymupdf.Point(50, 805), "LOCAL VALIDATION COPY · 仅用于本地系统验收，不构成真实合同、发票或付款凭证", size=8, color=(0.45, 0.50, 0.55))
    return doc


def flatten_to_image_pdf(text_doc: pymupdf.Document, target: Path) -> None:
    pixmap = text_doc[0].get_pixmap(dpi=120, colorspace=pymupdf.csRGB, alpha=False)
    flat = pymupdf.open()
    page = flat.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(0, 0, 595, 842), pixmap=pixmap)
    flat.save(target)
    flat.close()
    text_doc.close()


def build_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    project_no = 0
    for supplier, models in COMPLETE_SUPPLIERS:
        project_no += 1
        model = models[0]
        quantity = 500 + project_no * 100
        unit_price = round(6.8 + project_no * 3.15, 2)
        amount = round(quantity * unit_price, 2)
        base_day = dt.date(2026, 2, 2) + dt.timedelta(days=project_no * 12)
        contract_number = f"HT-2026-{project_no:03d}"
        common = {
            "supplier_name": supplier,
            "buyer_name": BUYER,
            "contract_number": contract_number,
            "invoice_number": f"FP-2026-{project_no:04d}",
            "order_number": f"PO-2026-{project_no:03d}",
            "receipt_key": f"PAY-2026-{project_no:03d}",
            "product_model": model,
            "quantity": quantity,
            "unit_price": unit_price,
            "amount": amount,
            "payer_account": f"8899001000{project_no:06d}",
            "payee_account": f"8899002000{project_no:06d}",
            "project_key": f"complete-{project_no:03d}",
        }
        records.append({**common, "document_type": "contract", "purchase_date": base_day.isoformat(), "payment_date": None})
        records.append({**common, "document_type": "purchase_order", "purchase_date": (base_day + dt.timedelta(days=1)).isoformat(), "payment_date": None})
        records.append({**common, "document_type": "invoice", "purchase_date": (base_day + dt.timedelta(days=3)).isoformat(), "payment_date": None})
        records.append({**common, "document_type": "payment_receipt", "purchase_date": (base_day + dt.timedelta(days=3)).isoformat(), "payment_date": (base_day + dt.timedelta(days=6)).isoformat()})

    for index, (supplier, model) in enumerate(INCOMPLETE_SUPPLIERS, start=1):
        project_no += 1
        quantity = 300 + index * 75
        unit_price = round(12.4 + index * 2.8, 2)
        amount = round(quantity * unit_price, 2)
        base_day = dt.date(2026, 5, 6) + dt.timedelta(days=index * 9)
        contract_number = f"HT-2026-{project_no:03d}"
        common = {
            "supplier_name": supplier,
            "buyer_name": BUYER,
            "contract_number": contract_number,
            "invoice_number": f"FP-2026-{project_no:04d}",
            "order_number": f"PO-2026-{project_no:03d}",
            "receipt_key": None,
            "product_model": model,
            "quantity": quantity,
            "unit_price": unit_price,
            "amount": amount,
            "payer_account": f"8899001000{project_no:06d}",
            "payee_account": f"8899002000{project_no:06d}",
            "project_key": f"incomplete-{index:03d}",
        }
        records.append({**common, "document_type": "contract", "purchase_date": base_day.isoformat(), "payment_date": None})
        records.append({**common, "document_type": "invoice", "purchase_date": (base_day + dt.timedelta(days=2)).isoformat(), "payment_date": None})
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[1] / "data" / "validation_batch_30"))
    args = parser.parse_args()
    output_dir = Path(args.output).resolve()
    if output_dir.exists():
        import shutil
        shutil.rmtree(output_dir)
    pdf_dir = output_dir / "pdf"
    pdf_dir.mkdir(parents=True)
    manifest: list[dict[str, Any]] = []
    for index, record in enumerate(build_records(), start=1):
        filename = f"{index:02d}_{record['document_type']}_{record['contract_number']}.pdf"
        target = pdf_dir / filename
        text_doc = create_text_page(record)
        flatten_to_image_pdf(text_doc, target)
        with pymupdf.open(target) as check:
            text_layer_empty = not check[0].get_text().strip()
        manifest.append({
            "index": index,
            "file": str(target),
            "filename": filename,
            "sha256": sha256_file(target),
            "image_only": text_layer_empty,
            "expected": record,
        })
    manifest_path = output_dir / "ground_truth.json"
    manifest_path.write_text(json.dumps({
        "dataset": "local-validation-30",
        "purpose": "Local system verification only; fictional records, not real contracts, invoices, or payment instructions.",
        "document_count": len(manifest),
        "supplier_count": len({item["expected"]["supplier_name"] for item in manifest}),
        "complete_project_count": 5,
        "incomplete_project_count": 5,
        "documents": manifest,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output_dir), "documents": len(manifest), "image_only": all(item["image_only"] for item in manifest), "manifest": str(manifest_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
