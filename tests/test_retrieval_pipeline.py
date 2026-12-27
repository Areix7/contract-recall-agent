from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "test-data" / "retrieval"
shutil.rmtree(DATA_DIR, ignore_errors=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
os.environ["LINKCRUX_DATA_DIR"] = str(DATA_DIR)
os.environ["LINKCRUX_DB_PATH"] = str(DATA_DIR / "contracts.sqlite3")
os.environ["LINKCRUX_TENANT_ID"] = "retrieval-test"
sys.path.insert(0, str(PROJECT_ROOT))

from app import recall_retrieval, recall_store

TENANT = "retrieval-test"
DB = DATA_DIR / "contracts.sqlite3"
SOURCE = DATA_DIR / "source.pdf"


def make_extraction(supplier: str, contract_number: str) -> dict:
    return {
        "document_type": "contract",
        "supplier_name": supplier,
        "contract_number": contract_number,
        "product_model": "STM32F407VET6",
        "amount": 1000.0,
        "purchase_date": "2026-04-17",
        "fields": [
            {
                "field_name": "supplier_name",
                "value": supplier,
                "page": 1,
                "bbox": {},
                "confidence": 0.99,
                "source_engine": "unit-test",
            }
        ],
    }


def ingest(supplier: str, upload_id: str, contract_number: str) -> dict:
    event = {
        "upload_id": upload_id,
        "filename": "contract.pdf",
        "local_source_path": str(SOURCE),
        "source": "unit-test",
        "source_sender": "tester",
    }
    return recall_store.process_feishu_event(
        event,
        make_extraction(supplier, contract_number),
        tenant_id=TENANT,
        db_path=DB,
        storage_dir=DATA_DIR / "documents",
    )


class TestRetrievalPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        SOURCE.write_bytes(b"%PDF-1.4\ntest\n%%EOF\n")
        recall_store.init_recall_db(DB)
        ingest("甲电子", "upload-ja-001", "HT-A-001")
        ingest("乙电子", "upload-yi-002", "HT-B-001")

    def test_tokenize_text(self) -> None:
        self.assertIn("stm32f407vet6", recall_retrieval.tokenize_text("STM32F407VET6"))

    def test_evidence_package(self) -> None:
        package = asyncio.run(
            recall_retrieval.build_evidence_package(
                "STM32F407VET6 合同",
                "甲电子",
                role="finance",
                tenant_id=TENANT,
                db_path=DB,
                use_sag2=False,
            )
        )
        self.assertEqual(package["status"], "ok")
        self.assertEqual(package["ranking_stage"], "BM25_FALLBACK")
        self.assertIn(
            "STM32F407VET6",
            package["structured_filter"]["identifier_hits"]["product_model"],
        )
        self.assertTrue(package["final_candidates"])
        self.assertNotIn("乙电子", json.dumps(package, ensure_ascii=False))
        self.assertTrue(package["missing_evidence"])

    def test_unknown_supplier(self) -> None:
        package = asyncio.run(
            recall_retrieval.build_evidence_package(
                "STM32F407VET6 合同",
                "不存在供应商",
                role="finance",
                tenant_id=TENANT,
                db_path=DB,
                use_sag2=False,
            )
        )
        self.assertEqual(package["status"], "not_found")


if __name__ == "__main__":
    unittest.main(verbosity=2)
