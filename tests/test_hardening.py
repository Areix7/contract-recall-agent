from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_DATA = PROJECT_ROOT / "test-data" / "hardening"
shutil.rmtree(TEST_DATA, ignore_errors=True)
TEST_DATA.mkdir(parents=True, exist_ok=True)
os.environ["LINKCRUX_DATA_DIR"] = str(TEST_DATA)
os.environ["LINKCRUX_DB_PATH"] = str(TEST_DATA / "contracts.sqlite3")
os.environ["LINKCRUX_TENANT_ID"] = "hardening-test"
os.environ["LINKCRUX_RECALL_AGENT_USE_MODEL"] = "0"
sys.path.insert(0, str(PROJECT_ROOT))

from app import recall_retrieval, recall_service, recall_store  # noqa: E402
from app import recall_ingest  # noqa: E402
from app.config import RECALL_AGENT_MODEL_PATH  # noqa: E402
from app.database import connect  # noqa: E402
from app.model_settings import normalize_model_settings  # noqa: E402
from app.recall_mcp import TOOL_MAP, tool_get_pipeline_status  # noqa: E402
from app.web import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


class HardeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.case = TEST_DATA / self._testMethodName.replace("/", "_")
        self.case.mkdir(parents=True, exist_ok=True)
        self.db = self.case / "contracts.sqlite3"
        self.storage = self.case / "documents"
        self.source = self.case / "source.pdf"
        self.source.write_bytes(b"%PDF-1.4\ntest\n%%EOF\n")
        recall_store.init_recall_db(self.db)

    def ingest(self, supplier: str, upload_id: str) -> dict:
        extraction = {
            "document_type": "contract",
            "supplier_name": supplier,
            "contract_number": "HT-H-001",
            "product_model": "STM32F407VET6",
            "amount": 100.0,
            "purchase_date": "2026-04-17",
            "fields": [{"field_name": "supplier_name", "value": supplier, "page": 1, "bbox": {}, "confidence": 0.99, "source_engine": "unit-test"}],
        }
        return recall_store.process_feishu_event(
            {"upload_id": upload_id, "filename": "contract.pdf", "local_source_path": str(self.source), "source": "unit-test", "source_sender": "tester"},
            extraction,
            tenant_id="hardening-test",
            db_path=self.db,
            storage_dir=self.storage,
        )

    def test_nested_raw_account_is_masked(self) -> None:
        document = {
            "id": 1,
            "extracted": {"raw": {"payer_account": "1234567890123456", "nested": [{"account": "9999888877776666"}]}, "fields": [{"field_name": "收款账号", "value": "8888777766665555"}]},
            "evidence": [{"field_name": "payee_account", "value": "8888777766665555", "page": 1}],
        }
        serialized = json.dumps(recall_service.sanitize_document(document), ensure_ascii=False)
        for secret in ("1234567890123456", "9999888877776666", "8888777766665555"):
            self.assertNotIn(secret, serialized)
        self.assertIn("1234********3456", serialized)

    def test_read_cache_copy_and_database_invalidation(self) -> None:
        self.ingest("甲电子", "cache-a")
        first = recall_service.list_suppliers(role="finance", tenant_id="hardening-test", db_path=self.db)
        self.assertEqual(len(first), 1)
        first[0]["supplier_name"] = "缓存被污染"
        second = recall_service.list_suppliers(role="finance", tenant_id="hardening-test", db_path=self.db)
        self.assertEqual(second[0]["supplier_name"], "甲电子")
        self.ingest("乙电子", "cache-b")
        third = recall_service.list_suppliers(role="finance", tenant_id="hardening-test", db_path=self.db)
        self.assertEqual(len(third), 2)

    def test_evidence_cache_invalidates_and_string_false_disables_sag2(self) -> None:
        self.ingest("甲电子", "evidence-a")
        first = asyncio.run(recall_retrieval.build_evidence_package("STM32F407VET6 合同", "甲电子", role="finance", tenant_id="hardening-test", db_path=self.db, use_sag2="false"))
        self.assertEqual(first["ranking_stage"], "BM25_FALLBACK")
        self.assertEqual(first["sag2"]["status"], "disabled")
        self.assertEqual(first["scope"]["document_count"], 1)
        first["supplier_name"] = "缓存被污染"
        cached = asyncio.run(recall_retrieval.build_evidence_package("STM32F407VET6 合同", "甲电子", role="finance", tenant_id="hardening-test", db_path=self.db, use_sag2="false"))
        self.assertEqual(cached["supplier_name"], "甲电子")
        self.ingest("甲电子", "evidence-b")
        updated = asyncio.run(recall_retrieval.build_evidence_package("STM32F407VET6 合同", "甲电子", role="finance", tenant_id="hardening-test", db_path=self.db, use_sag2="false"))
        self.assertEqual(updated["scope"]["document_count"], 2)
        overview = recall_service.search_supplier("甲电子", role="finance", tenant_id="hardening-test", db_path=self.db)
        self.assertTrue(overview["found"])

    def test_restore_rejects_missing_stored_file(self) -> None:
        ingested = self.ingest("甲电子", "restore-a")
        recall_service.remove_document(ingested["document_id"], role="finance", tenant_id="hardening-test", db_path=self.db)
        with connect(self.db) as conn:
            stored = Path(conn.execute("SELECT stored_path FROM ingested_documents WHERE id = ?", (ingested["document_id"],)).fetchone()[0])
        stored.unlink()
        with self.assertRaisesRegex(ValueError, "stored_file_not_found"):
            recall_service.restore_document(ingested["document_id"], role="finance", tenant_id="hardening-test", db_path=self.db)

    def test_model_settings_parse_string_boolean(self) -> None:
        settings = normalize_model_settings(model_id="Qwen/Qwen3-VL-4B-Instruct", model_path=RECALL_AGENT_MODEL_PATH, load_4bit="false")
        self.assertFalse(settings["load_4bit"])

    def test_sag2_scorer_retries_only_missing_candidates(self) -> None:
        class FakeModel:
            def __init__(self) -> None:
                self.calls = 0

            def status(self) -> dict:
                return {"model_id": "fake-model"}

            def chat(self, _system: str, _prompt: str, **_: object) -> str:
                self.calls += 1
                return '{"1":0.9}' if self.calls == 1 else '{"2":0.5,"3":0.1}'

        scorer = recall_retrieval.LocalSAG2Scorer()
        scorer.model = FakeModel()
        candidates = [{"id": i, "title": f"doc-{i}", "content": f"text-{i}"} for i in (1, 2, 3)]
        scored, usage = asyncio.run(scorer.score("query", candidates, []))
        self.assertEqual([item["jev_score"] for item in scored], [0.9, 0.5, 0.1])
        self.assertEqual(usage["requests"], 2)

    def test_mcp_tool_surface_is_read_only(self) -> None:
        expected = {"get_pipeline_status", "list_suppliers", "get_supplier_overview", "search_supplier", "get_missing_evidence", "recall_evidence", "get_document_metadata"}
        self.assertEqual(set(TOOL_MAP), expected)
        self.assertFalse(any(word in name.lower() for name in TOOL_MAP for word in ("delete", "remove", "write", "update", "payment")))
        status = tool_get_pipeline_status({})
        self.assertTrue(status["read_only"])
        self.assertIn("active_documents", status["database"])

    def test_api_error_boundaries_and_upload_limit(self) -> None:
        client = TestClient(app)
        self.assertEqual(client.get("/api/recall/windows/contracts", headers={"X-Recall-Role": "finance"}).status_code, 400)
        self.assertEqual(client.get("/api/recall/windows/bogus", headers={"X-Recall-Role": "finance"}).status_code, 400)
        missing = client.get("/api/recall/documents/999999/file", headers={"X-Recall-Role": "finance"})
        self.assertEqual(missing.status_code, 404)
        self.assertNotIn("Traceback", missing.text)
        denied = client.post("/api/recall/agent/chat", headers={"X-Recall-Role": "employee"}, json={"message": "你好"})
        self.assertEqual(denied.status_code, 403)
        oversized = b"%PDF-" + b"0" * recall_ingest.MAX_UPLOAD_BYTES
        with self.assertRaisesRegex(ValueError, "上限"):
            asyncio.run(recall_ingest.ingest_uploaded_pdf(content=oversized, filename="big.pdf", role="finance", db_path=self.db, storage_dir=self.storage))


if __name__ == "__main__":
    unittest.main(verbosity=2)
