from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
TEST_DATA = PROJECT_ROOT / "test-data" / "recall"
shutil.rmtree(TEST_DATA, ignore_errors=True)
os.environ["LINKCRUX_DATA_DIR"] = str(TEST_DATA)
os.environ["LINKCRUX_DB_PATH"] = str(TEST_DATA / "contracts.sqlite3")
os.environ["LINKCRUX_TENANT_ID"] = "recall-test"
os.environ["FEISHU_WEBHOOK_URL"] = ""
os.environ["LINKCRUX_RECALL_AGENT_USE_MODEL"] = "0"

from app import recall_agent, recall_service, recall_store
from app.database import connect

TENANT = "recall-test"
SYNTHETIC_PAYER_ACCOUNT = "TEST-PAYER-0001"
SYNTHETIC_PAYEE_ACCOUNT = "TEST-PAYEE-0001"


def extraction_payload(
    document_type: str,
    supplier_name: str,
    *,
    model: str | None = "STM32F429IGT6",
    amount: float | None = 27600.0,
    purchase_date: str | None = "2026-04-17",
    payment_date: str | None = None,
    payer_account: str | None = None,
    payee_account: str | None = None,
    receipt_key: str | None = None,
    contract_number: str | None = None,
) -> dict:
    fields = [
        {
            "field_name": "supplier_name",
            "value": supplier_name,
            "page": 1,
            "bbox": {"x": 10, "y": 20, "w": 100, "h": 30},
            "confidence": 0.99,
            "source_engine": "fixture-extractor",
        }
    ]
    for name, value in (
        ("product_model", model),
        ("amount", amount),
        ("purchase_date", purchase_date),
        ("payment_date", payment_date),
        ("payer_account", payer_account),
        ("payee_account", payee_account),
    ):
        if value is not None:
            fields.append(
                {
                    "field_name": name,
                    "value": str(value),
                    "page": 1,
                    "bbox": {"x": 20, "y": 60, "w": 120, "h": 30},
                    "confidence": 0.97,
                    "source_engine": "fixture-extractor",
                }
            )
    return {
        "document_type": document_type,
        "supplier_name": supplier_name,
        "model": model,
        "product_model": model,
        "amount": amount,
        "purchase_date": purchase_date,
        "payment_date": payment_date,
        "payer_account": payer_account,
        "payee_account": payee_account,
        "receipt_key": receipt_key,
        "contract_number": contract_number,
        "fields": fields,
    }


class RecallPrototypeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.case_dir = TEST_DATA / self._testMethodName.replace("/", "_")
        self.case_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.case_dir / "recall.sqlite3"
        self.storage_dir = self.case_dir / "documents"
        self.source_dir = self.case_dir / "sources"
        self.source_dir.mkdir(parents=True, exist_ok=True)
        recall_store.init_recall_db(self.db_path)
        self.sequence = 0

    def source_file(self, label: str, content: str | None = None) -> Path:
        self.sequence += 1
        path = self.source_dir / f"{self.sequence:03d}_{label}.pdf"
        payload = content if content is not None else f"synthetic-pdf-{self.sequence}-{label}"
        path.write_text(f"%PDF-1.4\n{payload}\n%%EOF\n", encoding="utf-8")
        return path

    def ingest(
        self,
        doc_type: str,
        *,
        upload_id: str | None = None,
        supplier: str = "示例供应商甲（合成）",
        source_file: Path | None = None,
        **kwargs,
    ) -> dict:
        source = source_file or self.source_file(f"{doc_type}-{self.sequence + 1}")
        upload_id = upload_id or f"upload-{self.sequence + 1:04d}"
        event = {
            "upload_id": upload_id,
            "filename": source.name,
            "local_source_path": str(source),
            "source": "feishu",
            "source_chat_id": "oc_synthetic",
            "source_message_id": f"om_{upload_id}",
            "source_file_key": f"file_{upload_id}",
            "source_sender": "sales-user",
            "received_at": "2026-04-17T10:00:00Z",
        }
        return recall_store.process_feishu_event(
            event,
            extraction_payload(doc_type, supplier, **kwargs),
            tenant_id=TENANT,
            db_path=self.db_path,
            storage_dir=self.storage_dir,
        )

    def overview(self, supplier: str) -> dict | None:
        with connect(self.db_path) as conn:
            return recall_store.get_supplier_overview(conn, TENANT, supplier)

    def test_01_auto_ingest_without_draft_and_missing_evidence(self) -> None:
        result = self.ingest("contract", contract_number="HT-001")
        self.assertTrue(result["created"])
        self.assertEqual(result["project_status"], "incomplete")
        self.assertEqual(result["missing_types"], ["purchase_order", "invoice", "payment_receipt"])
        overview = self.overview("示例供应商甲（合成）")
        self.assertEqual(overview["completed_cooperation_count"], 0)
        self.assertEqual(overview["incomplete_project_count"], 1)
        self.assertEqual(overview["projects"][0]["status"], "incomplete")
        with connect(self.db_path) as conn:
            audit = conn.execute("SELECT event_type FROM audit_events WHERE event_type = 'recall_document_ingested'").fetchall()
            self.assertEqual(len(audit), 1)
        answer = recall_service.cooperation_answer(
            "示例供应商甲（合成）", role="agent", tenant_id=TENANT, db_path=self.db_path
        )
        self.assertEqual(answer["completed_cooperation_count"], 0)
        self.assertIn("不计入", answer["answer"])

    def test_02_complete_project_and_duplicate_receipt_count_once(self) -> None:
        self.ingest("contract", contract_number="HT-001")
        self.ingest("purchase_order", contract_number="HT-001")
        self.ingest("invoice", contract_number="HT-001")
        receipt = self.ingest(
            "payment_receipt",
            payment_date="2026-04-18",
            payer_account=SYNTHETIC_PAYER_ACCOUNT,
            payee_account=SYNTHETIC_PAYEE_ACCOUNT,
            receipt_key="BANK-TXN-001",
        )
        self.assertEqual(receipt["project_status"], "complete")
        self.assertEqual(receipt["missing_types"], [])
        duplicate = self.ingest(
            "payment_receipt",
            payment_date="2026-04-18",
            payer_account=SYNTHETIC_PAYER_ACCOUNT,
            payee_account=SYNTHETIC_PAYEE_ACCOUNT,
            receipt_key="BANK-TXN-001",
        )
        self.assertIsNotNone(duplicate["duplicate_of_document_id"])
        overview = self.overview("示例供应商甲（合成）")
        self.assertEqual(overview["completed_cooperation_count"], 1)
        self.assertEqual(len(overview["projects"]), 1)
        self.assertEqual(len(overview["projects"][0]["documents"]), 5)
        with connect(self.db_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM ingested_documents").fetchone()[0]
        self.assertEqual(count, 5)

    def test_03_supplier_name_is_primary_hit_and_secondary_filters_work(self) -> None:
        self.ingest("contract", upload_id="a-1", supplier="Alpha 电子", contract_number="SD2026/1/5")
        self.ingest("contract", upload_id="b-1", supplier="Beta 电子", contract_number="SD2026/1/5")
        alpha = recall_service.search_supplier(
            "Ａｌｐｈａ电子", role="finance", tenant_id=TENANT, db_path=self.db_path
        )
        beta = recall_service.search_supplier(
            "Beta 电子", role="finance", tenant_id=TENANT, db_path=self.db_path
        )
        self.assertTrue(alpha["found"])
        self.assertEqual(len(alpha["projects"]), 1)
        self.assertIn("Alpha", alpha["projects"][0]["documents"][0]["supplier_name_raw"])
        self.assertNotIn("Beta", json.dumps(alpha, ensure_ascii=False))
        self.assertEqual(beta["supplier"]["supplier_name"], "Beta 电子")
        filtered = recall_service.search_supplier(
            "Alpha 电子",
            role="finance",
            product_model="stm32f429igt6",
            purchase_date="2026-04-17",
            tenant_id=TENANT,
            db_path=self.db_path,
        )
        self.assertEqual(len(filtered["projects"]), 1)
        filtered_miss = recall_service.search_supplier(
            "Alpha 电子",
            role="finance",
            product_model="NOT-A-MODEL",
            tenant_id=TENANT,
            db_path=self.db_path,
        )
        self.assertEqual(filtered_miss["projects"], [])

    def test_04_roles_account_masking_recycle_and_audit(self) -> None:
        docs = [
            self.ingest("contract", upload_id="r-1"),
            self.ingest("purchase_order", upload_id="r-2"),
            self.ingest("invoice", upload_id="r-3"),
            self.ingest(
                "payment_receipt",
                upload_id="r-4",
                payment_date="2026-04-18",
                payer_account=SYNTHETIC_PAYER_ACCOUNT,
                payee_account=SYNTHETIC_PAYEE_ACCOUNT,
                receipt_key="BANK-TXN-002",
            ),
        ]
        receipt_id = docs[-1]["document_id"]
        with self.assertRaises(recall_service.RecallPermissionError):
            recall_service.search_supplier(
                "示例供应商甲（合成）", role="employee", tenant_id=TENANT, db_path=self.db_path
            )
        with self.assertRaises(recall_service.RecallPermissionError):
            recall_service.remove_document(
                receipt_id, role="employee", tenant_id=TENANT, db_path=self.db_path
            )
        search = recall_service.search_supplier(
            "示例供应商甲（合成）", role="finance", tenant_id=TENANT, db_path=self.db_path
        )
        serialized = json.dumps(search, ensure_ascii=False)
        self.assertNotIn(SYNTHETIC_PAYER_ACCOUNT, serialized)
        self.assertIn(recall_service.mask_account(SYNTHETIC_PAYER_ACCOUNT), serialized)
        revealed = recall_service.reveal_payment_accounts(
            receipt_id, role="finance", action="copy", tenant_id=TENANT, db_path=self.db_path
        )
        self.assertEqual(revealed["payer_account"], SYNTHETIC_PAYER_ACCOUNT)
        with connect(self.db_path) as conn:
            events = [row["event_type"] for row in conn.execute("SELECT event_type FROM audit_events")]
        self.assertIn("recall_payment_account_copied", events)

        removed = recall_service.remove_document(
            receipt_id, role="finance", reason="test remove", tenant_id=TENANT, db_path=self.db_path
        )
        self.assertEqual(removed["status"], "removed")
        self.assertEqual(self.overview("示例供应商甲（合成）")["completed_cooperation_count"], 0)
        restored = recall_service.restore_document(
            receipt_id, role="finance", tenant_id=TENANT, db_path=self.db_path
        )
        self.assertEqual(restored["status"], "restored")
        self.assertEqual(self.overview("示例供应商甲（合成）")["completed_cooperation_count"], 1)

        recall_service.remove_document(
            receipt_id, role="finance", tenant_id=TENANT, db_path=self.db_path
        )
        with connect(self.db_path) as conn:
            conn.execute(
                "UPDATE ingested_documents SET recycle_until = '2020-01-01T00:00:00Z' WHERE id = ?",
                (receipt_id,),
            )
            stored_path = Path(conn.execute(
                "SELECT stored_path FROM ingested_documents WHERE id = ?", (receipt_id,)
            ).fetchone()["stored_path"])
        self.assertTrue(stored_path.exists())
        purged = recall_service.purge_expired(
            role="boss",
            tenant_id=TENANT,
            db_path=self.db_path,
            storage_dir=self.storage_dir,
        )
        self.assertIn(receipt_id, purged["purged_document_ids"])
        self.assertFalse(stored_path.exists())
        with connect(self.db_path) as conn:
            row = conn.execute("SELECT purged_at FROM ingested_documents WHERE id = ?", (receipt_id,)).fetchone()
        self.assertIsNotNone(row["purged_at"])

    def test_05_missing_evidence_reminders_use_evidence_only(self) -> None:
        self.ingest("contract", upload_id="m-1")
        reminders = recall_service.missing_evidence_reminders(
            role="agent", tenant_id=TENANT, db_path=self.db_path
        )
        self.assertEqual(len(reminders), 1)
        self.assertEqual(reminders[0]["missing_types"], ["purchase_order", "invoice", "payment_receipt"])
        self.assertIn("采购订单", reminders[0]["message"])
        self.assertNotIn("未付款", reminders[0]["message"])

    def test_06_100_concurrent_distinct_uploads_never_lost(self) -> None:
        source = self.source_file("same-contract.pdf", content="a" * 2000)
        barrier = __import__("threading").Barrier(100)

        def ingest(index: int):
            barrier.wait(timeout=15)
            return self.ingest(
                "contract",
                upload_id=f"concurrent-{index:03d}",
                supplier="并发供应商",
                source_file=source,
                model="MODEL-X",
                amount=100.0,
                purchase_date="2026-04-17",
                contract_number=f"HT-{index:03d}",
            )

        with ThreadPoolExecutor(max_workers=100) as pool:
            results = list(pool.map(ingest, range(100)))
        self.assertTrue(all(item["created"] for item in results))
        with connect(self.db_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM ingested_documents").fetchone()[0]
        self.assertEqual(count, 100)

    def test_07_same_type_is_not_silently_merged_without_strong_key(self) -> None:
        self.ingest("contract", upload_id="v-1", contract_number="OLD-NUMBER")
        self.ingest("contract", upload_id="v-2", contract_number="NEW-NUMBER")
        overview = self.overview("示例供应商甲（合成）")
        self.assertEqual(len(overview["projects"]), 2)
        self.assertEqual(sum(len(project["documents"]) for project in overview["projects"]), 2)
        self.assertEqual(overview["completed_cooperation_count"], 0)

    def test_08_agent_is_supplier_scoped_chat_and_deduplicates_reminders(self) -> None:
        # One complete project and one incomplete project for supplier A.
        self.ingest("contract", upload_id="a1", supplier="甲电子", contract_number="A-1")
        self.ingest("purchase_order", upload_id="a2", supplier="甲电子", contract_number="A-1")
        self.ingest("invoice", upload_id="a3", supplier="甲电子", contract_number="A-1")
        self.ingest(
            "payment_receipt",
            upload_id="a4",
            supplier="甲电子",
            payment_date="2026-04-18",
            payer_account="TEST-PAYER-0001",
            payee_account="TEST-PAYEE-0001",
            receipt_key="A-TXN-001",
        )
        self.ingest(
            "contract",
            upload_id="a5",
            supplier="甲电子",
            model="GD32F103RET6",
            amount=5184.0,
            purchase_date="2026-01-05",
            contract_number="A-2",
        )
        # Another supplier must never appear in A's answers.
        self.ingest("contract", upload_id="b1", supplier="乙电子", contract_number="B-1")

        sent: list[str] = []

        async def capture(text: str):
            sent.append(text)
            return {"status": "sent", "detail": "local-test", "webhook": "redacted"}

        no_supplier = asyncio.run(
            recall_agent.chat(
                "查看最近合同和缺什么材料",
                role="finance",
                db_path=self.db_path,
                use_model=False,
                reminder_sender=capture,
                tenant_id=TENANT,
            )
        )
        self.assertEqual(no_supplier["status"], "clarification_required")
        self.assertEqual(sent, [])

        contracts = asyncio.run(
            recall_agent.chat(
                "查看合同资料",
                role="finance",
                supplier_name="甲电子",
                db_path=self.db_path,
                use_model=False,
                reminder_sender=capture,
                tenant_id=TENANT,
            )
        )
        self.assertEqual(contracts["status"], "answered")
        self.assertEqual(len(contracts["sections"]["contracts"]), 2)
        self.assertEqual(len(contracts["sections"]["electronic_documents"]), 0)
        self.assertNotIn("乙电子", json.dumps(contracts, ensure_ascii=False))
        self.assertNotIn("TEST-PAYER-0001", json.dumps(contracts, ensure_ascii=False))
        agents = {item["agent"] for item in contracts["trace"]}
        self.assertTrue({"main_agent", "contract_subagent", "electronic_subagent", "workflow"}.issubset(agents))
        self.assertEqual(len(sent), 1)
        self.assertIn("甲电子", sent[0])
        self.assertIn("缺少", sent[0])
        self.assertNotIn("TEST-PAYER-0001", sent[0])

        # Same project/missing set within 24h must not send another reminder.
        second = asyncio.run(
            recall_agent.chat(
                "查看电子单和缺什么",
                role="finance",
                supplier_name="甲电子",
                db_path=self.db_path,
                use_model=False,
                reminder_sender=capture,
                tenant_id=TENANT,
            )
        )
        self.assertEqual(second["status"], "answered")
        self.assertGreaterEqual(len(second["sections"]["electronic_documents"]), 1)
        self.assertTrue(second["sections"]["missing_evidence"])
        self.assertEqual(len(sent), 1)

        count = asyncio.run(
            recall_agent.chat(
                "我们合作了多少次",
                role="finance",
                supplier_name="甲电子",
                db_path=self.db_path,
                use_model=False,
                reminder_sender=capture,
                tenant_id=TENANT,
            )
        )
        self.assertEqual(count["completed_cooperation_count"], 1)
        self.assertEqual(count["incomplete_project_count"], 1)

        payment_only = asyncio.run(
            recall_agent.chat(
                "查看付款账户和付款时间",
                role="finance",
                supplier_name="甲电子",
                db_path=self.db_path,
                use_model=False,
                reminder_sender=capture,
                tenant_id=TENANT,
            )
        )
        payment_docs = payment_only["sections"]["electronic_documents"]
        self.assertTrue(payment_docs)
        self.assertTrue(all(doc["document_type"] == "payment_receipt" for doc in payment_docs))
        self.assertNotIn("TEST-PAYER-0001", json.dumps(payment_only, ensure_ascii=False))

    def test_09_model_candidate_must_preserve_counts_missing_labels_and_scope(self) -> None:
        cooperation = {"completed_cooperation_count": 1}
        reminders = [{"missing_labels": ["采购订单", "增值税发票", "付款电子回单"]}]
        candidate = "合作次数：1次\n缺失材料：采购订单、增值税发票、付款电子回单"
        self.assertTrue(
            recall_agent._model_answer_is_safe(candidate, cooperation, reminders, ["乙电子"])
        )
        self.assertFalse(
            recall_agent._model_answer_is_safe(candidate + " 乙电子", cooperation, reminders, ["乙电子"])
        )
        self.assertFalse(
            recall_agent._model_answer_is_safe("缺失采购订单、增值税发票、付款电子回单", cooperation, reminders, [])
        )

    def test_10_general_chat_works_without_forcing_supplier(self) -> None:
        self.ingest("contract", upload_id="chat-1", supplier="甲电子")
        hello = asyncio.run(
            recall_agent.chat("你好", role="finance", db_path=self.db_path, use_model=False, tenant_id=TENANT)
        )
        who = asyncio.run(
            recall_agent.chat("你是谁呢", role="finance", db_path=self.db_path, use_model=False, tenant_id=TENANT)
        )
        thanks = asyncio.run(
            recall_agent.chat("谢谢你", role="finance", db_path=self.db_path, use_model=False, tenant_id=TENANT)
        )
        self.assertEqual(hello["status"], "answered")
        self.assertIn("本地合同召回助手", hello["answer"])
        self.assertNotIn("请先指定", hello["answer"])
        self.assertIn("主 Agent", who["answer"])
        self.assertIn("两个只读子 Agent", who["answer"])
        self.assertIn("不客气", thanks["answer"])
        business = asyncio.run(
            recall_agent.chat("查看合同", role="finance", db_path=self.db_path, use_model=False, tenant_id=TENANT)
        )
        self.assertEqual(business["status"], "clarification_required")
        small_talk = asyncio.run(
            recall_agent.chat("讲个笑话", role="finance", db_path=self.db_path, use_model=False, tenant_id=TENANT)
        )
        self.assertEqual(small_talk["status"], "answered")
        self.assertNotIn("请先指定", small_talk["answer"])
        matched, _ = recall_agent._match_supplier(
            "查一下示例供应商甲的合作次数",
            [{"supplier_name": "示例供应商甲（合成）"}],
        )
        self.assertIsNotNone(matched)
        self.assertEqual(matched["supplier_name"], "示例供应商甲（合成）")

    def test_11_response_cache_hits_safely_and_invalidates_on_db_change(self) -> None:
        recall_agent.clear_response_cache()
        before = recall_agent._database_cache_token(self.db_path)
        self.ingest("contract", upload_id="cache-1", supplier="甲电子")
        after = recall_agent._database_cache_token(self.db_path)
        self.assertNotEqual(before, after)

        key = ("unit-cache-key",)
        response = {"status": "answered", "supplier_name": "甲电子", "answer": "缓存答案"}
        recall_agent._response_cache_put(key, response)
        first = recall_agent._response_cache_get(key)
        self.assertEqual(first["answer"], "缓存答案")
        first["answer"] = "外部修改"
        second = recall_agent._response_cache_get(key)
        self.assertEqual(second["answer"], "缓存答案")
        recall_agent.clear_response_cache()
        self.assertIsNone(recall_agent._response_cache_get(key))


class RecallApiPrototypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api_dir = TEST_DATA / "api"
        cls.api_dir.mkdir(parents=True, exist_ok=True)
        cls.db_path = TEST_DATA / "contracts.sqlite3"
        for suffix in ("", "-wal", "-shm"):
            Path(str(cls.db_path) + suffix).unlink(missing_ok=True)
        recall_store.init_recall_db(cls.db_path)
        source_dir = cls.api_dir / "sources"
        source_dir.mkdir(parents=True, exist_ok=True)
        supplier = "接口测试供应商"
        common = {
            "model": "STM32F429IGT6",
            "amount": 27600.0,
            "purchase_date": "2026-04-17",
            "contract_number": "API-HT-001",
        }
        base = source_dir / "base.pdf"
        base.write_bytes(b"%PDF-1.4\napi-demo\n%%EOF\n")
        for index, doc_type in enumerate(("contract", "purchase_order", "invoice"), start=1):
            recall_store.process_feishu_event(
                {
                    "upload_id": f"api-{index}",
                    "filename": f"{doc_type}.pdf",
                    "local_source_path": str(base),
                    "source_message_id": f"om_api_{index}",
                    "source_file_key": f"file_api_{index}",
                    "source_chat_id": "oc_api",
                    "source_sender": "api-test",
                },
                extraction_payload(doc_type, supplier, **common),
                tenant_id=TENANT,
                db_path=cls.db_path,
                storage_dir=TEST_DATA / "recall" / "documents",
            )
        recall_store.process_feishu_event(
            {
                "upload_id": "api-4",
                "filename": "payment_receipt.pdf",
                "local_source_path": str(base),
                "source_message_id": "om_api_4",
                "source_file_key": "file_api_4",
                "source_chat_id": "oc_api",
                "source_sender": "api-test",
            },
            extraction_payload(
                "payment_receipt",
                supplier,
                **common,
                payment_date="2026-04-18",
                payer_account="TEST-PAYER-0001",
                payee_account="TEST-PAYEE-0001",
                receipt_key="API-TXN-001",
            ),
            tenant_id=TENANT,
            db_path=cls.db_path,
            storage_dir=TEST_DATA / "recall" / "documents",
        )

    def setUp(self) -> None:
        from fastapi.testclient import TestClient
        from app.web import app

        self.client = TestClient(app)

    def test_api_roles_search_masking_and_windows(self) -> None:
        denied = self.client.get(
            "/api/recall/search",
            params={"supplier_name": "接口测试供应商"},
            headers={"X-Recall-Role": "employee"},
        )
        self.assertEqual(denied.status_code, 403)

        response = self.client.get(
            "/api/recall/search",
            params={"supplier_name": "接口测试供应商", "product_model": "stm32f429"},
            headers={"X-Recall-Role": "finance"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertTrue(data["found"])
        self.assertEqual(data["completed_cooperation_count"], 1)
        serialized = json.dumps(data, ensure_ascii=False)
        self.assertNotIn("TEST-PAYER-0001", serialized)
        self.assertIn(recall_service.mask_account("TEST-PAYER-0001"), serialized)

        answer = self.client.get(
            "/api/recall/cooperation",
            params={"supplier_name": "接口测试供应商"},
            headers={"X-Recall-Role": "finance"},
        )
        self.assertEqual(answer.status_code, 200)
        self.assertEqual(answer.json()["completed_cooperation_count"], 1)

        contracts = self.client.get(
            "/api/recall/windows/contracts",
            params={"supplier_name": "接口测试供应商"},
            headers={"X-Recall-Role": "finance"},
        )
        self.assertEqual(contracts.status_code, 200)
        self.assertEqual(len(contracts.json()["items"]), 1)

        page = self.client.get("/recall")
        self.assertEqual(page.status_code, 200)
        for label in ("Agent 数字智能", "检索证据", "自动入库", "合同库", "电子单据", "付款信息留底", "移除回收区", "审计"):
            self.assertIn(label, page.text)
        self.assertNotIn("页面供应商视图", page.text)

    def test_api_account_reveal_remove_restore_audit(self) -> None:
        search = self.client.get(
            "/api/recall/search",
            params={"supplier_name": "接口测试供应商"},
            headers={"X-Recall-Role": "finance"},
        ).json()
        docs = search["projects"][0]["documents"]
        receipt = next(doc for doc in docs if doc["document_type"] == "payment_receipt")
        document_id = receipt["id"]

        denied = self.client.post(
            f"/api/recall/documents/{document_id}/reveal-account",
            json={"action": "view"},
            headers={"X-Recall-Role": "employee"},
        )
        self.assertEqual(denied.status_code, 403)

        revealed = self.client.post(
            f"/api/recall/documents/{document_id}/reveal-account",
            json={"action": "copy"},
            headers={"X-Recall-Role": "finance"},
        )
        self.assertEqual(revealed.status_code, 200, revealed.text)
        self.assertEqual(revealed.json()["payer_account"], "TEST-PAYER-0001")

        removed = self.client.post(
            f"/api/recall/documents/{document_id}/remove",
            json={"reason": "接口测试移除"},
            headers={"X-Recall-Role": "finance"},
        )
        self.assertEqual(removed.status_code, 200, removed.text)
        recycle = self.client.get(
            "/api/recall/windows/recycle",
            headers={"X-Recall-Role": "finance"},
        )
        self.assertEqual(len(recycle.json()["items"]), 1)

        finance_restore = self.client.post(
            f"/api/recall/documents/{document_id}/restore",
            headers={"X-Recall-Role": "finance"},
        )
        self.assertEqual(finance_restore.status_code, 200, finance_restore.text)
        self.client.post(
            f"/api/recall/documents/{document_id}/remove",
            json={"reason": "boss 恢复测试"},
            headers={"X-Recall-Role": "finance"},
        )
        boss_restore = self.client.post(
            f"/api/recall/documents/{document_id}/restore",
            headers={"X-Recall-Role": "boss"},
        )
        self.assertEqual(boss_restore.status_code, 200, boss_restore.text)

        audit = self.client.get(
            "/api/recall/windows/audit",
            headers={"X-Recall-Role": "boss"},
        )
        event_types = {item["event_type"] for item in audit.json()["items"]}
        self.assertIn("recall_payment_account_copied", event_types)
        self.assertIn("recall_document_removed", event_types)
        self.assertIn("recall_document_restored", event_types)

    def test_api_agent_chat_and_model_status_permissions(self) -> None:
        denied = self.client.post(
            "/api/recall/agent/chat",
            json={"message": "查看接口测试供应商合同"},
            headers={"X-Recall-Role": "employee"},
        )
        self.assertEqual(denied.status_code, 403)
        response = self.client.post(
            "/api/recall/agent/chat",
            json={"message": "查看接口测试供应商合作和合同"},
            headers={"X-Recall-Role": "finance"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["status"], "answered")
        self.assertEqual(data["supplier_name"], "接口测试供应商")
        self.assertEqual(data["completed_cooperation_count"], 1)
        self.assertEqual(len(data["sections"]["contracts"]), 1)
        self.assertTrue({"main_agent", "contract_subagent", "electronic_subagent"}.issubset(
            {item["agent"] for item in data["trace"]}
        ))
        status = self.client.get(
            "/api/recall/agent/status", headers={"X-Recall-Role": "finance"}
        )
        self.assertEqual(status.status_code, 200)
        self.assertTrue(status.json()["read_only"])
        self.assertTrue(status.json()["strict_supplier_scope"])
        self.assertFalse(status.json()["feishu_ingest_configured"])
        denied_warmup = self.client.post(
            "/api/recall/agent/warmup", headers={"X-Recall-Role": "employee"}
        )
        self.assertEqual(denied_warmup.status_code, 403)

    def test_api_model_and_feishu_settings_are_clickable_backend_controls(self) -> None:
        denied = self.client.get(
            "/api/recall/settings/model", headers={"X-Recall-Role": "employee"}
        )
        self.assertEqual(denied.status_code, 403)

        model = self.client.get(
            "/api/recall/settings/model", headers={"X-Recall-Role": "finance"}
        )
        self.assertEqual(model.status_code, 200, model.text)
        fake_model = TEST_DATA / "fake-model"
        fake_model.mkdir(parents=True, exist_ok=True)
        (fake_model / "config.json").write_text("{}", encoding="utf-8")

        configured_response = self.client.post(
            "/api/recall/settings/model",
            json={
                "model_id": "test/fake-model",
                "model_path": str(fake_model),
                "load_4bit": True,
                "reload": False,
            },
            headers={"X-Recall-Role": "finance"},
        )
        self.assertEqual(configured_response.status_code, 200, configured_response.text)
        self.assertEqual(configured_response.json()["status"], "configured")
        after = self.client.get(
            "/api/recall/settings/model", headers={"X-Recall-Role": "finance"}
        ).json()
        self.assertTrue(after["available"])
        self.assertTrue(any(item["model_path"] == str(fake_model.resolve()) for item in after["available"]))

        reminder = self.client.get(
            "/api/recall/settings/feishu/reminder",
            headers={"X-Recall-Role": "boss"},
        )
        self.assertEqual(reminder.status_code, 200)
        self.assertFalse(reminder.json()["configured"])

        invalid_reminder = self.client.put(
            "/api/recall/settings/feishu/reminder",
            json={"webhook_url": "not-a-url"},
            headers={"X-Recall-Role": "boss"},
        )
        self.assertEqual(invalid_reminder.status_code, 400)

        saved_reminder = self.client.put(
            "/api/recall/settings/feishu/reminder",
            json={"webhook_url": "https://example.invalid/hook/TEST-HOOK-ONLY"},
            headers={"X-Recall-Role": "boss"},
        )
        self.assertEqual(saved_reminder.status_code, 200, saved_reminder.text)
        self.assertTrue(saved_reminder.json()["configured"])
        self.assertNotIn("TEST-HOOK-ONLY", json.dumps(saved_reminder.json(), ensure_ascii=False))
        cleared = self.client.delete(
            "/api/recall/settings/feishu/reminder",
            headers={"X-Recall-Role": "boss"},
        )
        self.assertFalse(cleared.json()["configured"])

        ingest = self.client.put(
            "/api/recall/settings/feishu/ingest",
            json={"app_id": "TEST_APP_ID", "app_secret": "TEST_APP_SECRET"},
            headers={"X-Recall-Role": "finance"},
        )
        self.assertEqual(ingest.status_code, 200, ingest.text)
        ingest_data = ingest.json()
        self.assertTrue(ingest_data["credentials_saved"])
        self.assertFalse(ingest_data["connected"])
        self.assertNotIn("TEST_APP_SECRET", json.dumps(ingest_data, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
