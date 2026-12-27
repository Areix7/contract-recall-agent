from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, Depends, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates

from . import feishu, recall_agent, recall_ingest, recall_retrieval, recall_service, recall_store
from .config import ROOT, TENANT_ID

router = APIRouter()
templates = Jinja2Templates(directory=str(ROOT / "templates"))
recall_store.init_recall_db()

ALLOWED_HUMAN_ROLES = {"employee", "finance", "boss"}


def get_recall_role(x_recall_role: str | None = Header(default="employee", alias="X-Recall-Role")) -> str:
    role = (x_recall_role or "employee").strip().lower()
    if role not in ALLOWED_HUMAN_ROLES:
        raise HTTPException(status_code=403, detail=f"Unsupported recall role: {role}")
    return role


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, recall_service.RecallPermissionError):
        return HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, (ValueError, FileNotFoundError)):
        return HTTPException(status_code=404 if "not_found" in str(exc) else 400, detail=str(exc))
    return HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


def _require_settings_role(role: str) -> None:
    if role not in {"finance", "boss"}:
        raise HTTPException(status_code=403, detail="finance or boss role required")


@router.get("/recall", response_class=HTMLResponse)
async def recall_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="recall.html",
        context={"tenant_id": TENANT_ID},
    )


@router.get("/api/recall/suppliers")
async def api_recall_suppliers(role: str = Depends(get_recall_role)) -> dict[str, Any]:
    try:
        return {"items": recall_service.list_suppliers(role=role)}
    except Exception as exc:
        raise _http_error(exc)


@router.post("/api/recall/agent/chat")
async def api_recall_agent_chat(
    payload: dict[str, Any] = Body(...),
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    try:
        history = payload.get("history")
        return await recall_agent.chat(
            str(payload.get("message") or ""),
            role=role,
            supplier_name=payload.get("supplier_name") or None,
            history=history if isinstance(history, list) else [],
        )
    except Exception as exc:
        raise _http_error(exc)


@router.get("/api/recall/agent/status")
async def api_recall_agent_status(role: str = Depends(get_recall_role)) -> dict[str, Any]:
    if role not in {"finance", "boss"}:
        raise HTTPException(status_code=403, detail="finance or boss role required")
    return {**recall_agent.status(), "retrieval": recall_retrieval.retrieval_status()}


@router.post("/api/recall/upload")
async def api_recall_upload(
    file: UploadFile = File(...),
    upload_id: str | None = Form(default=None),
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    try:
        content = await file.read()
        return await recall_ingest.ingest_uploaded_pdf(
            content=content,
            filename=file.filename or "document.pdf",
            role=role,
            upload_id=upload_id,
        )
    except Exception as exc:
        raise _http_error(exc)


@router.get("/api/recall/retrieval/status")
async def api_recall_retrieval_status(role: str = Depends(get_recall_role)) -> dict[str, Any]:
    if role not in {"finance", "boss"}:
        raise HTTPException(status_code=403, detail="finance or boss role required")
    return recall_retrieval.retrieval_status()


@router.post("/api/recall/retrieval/evidence")
async def api_recall_retrieval_evidence(
    payload: dict[str, Any] = Body(...),
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    if role not in {"finance", "boss"}:
        raise HTTPException(status_code=403, detail="finance or boss role required")
    try:
        return await recall_retrieval.build_evidence_package(
            str(payload.get("message") or payload.get("query") or ""),
            str(payload.get("supplier_name") or ""),
            role=role,
            use_sag2=payload.get("use_sag2"),
        )
    except Exception as exc:
        raise _http_error(exc)


@router.post("/api/recall/agent/warmup")
async def api_recall_agent_warmup(role: str = Depends(get_recall_role)) -> dict[str, Any]:
    try:
        return await recall_agent.warmup_model(role)
    except Exception as exc:
        raise _http_error(exc)


@router.get("/api/recall/settings/model")
async def api_get_model_settings(role: str = Depends(get_recall_role)) -> dict[str, Any]:
    _require_settings_role(role)
    return recall_agent.model_settings_view()


@router.post("/api/recall/settings/model")
async def api_update_model_settings(
    payload: dict[str, Any] = Body(...),
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    _require_settings_role(role)
    return await recall_agent.configure_model(
        role,
        model_id=str(payload.get("model_id") or "").strip(),
        model_path=str(payload.get("model_path") or "").strip(),
        load_4bit=bool(payload.get("load_4bit", True)),
        reload=bool(payload.get("reload", True)),
    )


@router.post("/api/recall/settings/model/reload")
async def api_reload_model(
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    _require_settings_role(role)
    return await recall_agent.reload_model(role)


@router.get("/api/recall/settings/feishu/reminder")
async def api_get_feishu_reminder_settings(
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    _require_settings_role(role)
    return feishu.public_reminder_settings()


@router.put("/api/recall/settings/feishu/reminder")
async def api_save_feishu_reminder_settings(
    payload: dict[str, Any] = Body(...),
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    _require_settings_role(role)
    try:
        return feishu.save_reminder_settings(str(payload.get("webhook_url") or ""))
    except Exception as exc:
        raise _http_error(exc)


@router.delete("/api/recall/settings/feishu/reminder")
async def api_clear_feishu_reminder_settings(
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    _require_settings_role(role)
    return feishu.clear_reminder_settings()


@router.post("/api/recall/settings/feishu/reminder/test")
async def api_test_feishu_reminder(
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    _require_settings_role(role)
    text = "【合同召回台】飞书提醒通道测试。收到此消息说明 Webhook 可用。"
    return await feishu.send_text_message(text)


@router.get("/api/recall/settings/feishu/ingest")
async def api_get_feishu_ingest_settings(
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    _require_settings_role(role)
    return feishu.public_ingest_settings()


@router.put("/api/recall/settings/feishu/ingest")
async def api_save_feishu_ingest_settings(
    payload: dict[str, Any] = Body(...),
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    _require_settings_role(role)
    return feishu.save_ingest_settings(payload)


@router.post("/api/recall/settings/feishu/ingest/check")
async def api_check_feishu_ingest_settings(
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    _require_settings_role(role)
    return feishu.ingest_status()


@router.get("/api/recall/search")
async def api_recall_search(
    supplier_name: str = Query(..., min_length=1),
    product_model: str = Query(default=""),
    purchase_date: str = Query(default=""),
    payment_date: str = Query(default=""),
    account_keyword: str = Query(default=""),
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    try:
        return recall_service.search_supplier(
            supplier_name,
            role=role,
            product_model=product_model or None,
            purchase_date=purchase_date or None,
            payment_date=payment_date or None,
            account_keyword=account_keyword or None,
        )
    except Exception as exc:
        raise _http_error(exc)


@router.get("/api/recall/cooperation")
async def api_recall_cooperation(
    supplier_name: str = Query(..., min_length=1),
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    try:
        return recall_service.cooperation_answer(supplier_name, role=role)
    except Exception as exc:
        raise _http_error(exc)


@router.get("/api/recall/windows/{window}")
async def api_recall_window(
    window: str,
    supplier_name: str = Query(default=""),
    product_model: str = Query(default=""),
    purchase_date: str = Query(default=""),
    payment_date: str = Query(default=""),
    account_keyword: str = Query(default=""),
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    try:
        return recall_service.list_window(
            window,
            role=role,
            supplier_name=supplier_name or None,
            product_model=product_model or None,
            purchase_date=purchase_date or None,
            payment_date=payment_date or None,
            account_keyword=account_keyword or None,
        )
    except Exception as exc:
        raise _http_error(exc)


@router.get("/api/recall/reminders")
async def api_recall_reminders(role: str = Depends(get_recall_role)) -> dict[str, Any]:
    try:
        return {"items": recall_service.missing_evidence_reminders(role=role)}
    except Exception as exc:
        raise _http_error(exc)


@router.post("/api/recall/documents/{document_id}/reveal-account")
async def api_recall_reveal_account(
    document_id: int,
    payload: dict[str, Any] = Body(default={}),
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    try:
        return recall_service.reveal_payment_accounts(
            document_id,
            role=role,
            action=str(payload.get("action") or "view"),
        )
    except Exception as exc:
        raise _http_error(exc)


@router.post("/api/recall/documents/{document_id}/remove")
async def api_recall_remove(
    document_id: int,
    payload: dict[str, Any] = Body(default={}),
    role: str = Depends(get_recall_role),
) -> dict[str, Any]:
    try:
        return recall_service.remove_document(
            document_id,
            role=role,
            reason=payload.get("reason"),
        )
    except Exception as exc:
        raise _http_error(exc)


@router.post("/api/recall/documents/{document_id}/restore")
async def api_recall_restore(document_id: int, role: str = Depends(get_recall_role)) -> dict[str, Any]:
    try:
        return recall_service.restore_document(document_id, role=role)
    except Exception as exc:
        raise _http_error(exc)


@router.get("/api/recall/documents/{document_id}/file")
async def api_recall_file(document_id: int, role: str = Depends(get_recall_role)) -> FileResponse:
    try:
        path = recall_service.get_document_file(document_id, role=role)
        return FileResponse(path=str(path), media_type="application/pdf", filename=path.name)
    except Exception as exc:
        raise _http_error(exc)
