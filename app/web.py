from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from . import feishu
from .config import APP_HOST, APP_PORT, ROOT
from .recall_api import router as recall_router


app = FastAPI(
    title="合同召回台",
    description="只读合同资料召回助手：Agent 数字智能、飞书自动入库、回收区与审计。",
    version="1.0.0",
)
app.include_router(recall_router)

STATIC_DIR = ROOT / "static"
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/recall", status_code=307)


@app.get("/api/health")
async def api_health() -> dict[str, object]:
    return {
        "status": "ok",
        "service": "contract-recall-agent",
        "version": "1.0.0",
        "feishu_configured": feishu.webhook_configured(),
    }


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(status_code=204)


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=APP_HOST, port=APP_PORT, log_level="info")


if __name__ == "__main__":
    main()
