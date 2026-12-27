#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "test-data" / "mcp-smoke"
EXPECTED_TOOLS = {
    "get_pipeline_status",
    "list_suppliers",
    "get_supplier_overview",
    "search_supplier",
    "get_missing_evidence",
    "recall_evidence",
    "get_document_metadata",
}
CHILD: subprocess.Popen[str] | None = None


def send(obj: dict) -> None:
    CHILD.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n"); CHILD.stdin.flush()


def request(req_id: int, method: str, params: dict | None = None) -> dict:
    send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})
    assert CHILD is not None and CHILD.stdout is not None
    while True:
        line = CHILD.stdout.readline()
        if not line:
            raise RuntimeError("MCP server closed stdout")
        response = json.loads(line)
        if response.get("id") == req_id:
            if "error" in response:
                raise RuntimeError(str(response["error"]))
            return response


def main() -> int:
    global CHILD
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(PROJECT_ROOT),
            "LINKCRUX_DATA_DIR": str(DATA_DIR),
            "LINKCRUX_DB_PATH": str(DATA_DIR / "contracts.sqlite3"),
            "LINKCRUX_SERVICE_URL": "http://127.0.0.1:8775",
        }
    )
    CHILD = subprocess.Popen(
        [sys.executable, "-m", "app.recall_mcp"],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        request(
            1,
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "verify-recall-mcp", "version": "1.0.0"},
            },
        )
        send({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        response = request(2, "tools/list", {})
        tools = response.get("result", {}).get("tools", [])
        names = {str(item.get("name")) for item in tools}
        if names != EXPECTED_TOOLS:
            raise AssertionError(f"tool mismatch: expected={sorted(EXPECTED_TOOLS)} actual={sorted(names)}")
        forbidden = {"delete", "remove", "write", "update", "payment"}
        if any(any(word in name.lower() for word in forbidden) for name in names):
            raise AssertionError(f"forbidden mutation tool exposed: {sorted(names)}")
        if "--tools-only" in sys.argv:
            print(
                json.dumps(
                    {
                        "tools": sorted(names),
                        "read_only": True,
                        "verified_tool_count": len(names),
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        result = request(3, "tools/call", {"name": "get_pipeline_status", "arguments": {}})
        print(json.dumps(result, ensure_ascii=False))
        return 0
    finally:
        if CHILD is not None:
            CHILD.terminate()
            try:
                CHILD.wait(timeout=5)
            except subprocess.TimeoutExpired:
                CHILD.kill()
                CHILD.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
