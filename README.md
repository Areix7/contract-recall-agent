# Contract Recall Agent

本地合同资料召回系统。面向制造业采购场景，读取采购合同、采购订单、增值税发票和付款电子回单，按供应商隔离召回，统计完整项目合作次数，并指出缺失材料。

这是一个本地可运行 POC。系统只读取、召回和解释留底资料，不执行付款，不做审批，也不判断供应商金融风险。

## Current Scope

已实现：

- 本地 PDF 单文件或多文件上传，Qwen3-VL-4B-Instruct 4-bit 视觉主抽取。
- 确定性字段校验；OCR 作为兜底与账户/关键数值交叉检查，不伪造 VLM 结果。
- SQLite 保存供应商、项目、文档、字段证据、审计事件和 30 天回收区。
- 供应商名称是主命中键，合同编号只展示；单次查询只读取一个供应商。
- 员工只可提交，不能查询；财务和老板可查询、查看脱敏账户、移除和恢复。
- 同一 `upload_id` 幂等；独立并发上传不丢数据；重复付款回单不重复计数。
- 结构化过滤 + BM25 候选召回 + 官方 `zleap-sag2` 有限候选重排。
- 证据包包含候选分数、引用字段、缺失材料、冲突、模型与库版本、耗时。
- 主 Agent + contract_subagent + electronic_subagent；支持自由对话与业务问答。
- MCP 7 个只读工具，不能改库、删除、改账户或执行付款。
- 本地验收页面、真实截图与 Obsidian 复盘；Codex CLI 双子 Agent 编排验收。

当前边界：

- `X-Recall-Role` 是原型角色头，不替代生产登录、SSO 和真实 RBAC。
- 飞书群文件长连接收件尚未接入；本地 PDF 入库与飞书 Webhook 提醒是两条独立链路。
- 模型首次加载与首次全新问答受本地 GPU 速度影响。
- 数据库、模型权重、真实合同和飞书凭据不包含在仓库内。

## Quick Start (Ubuntu 24.04)

```bash
cd /mnt/d/Agent/contract-recall-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ubuntu.txt
cp .env.example .env
bash scripts/start_service.sh
```

打开 `http://127.0.0.1:8775/recall`。

当前机器的已验证环境：

- 项目：`/mnt/d/Agent/contract-recall-agent`
- Python venv：`/mnt/d/qwen2.5-1.5b-instruct/.venv`
- 模型：`/mnt/d/models/Qwen3-VL-4B-Instruct`（4-bit）
- 服务：`127.0.0.1:8775`

模型目录必须包含 `config.json`。模型权重不提交到 Git。

## 30 份真实闭环验收

先生成 30 份纯图片 PDF（5 个完整项目 + 5 个缺证项目，10 家供应商）：

```bash
cd /mnt/d/Agent/contract-recall-agent
/mnt/d/qwen2.5-1.5b-instruct/.venv/bin/python scripts/generate_validation_dataset.py --output data/validation_batch_30
```

清空活动库并完整执行一次验收：

```bash
/mnt/d/qwen2.5-1.5b-instruct/.venv/bin/python scripts/run_validation_30.py --reset
```

只复核已有 30 份数据时不要加 `--reset`。当前最终结果：23/23 检查项通过、字段 305/305 = 100%、文档 30/30 全字段正确。

产物：

- `data/validation_batch_30/verification/validation_report.json`
- `data/validation_batch_30/verification/validation_report.md`
- `data/validation_batch_30/verification/dashboard.html`
- `data/validation_batch_30/verification/mcp_verification.json`

## Architecture

```text
PDF upload / Feishu event
        ↓
Qwen3-VL-4B-Instruct primary extraction
        ↓
deterministic validation + RapidOCR fallback/cross-check
        ↓
SQLite ACL filter (supplier isolation, recursive account masking)
        ↓
BM25 candidates
        ↓
SAG2 finite-candidate rerank (zleap-sag2 + local VLM scorer)
        ↓
evidence package (citations, scores, conflicts, missing evidence)
        ↓
main Agent + contract_subagent + electronic_subagent
        ↓
Workflow audit / 24h reminder dedup / recycle restore
        ↓
FastAPI + GSAP UI + read-only MCP tools
```

主要源码：

- `app/database.py`、`app/recall_store.py`：SQLite Schema、幂等入库、项目匹配、完整性重算、回收区、审计。
- `app/recall_service.py`：角色 ACL、供应商隔离、账户递归脱敏、账户查看审计。
- `app/recall_retrieval.py`：结构化过滤、BM25、SAG2 官方索引调用与证据包。
- `app/qwen3vl_agent_model.py`、`app/document_extractor.py`：4-bit 模型、图像对话、VLM/OCR 抽取。
- `app/recall_mcp.py`：stdio JSON-RPC MCP 只读服务。
- `app/recall_ingest.py`：本地 PDF 上传与自动入库。
- `app/recall_agent.py`：主 Agent 与两个只读子 Agent。
- `templates/recall.html`、`static/fonts/`：本地 GSAP 页面与中文界面字体。

详细设计见 `docs/DESIGN.md`；验收复盘见 `docs/30份验收与架构复盘.md`；优化与缺陷审计见 `docs/性能优化与缺陷审计复盘.md`。

## Read-only MCP Tools

```text
get_pipeline_status
list_suppliers
get_supplier_overview
search_supplier
get_missing_evidence
recall_evidence
get_document_metadata
```

工具只读且强制供应商隔离，账户始终脱敏。项目级配置在 `.codex/config.toml`。

```bash
/mnt/d/qwen2.5-1.5b-instruct/.venv/bin/python scripts/verify_recall_mcp.py --tools-only
```

## Tests

```bash
/mnt/d/qwen2.5-1.5b-instruct/.venv/bin/python tests/test_recall.py
/mnt/d/qwen2.5-1.5b-instruct/.venv/bin/python tests/test_retrieval_pipeline.py
/mnt/d/qwen2.5-1.5b-instruct/.venv/bin/python scripts/verify_recall_mcp.py --tools-only
```

测试使用临时 D 盘目录，不依赖真实飞书网络或线上服务。模型端到端验证由 `scripts/run_validation_30.py` 单独完成。

## Configuration

| 环境变量 | 作用 |
| --- | --- |
| `LINKCRUX_APP_HOST` | 默认 `127.0.0.1` |
| `LINKCRUX_APP_PORT` | 默认 `8775` |
| `LINKCRUX_DATA_DIR` | SQLite、上传、日志目录，必须位于 D 盘 |
| `LINKCRUX_DB_PATH` | SQLite 文件路径 |
| `LINKCRUX_TENANT_ID` | 租户标识 |
| `LINKCRUX_RECALL_AGENT_MODEL_PATH` | 本地模型目录 |
| `LINKCRUX_RECALL_AGENT_LOAD_4BIT` | 是否使用 bitsandbytes 4-bit |
| `LINKCRUX_RECALL_AGENT_USE_MODEL` | 是否启用本地模型 |
| `LINKCRUX_ENABLE_SAG2` | 是否启用 SAG2 重排 |
| `LINKCRUX_EXTRACTION_OCR_CROSSCHECK` | 是否启用 OCR 交叉校验 |
| `FEISHU_WEBHOOK_URL` | 外发缺单提醒 Webhook |

## Data and Security

仓库不包含真实合同、发票、回单、账户、飞书凭据或模型权重。`data/`、`.env`、`test-data/` 和本地缓存已加入 `.gitignore`。

- 银行账号在 SQLite 原文件中用于业务留底，API 与 MCP 输出全部递归脱敏。
- 查看或复制完整账户会写入审计。
- 移除仅进入回收区，不立即删除证据；财务/老板可在 30 天内恢复。
- 本地角色切换只用于原型验收，不代表生产认证。
