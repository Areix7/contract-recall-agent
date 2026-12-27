# Contract Recall Agent

面向制造业采购场景的本地合同资料召回 POC。它把采购合同、采购订单、增值税发票和付款电子回单抽取成可追溯记录，按供应商隔离查询，并统计已合作次数和缺失材料。

> 项目边界：系统只负责入库、召回和解释留底资料，不执行付款、不做审批，也不判断供应商金融风险。当前的 `X-Recall-Role` 只是本地原型角色头，不替代生产登录、SSO 和真实 RBAC。

## 主要能力

- **本地 PDF 入库**：支持单文件和多文件上传；Qwen3-VL-4B-Instruct 4-bit 作为主抽取模型，确定性规则负责校验，RapidOCR 作为兜底和账户/关键数值交叉检查。
- **可追溯数据**：SQLite 保存供应商、合作项目、单据、字段证据、审计事件和 30 天回收区。
- **幂等与并发**：同一 `upload_id` 重复提交不会重复入库；独立并发上传不丢数据；重复付款电子回单不重复计数。
- **权限与隔离**：员工只能提交，财务和老板可以查询；查询必须锁定一个供应商；供应商之间严格隔离；API 和 MCP 输出中的银行账户递归脱敏。
- **检索与重排**：结构化过滤后进入 BM25，再用官方 `zleap-sag2` 对有限候选重排，返回字段引用、候选分数、冲突、缺失材料和耗时。
- **主从 Agent**：主 Agent 加 `contract_subagent`、`electronic_subagent` 两个只读子 Agent，支持业务查询和普通对话。
- **只读 MCP**：提供 7 个只读工具，不能改库、删除、修改账户或执行付款。
- **本地界面与 Workflow**：FastAPI + GSAP 本地页面、审计、移除/恢复、24 小时缺单提醒去重。飞书 Webhook 仅用于可选的外发提醒，尚未接入群文件入站。

## 系统链路

```text
本地 PDF 上传
        ↓
Qwen3-VL-4B-Instruct 4-bit 主抽取
        ↓
确定性字段校验 + RapidOCR 兜底/交叉检查
        ↓
SQLite + 权限校验 + 供应商隔离 + 账户脱敏
        ↓
结构化过滤 → BM25 候选 → SAG2 有限候选重排
        ↓
证据包：引用字段、分数、冲突、缺失材料、版本与耗时
        ↓
主 Agent + contract_subagent + electronic_subagent
        ↓
FastAPI / GSAP UI / 只读 MCP / 审计 / 回收区 / 缺单提醒
```

飞书 Webhook 是独立的可选外发链路，只发送缺单提醒，不接收群文件。

## 快速开始（Ubuntu 24.04）

已验证环境为 Ubuntu 24.04、Python 3.12.3 和本地 NVIDIA GPU。4-bit 模型依赖 `bitsandbytes`；模型权重不包含在仓库内，请从 [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) 获取，并确保模型目录包含 `config.json`。

```bash
git clone https://github.com/Areix7/contract-recall-agent.git
cd contract-recall-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ubuntu.txt
cp .env.example .env
```

编辑 `.env`，至少设置本地模型目录：

```dotenv
LINKCRUX_RECALL_AGENT_MODEL_ID=Qwen/Qwen3-VL-4B-Instruct
LINKCRUX_RECALL_AGENT_MODEL_PATH=/absolute/path/to/Qwen3-VL-4B-Instruct
LINKCRUX_MODELS_ROOT=/absolute/path/to/models
```

如果 Python 虚拟环境不在仓库的 `.venv/` 下，在 `.env` 中增加 `LINKCRUX_PYTHON=/absolute/path/to/python`。启动后台服务：

```bash
bash scripts/start_service.sh
curl -fsS http://127.0.0.1:8775/api/health
```

浏览器打开 `http://127.0.0.1:8775/recall`。后台日志在 `data/logs/web.log`，PID 在 `data/logs/web.pid`；停止服务可执行：

```bash
kill "$(cat data/logs/web.pid)"
```

如果需要前台运行，直接执行 `./run.sh`。端口、数据目录、模型目录、SAG2 和 OCR 交叉检查都可以在 `.env` 中覆盖。

## 本地 30 份闭环验收

验收数据由仓库脚本生成，用于验证整条链路，不是现实交易合同、发票或付款凭证。保持服务运行，然后执行：

```bash
python scripts/generate_validation_dataset.py --output data/validation_batch_30
python scripts/run_validation_30.py --reset
```

`--reset` 会清空当前活动的 `data/contracts.sqlite3` 和已入库文件目录，再重新执行 30 份纯图片 PDF 上传、VLM/OCR 抽取、SQLite、权限、BM25、SAG2、主从 Agent 和 MCP 验收。生成的数据、报告和截图都在被忽略的 `data/` 中，不会进入 Git。

仓库保存的本次验收记录为：23/23 项检查通过、字段准确率 305/305 = 100%、30/30 份文档全字段正确、7 个只读 MCP 工具通过。完整记录见 [30 份验收与架构复盘](docs/30份验收与架构复盘.md)。

## 测试

```bash
python tests/test_recall.py
python tests/test_retrieval_pipeline.py
python tests/test_hardening.py
python scripts/verify_recall_mcp.py --tools-only
```

回归测试使用被忽略的 `test-data/` 临时目录，不依赖真实飞书网络或线上服务。模型端到端验收由上一节的 `scripts/run_validation_30.py` 单独完成。

## 只读 MCP

MCP 只暴露以下 7 个只读工具：

```text
get_pipeline_status
list_suppliers
get_supplier_overview
search_supplier
get_missing_evidence
recall_evidence
get_document_metadata
```

配置项目级 MCP 时，先复制示例文件，再把里面的 `/absolute/path/...` 替换为当前机器的实际路径：

```bash
cp .codex/config.toml.example .codex/config.toml
python scripts/verify_recall_mcp.py --tools-only
```

本机的 `.codex/config.toml` 已被 `.gitignore` 排除，机器绝对路径不会进入公开仓库。

## 配置

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `LINKCRUX_APP_HOST` | `127.0.0.1` | Web 服务监听地址 |
| `LINKCRUX_APP_PORT` | `8775` | Web 服务端口 |
| `LINKCRUX_DATA_DIR` | `./data` | SQLite、上传文件和日志目录 |
| `LINKCRUX_DB_PATH` | `./data/contracts.sqlite3` | SQLite 文件路径 |
| `LINKCRUX_TENANT_ID` | `linkcrux-demo` | 租户标识 |
| `LINKCRUX_RECALL_AGENT_MODEL_ID` | `Qwen/Qwen3-VL-4B-Instruct` | 主抽取模型 ID |
| `LINKCRUX_RECALL_AGENT_MODEL_PATH` | `./models/Qwen3-VL-4B-Instruct` | 本地模型目录 |
| `LINKCRUX_RECALL_AGENT_LOAD_4BIT` | `1` | 是否使用 4-bit 加载 |
| `LINKCRUX_RECALL_AGENT_USE_MODEL` | `1` | 是否启用本地模型 |
| `LINKCRUX_MODELS_ROOT` | `./models` | 模型扫描根目录 |
| `LINKCRUX_ENABLE_SAG2` | `1` | 是否启用 SAG2 重排 |
| `LINKCRUX_EXTRACTION_OCR_CROSSCHECK` | `1` | 是否启用 OCR 交叉检查 |
| `LINKCRUX_PYTHON` | 自动选择 | `run.sh` 和启动脚本使用的 Python |
| `FEISHU_WEBHOOK_URL` | 空 | 可选的飞书缺单提醒 Webhook |

## 关键源码

- `app/recall_store.py`、`app/database.py`：SQLite Schema、幂等入库、项目匹配、完整性重算、回收区和审计。
- `app/recall_service.py`：角色 ACL、供应商隔离、账户递归脱敏和完整账户查看审计。
- `app/recall_retrieval.py`：结构化过滤、BM25、SAG2 重排和证据包。
- `app/document_extractor.py`、`app/qwen3vl_agent_model.py`：VLM 抽取、确定性校验、OCR 兜底与交叉检查、4-bit 模型加载。
- `app/recall_agent.py`：主 Agent 和两个只读子 Agent。
- `app/recall_mcp.py`：stdio JSON-RPC MCP 只读工具。
- `templates/recall.html`、`static/`：本地页面、动效、中文界面字体和 GSAP 资源。

## 数据与安全边界

- 仓库不包含真实合同、发票、付款回单、银行账户、飞书凭据或模型权重。
- `data/`、`.env`、`test-data/`、`models/`、PDF、图片、日志、缓存和本地 `.codex/config.toml` 已加入 `.gitignore`。
- 银行账号在 SQLite 中作为业务留底保存；API 与 MCP 输出全部递归脱敏。
- 移除操作进入 30 天回收区，文件未被永久删除前可以恢复。
- 当前角色头只用于原型验收，不代表生产认证。
- 飞书群文件自动入库尚未接入；可选 Webhook 仅用于外发缺单提醒。
- 系统不执行付款、不做审批，也不判断供应商资信风险。

## 详细文档

- [系统设计与模块说明](docs/DESIGN.md)
- [30 份验收与架构复盘](docs/30份验收与架构复盘.md)
- [性能优化与缺陷审计复盘](docs/性能优化与缺陷审计复盘.md)
- [第三方依赖声明](THIRD_PARTY_NOTICES.md)
- [问题与反馈](https://github.com/Areix7/contract-recall-agent/issues)

## License

本项目使用 [MIT License](LICENSE)。维护者：[@Areix7](https://github.com/Areix7)。
