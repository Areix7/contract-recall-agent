# Design Notes

## Purpose

系统解决一个明确问题：给定一个供应商公司名称，快速召回它的采购合同、采购订单、增值税发票和付款电子回单，计算完整采购项目数量，指出缺失材料，并给出可核对引用。

系统不执行付款、不做审批、不判断供应商资信。它是本地 FDE 交付 POC，不是网银或正式风控系统。

## Invariants

- 供应商公司名称是主命中键，合同编号只用于展示和搜索。
- 一次业务查询只允许读取一个供应商；Agent 和 MCP 都不能跨供应商查询。
- 同一 `upload_id` 幂等；不同上传不能用内容相似度猜测丢弃。
- 完整项目必须包含 contract、purchase_order、invoice、payment_receipt 四类单据。
- 不完整项目展示但不计入已合作次数。
- 同一供应商、同一 `receipt_key` 的重复付款回单保留上传记录，但不重复计入项目完整性。
- 账户信息在 API、MCP、Agent 回答和引用中一律脱敏；查看/复制完整账户写审计。
- 移除只进入 30 天回收区，不立即删除证据；财务/老板可恢复。
- Agent 与 MCP 只读；自动入库、移除、恢复和状态变化由 Workflow 执行业务逻辑。

## Data Model

SQLite 位于 `data/contracts.sqlite3`：

- `suppliers`：供应商主档，按租户和规范化名称唯一。
- `cooperation_projects`：项目金额、型号、采购/付款日期、状态（complete/incomplete）、缺失类型。
- `ingested_documents`：一次独立上传，包含 `upload_id`、文件 SHA-256、来源、字段证据、项目关联、重复凭证关联、移除与回收字段。
- `recall_field_evidence`：字段值、页码、bbox、置信度、裁剪路径、抽取引擎。
- `recall_reminder_log`：24 小时缺单提醒去重记录。
- `audit_events`：入库、缺证、移除、恢复、账户查看/复制等审计。

字段证据不替代原始 PDF；原始文件位于 `data/recall/documents`。

## Ingestion Flow

`POST /api/recall/upload`：

1. 校验角色、PDF 扩展名、文件头和 25MB 上限。
2. 保存到 `data/uploads`，以 SHA-256 或显式 `upload_id` 做幂等判断。
3. 将 PDF 页面渲染为图片，由 Qwen3-VL-4B-Instruct 主抽取。
4. 确定性校验金额 = 数量 × 单价、单号存在、供应商与金额非空等。
5. 失败时提高 DPI 重试，仍失败才走 RapidOCR 整份兜底。
6. 对干净结构化表单，RapidOCR 作为账户/编号/数值交叉检查；VLM 仍是主抽取，只有可验证差异才纠正并写入审计元数据。
7. 复制原文件到正式证据目录并计算 SHA-256。
8. 单事务写入文档、字段证据、审计；按供应商+金额+型号+日期窗口匹配项目并重算完整性。

飞书事件复用同一 `recall_store.process_feishu_event()`；飞书长连接收件客户端尚未接入。

## Retrieval Flow

`POST /api/recall/retrieval/evidence`：

1. **ACL / 结构化过滤**：按当前角色和单一供应商读取 overview；从问题识别合同号、订单号、发票号、回单号、产品型号与单据类型。
2. **BM25**：中文单字/双字与英文型号混合分词，`rank-bm25 0.2.2` 在供应商范围内召回有限候选（默认 8）。
3. **SAG2**：用官方 `zleap-sag2 0.4.0` 在该供应商候选中建临时 SQLite 索引；本地 Qwen3-VL 作为 scorer 输出 0–1 分，执行有限 hop 重排（默认最多 1 hop）。
4. **Evidence package**：返回结构化过滤命中、BM25 候选、SAG2 候选与分数、trace、引用字段、置信度信号、字段冲突、缺证、版本和耗时。
5. **失败语义**：SAG2 失败时明确标记 `BM25_FALLBACK` 并带错误原因，不能把回退冒充 SAG2 成功。

## Agent Flow

`POST /api/recall/agent/chat`：

1. 主 Agent 识别用户问题与目标供应商；未指定供应商的业务问题返回澄清，不跨库猜测。
2. `contract_subagent` 只读合同与字段证据。
3. `electronic_subagent` 只读订单、发票、付款回单与缺证。
4. Workflow 计算确定性事实：合作次数、项目状态、缺失材料；24 小时去重后处理飞书提醒。
5. 检索工作流构建 evidence package。
6. 本地 Qwen3-VL 基于 facts + evidence 生成自然回答；安全校验不允许改数字、遗漏缺失标签或提及其他供应商。
7. 普通问题走同一本地模型自由对话，不编造合同事实。

## MCP

`app/recall_mcp.py` 提供 stdio JSON-RPC 只读 MCP 服务：

- `get_pipeline_status`
- `list_suppliers`
- `get_supplier_overview`
- `search_supplier`
- `get_missing_evidence`
- `recall_evidence`
- `get_document_metadata`

没有写库、删除、改账户、执行付款工具。`recall_evidence` 在 web 服务可用时通过 HTTP 复用本地模型；服务不可用时不重复加载第二个模型，明确降级到 `sqlite_bm25_fallback`。

## Local Model

- 模型：`Qwen/Qwen3-VL-4B-Instruct`
- 4-bit：bitsandbytes NF4，compute dtype bfloat16
- `use_kernels=False`：避免离线环境寻找 Hugging Face 激活内核
- 加载失败原因会缓存，避免重复读取权重空转
- 模型调用串行锁保护单 GPU；普通对话、业务回答、SAG2 打分共享同一模型与响应缓存

## Permissions

- employee：可上传，不能查询/搜索/移除/恢复。
- finance、boss：查询、查看完整账户（审计）、移除、恢复。
- agent：内部只读角色。
- MCP：内部财务只读角色，账户递归脱敏。

`X-Recall-Role` 只用于本地原型验收，生产环境必须替换为真实认证和 RBAC。

## UI

`templates/recall.html` 包含 8 个窗口：Agent 数字智能、检索证据、自动入库、合同库、电子单据、付款信息留底、移除回收区、审计。页面使用本地 GSAP 与 D 盘 `NotoSansSC-VF.ttf`，不访问外部 CDN。

## Verification

`scripts/generate_validation_dataset.py` 生成 30 份纯图片 PDF：5 个完整项目 × 4 种单据 + 5 个缺证项目 × 2 种单据，共 10 家供应商。

`scripts/run_validation_30.py` 执行：

- 30 次真实 HTTP 上传与 Qwen3-VL 抽取
- 字段级准确率、文档全字段正确率、SQLite 列一致性
- 5/5 完整/缺证项目划分、合作次数
- ACL、供应商隔离、递归账户脱敏
- 移除→回收区→恢复
- 同 upload_id 幂等、重复回单不重复计数
- 审计事件
- BM25、SAG2、完整/缺证/自由/跨供应商 Agent 问答
- 活跃 MCP 7 工具调用

最终验收结果：23/23 项通过，305/305 字段，30/30 文档，VLM 主抽取 30/30，OCR 兜底 0，OCR 交叉校验纠正 31 个账户/数值字段。

## Failure Handling

- 上传失败保留 staging 文件与明确 HTTP 错误，不写半成品数据库记录。
- 单次抽取最多 2 次 VLM 尝试，之后才 OCR 兜底。
- 入库事务失败回滚。
- SAG2 失败明确回退 BM25，不静默伪造成功。
- 缓存键包含数据库文件/WAL 指纹、问题、供应商、模型配置；数据或模型变化自动失效。

## Known Production Gaps

- 真实登录/SSO/RBAC、密钥管理和 HTTPS
- 飞书长连接收件客户端
- 生产级监控、告警、数据库迁移和备份恢复演练
- 真实客户合同替换本地验收资料
