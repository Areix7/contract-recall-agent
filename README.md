# Contract Recall Agent

本地合同资料召回原型。用于制造业采购合同、采购订单、增值税发票和付款电子回单的读取、检索、合作次数统计与缺失材料检查。

这是一个本地 POC，不是生产系统。项目只读取和解释已入库资料，不执行付款，不做审批，也不判断供应商金融风险。

## Current Scope

已实现：

- 按供应商公司名称召回资料，单次业务查询只允许一个供应商。
- 区分采购合同、采购订单、增值税发票和付款电子回单。
- 统计完整采购项目数量；材料不完整的项目展示但不计入合作次数。
- 查询付款信息和脱敏账户；查看或复制完整账户时写入审计。
- 财务和老板可查看、移除、恢复；员工角色只能提交资料。
- 移除后进入回收区，保留 30 天；财务和老板可恢复。
- 本地多模态模型自由对话，以及合同业务问答。
- 模型目录发现、切换、4-bit 配置和重新加载。
- 飞书提醒 Webhook 配置、替换和测试。
- 飞书收件凭据配置界面。

当前限制：

- 飞书收件长连接客户端尚未实现。页面上的角色切换是原型权限，不是生产认证。
- 模型首次加载和首次全新问答仍受本地 GPU 推理速度限制。
- 数据库、模型权重、本地配置和真实飞书凭据不包含在仓库内。

## Quick Start

需要 Python 3.12 或更高版本。

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

仅启动页面和数据库功能时，不需要下载模型。需要本地模型时，再安装 requirements-ubuntu.txt，并按自己的 CUDA 环境准备 PyTorch。

生成合成演示数据：

    python scripts/seed_synthetic_demo.py --output data

复制配置示例并按本机环境修改路径：

    cp .env.example .env

启动：

    ./run.sh

打开 http://127.0.0.1:8775/recall 。

## Configuration

| 环境变量 | 作用 |
| --- | --- |
| LINKCRUX_APP_HOST | 监听地址，默认 127.0.0.1 |
| LINKCRUX_APP_PORT | 监听端口，默认 8775 |
| LINKCRUX_DATA_DIR | SQLite、证据文件和日志目录 |
| LINKCRUX_DB_PATH | SQLite 文件路径 |
| LINKCRUX_TENANT_ID | 本地租户标识 |
| FEISHU_WEBHOOK_URL | 外发飞书提醒的 Webhook，留空时跳过发送 |
| LINKCRUX_RECALL_AGENT_MODEL_PATH | 本地多模态模型目录 |
| LINKCRUX_RECALL_AGENT_LOAD_4BIT | 是否使用 bitsandbytes 4-bit |
| LINKCRUX_RECALL_AGENT_USE_MODEL | 是否启用本地模型 |

模型权重目录必须包含 config.json。本仓库不附带模型权重。

## Architecture

    Feishu event or synthetic seed
            |
            v
    recall_store.process_feishu_event()
      - upload_id idempotency
      - original file storage
      - SQLite transaction
      - project matching and missing-evidence calculation
            |
            v
    recall_service / recall_agent
      - role checks
      - supplier-scoped reads
      - account masking and audit
      - optional local model answer
            |
            v
    FastAPI + recall.html

详细设计见 docs/DESIGN.md。

## Tests

    python tests/test_recall.py

测试使用临时 SQLite 数据库和合成账号，不依赖模型权重或飞书网络请求。

## Project Layout

    app/                    FastAPI 应用、召回服务、Agent、模型和通知
    templates/              页面模板
    static/vendor/          本地 GSAP 文件
    scripts/seed_synthetic_demo.py
    tests/                  回归测试

## Data and Security

仓库不包含真实合同、发票、回单、账户、飞书凭据或模型权重。data/、.env、test-data/ 和 poc-test-data/ 已加入 .gitignore。

角色通过请求头 X-Recall-Role 模拟，仅用于本地原型，不能替代生产环境的登录、SSO 或 RBAC。

## Third Party

- GSAP 3.15.1：Standard "no charge" license，见 THIRD_PARTY_NOTICES.md。
