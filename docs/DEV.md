# doki-rag-mcp 开发与多智能体执行指南（DEV）

本文档是 **`doki-rag-mcp`** 的唯一开发规格书与多智能体并行拆包指南。所有参与执行的智能体必须严格遵循本规格、[`AGENTS.md`](../AGENTS.md) 及 [`contracts/`](../contracts/) 中的冻结契约。

---

## 1. 定位与边界

- **控制面（Doki 工作台 / `Doki-assistant-v2`）**：负责上传文档、PDF 多模态解析、切片与检索参数配置、索引任务调度、写入 MySQL 事实与构建 Chroma 投影。
- **检索面（本仓库 / `doki-rag-mcp`）**：
  - **独立 Python 包、独立 `.venv`、零 `import app.*`**：即使 Doki 控制面停服、重构或依赖损坏，本服务仍能独立运行。
  - **严格只读数据面**：只做 MySQL `SELECT` 与 Chroma `get_collection()`，绝不创建/修改任何表或向量集合。
  - **多 Harness 复用**：同时服务 Doki Agent 及任意外部 Harness（Codex、Claude Code、DeepSeek Harness、Antigravity、Cursor 等），支持 `stdio` 与 `streamable-http` 双传输。

---

## 2. 技术栈与轻量化依赖

- **Python**：3.12（`uv` 管理依赖与锁文件）
- **核心运行依赖（严禁引入 FastAPI / SQLAlchemy / LangChain / Django）**：
  - `mcp>=1.20.0`（FastMCP 协议层，支持 `stdio` 与 `streamable-http`）
  - `pydantic>=2.10.0`（配置与契约模型校验）
  - `httpx>=0.28.0`（Embedding / HyDE / 摘要 HTTP 客户端，支持回环绕过代理）
  - `pymysql>=1.1.0`（轻量纯只读 MySQL 查询）
  - `chromadb>=1.0.0`（只读 Chroma PersistentClient）
  - `rank-bm25>=0.2.2`（本地 BM25 词法打分）
  - `python-dotenv>=1.0.0`（可选 `.env` 加载）
- **可选扩展依赖（`[project.optional-dependencies]`）**：
  - `rerank = ["sentence-transformers>=3.0.0"]`（仅开启本地 CrossEncoder 重排时懒加载）
  - `dev = ["pytest>=8.0.0", "pytest-asyncio>=0.24.0", "ruff>=0.8.0"]`

---

## 3. 目标仓库目录结构

```text
doki-rag-mcp/
├── AGENTS.md
├── README.md
├── .gitignore
├── .env.example
├── pyproject.toml
├── uv.lock
├── contracts/
│   ├── rag_projection_storage_v1.json   # 冻结：MySQL + Chroma 只读存储契约
│   └── mcp_tools_v1.json                # 冻结：5 个 MCP 工具入参/出参契约
├── docs/
│   └── DEV.md                           # 本文件
├── src/
│   └── doki_rag_mcp/
│       ├── __init__.py
│       ├── config.py                    # 环境变量与运行配置（只读不可变）
│       ├── errors.py                    # 统一错误码（严格对齐 storage contract）
│       ├── models.py                    # Chunk / Hit / Snapshot / Response Pydantic 模型
│       ├── sql_snapshot.py              # PyMySQL 只读快照读取与后置一致性复核
│       ├── chroma_reader.py             # Chroma 只读查询、源目录聚合与切片展开
│       ├── embedding_identity.py        # 从建库记录解析并校验查询 Embedding 身份（契约 query_embedding）
│       ├── clients.py                   # Ollama Embedding + 可选 HyDE/摘要 HTTP 客户端（回环绕过代理）
│       ├── reranker.py                  # 可选本地 Reranker 懒加载封装
│       ├── retrieval.py                 # 混合检索编排（向量 + BM25 + 可选 HyDE/Rerank）
│       ├── server.py                    # FastMCP 5 工具注册、Owner 隔离与响应组装
│       └── cli.py                       # `doki-rag-mcp` CLI 入口（stdio / streamable-http）
└── tests/
    ├── factories.py                     # 各测试共用的建库记录构造器
    ├── test_contracts.py                # 契约 JSON 合法性与错误码/工具名一致性测试
    ├── test_embedding_identity.py       # 指纹测试向量、建库记录不一致与不支持取值的 fail-closed 测试
    ├── test_config_and_clients.py       # 配置、回环代理绕过、Ollama digest 校验测试
    ├── test_sql_snapshot.py             # 只读快照读取、缺失/陈旧/漂移 fail-closed 测试
    ├── test_chroma_reader.py            # 只读校验、作用域防越权、源列表与切片展开测试
    ├── test_retrieval.py                # 向量 + BM25 融合、确定性排序、HyDE/Rerank 分支测试
    └── test_mcp_server.py               # 5 个 MCP 工具端到端离线测试（含 Owner 隔离断言）
```

---

## 4. 环境变量规范（`.env.example`）

所有路径与密钥均通过环境变量注入，严禁硬编码私人路径或凭据。查询 Embedding 的 provider、模型、地址、digest 与维度一律取自活跃 generation 的 `rag_artifacts.embedding_config`（见存储契约 `query_embedding`），不读环境变量：

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `DOKI_RAG_OWNER_ID` | *(必填)* | 绑定的唯一用户 UUID（外部 Harness 必填，工具入参不接受 LLM 传入 `user_id`） |
| `MYSQL_HOST` | `127.0.0.1` | Doki 专用 MySQL 地址 |
| `MYSQL_PORT` | `18010` | Doki 专用 MySQL 端口 |
| `MYSQL_USER` | `root` | 建议配置仅具 `SELECT` 权限的只读账号 |
| `MYSQL_PASSWORD` | *(必填)* | 数据库密码 |
| `MYSQL_DATABASE` | `doki_assistant` | 数据库名 |
| `DOKI_CHROMA_PERSIST_DIRECTORY` | *(必填)* | 指向 Doki 已构建的 Chroma 投影目录（与 `E5_CHROMA_PERSIST_DIRECTORY` 对齐）。启动时检查 `chroma.sqlite3`，避免路径错误时初始化空库。 |
| `DOKI_RAG_EMBED_TIMEOUT_SECONDS` | `120` | 查询 Embedding 与 Ollama digest 校验的请求超时 |
| `LLM_TYPE` | `OPENAI_COMPATIBLE` | 仅 `use_hyde=true` 或 `rag_search_and_summarize` 时使用 |
| `OPENAI_COMPATIBLE_BASE_URL` | `http://127.0.0.1:8088/v1` | 摘要 / HyDE 模型地址 |
| `OPENAI_COMPATIBLE_API_KEY` | `""` | 摘要 / HyDE API Key |
| `OPENAI_COMPATIBLE_MODEL_NAME` | `Qwen4-35B-A3B` | 摘要 / HyDE 模型名 |
| `OPENAI_COMPATIBLE_TIMEOUT_SECONDS` | `120` | 摘要 / HyDE 请求超时 |
| `RERANKER_MODEL_PATH` | `""` | 可选本地重排权重路径；为空时 `use_rerank=true` 返回降级或跳过 |
| `DOKI_RAG_TRANSPORT` | `stdio` | `stdio` \| `streamable-http` |
| `DOKI_RAG_HTTP_HOST` | `127.0.0.1` | HTTP 监听地址（默认仅回环，禁止默认 `0.0.0.0`） |
| `DOKI_RAG_HTTP_PORT` | `18090` | HTTP 监听端口 |

---

## 5. 核心模块设计细则

### 5.1 `sql_snapshot.py`（纯只读 MySQL 快照）
- 严格遵循 [`contracts/rag_projection_storage_v1.json`](../contracts/rag_projection_storage_v1.json)：
  1. 每次读取开启 `START TRANSACTION READ ONLY`（读完即 `COMMIT`/`ROLLBACK` 关闭，绝不持有长事务）。
  2. 查询 `rag_user_states WHERE user_id = %s`，若不存在、`status != 'ready'` 或 `source_digest IS NULL`，抛出 `RagProjectionError("rag_rebuild_in_progress")`。
  3. 对 `index_kind IN ('knowledge', 'notes')` 查询 `rag_generation_heads`、`rag_generations`、`rag_artifacts`：
     - 校验 `active_generation_id IS NOT NULL` 且 `staging_generation_id IS NULL`（否则抛出 `rag_generation_missing`）；
     - 校验 `rag_generations.status == 'ready'`、`owner_scope_type == 'user'`、`owner_scope_id == owner`、`index_kind == kind`（否则抛出 `rag_generation_scope_mismatch`）；
     - 注意：**Chroma 使用的 `generation` 值是 `str(rag_generations.id)`（UUID 字符串）**，而非 `rag_generations.generation`（`BigInteger` 序号）；
     - 校验 `rag_artifacts.cleanup_status == 'retained'`、非空 `receipt` JSON 对象（否则 `rag_artifact_missing`）且 `manifest_digest == rag_user_states.source_digest`（否则 `rag_artifact_stale`）。
  4. 提供 `assert_snapshot_current(owner, snapshot)`：在检索结果返回前开启新只读事务重新读取 `rag_user_states (status, revision, query_revision, source_digest)`、`rag_generation_heads (active_generation_id, staging_generation_id, revision)` 与 `rag_artifacts (cleanup_status, manifest_digest)`，任一变化即 fail-closed 抛出 `rag_snapshot_changed`。

### 5.2 `chroma_reader.py`（严格只读 Chroma 投影读取）
- 使用 `chromadb.PersistentClient(path=..., settings=Settings(anonymized_telemetry=False))`。
- **绝不调用 `create_collection` / `get_or_create_collection`**；仅使用 `client.get_collection(name, embedding_function=None)`。
- 打开集合后校验：
  - 集合名严格等于 `f"e5_{kind}_{UUID(generation_id).hex}"`（匹配 `^e5_(knowledge|notes)_[a-f0-9]{32}$`）；
  - 集合 metadata 仅允许精确 4 键 `{"e5_owner": owner, "e5_generation": generation_id, "e5_kind": kind, "e5_format": 1}`（`1` 且非 `bool`）或 legacy 精确 3 键 `{"e5_owner": owner, "e5_generation": generation_id, "e5_kind": kind}`，否则抛出 `chroma_scope_mismatch`。
- 向量查询必须附加 `where={"$and": [{"user_id": owner}, {"generation": generation_id}]}`，距离转分数公式为 `1.0 / (1.0 + max(0.0, float(distance)))`。
- 每条返回切片均校验 `metadata["user_id"] == owner`、`metadata["generation"] == generation_id`、`metadata["chunk_id"] == id`、`metadata["index_kind"] == kind`，否则抛出 `chroma_hit_scope_mismatch`。
- 额外提供：
  - `list_sources(artifacts, kind, keyword, limit)`：聚合返回各文档的 `source_id`、`index_kind`、`title`、`chunk_count`、`source_digest`；
  - `get_source_chunks(artifacts, source_id, index_kind, start_position, limit)`：按 `position` 升序切片返回上下文窗口。

### 5.3 `clients.py`（轻量 HTTP Embedding & LLM 客户端）
- 提供 `is_loopback_url(url)`：判断 `hostname in {"127.0.0.1", "localhost", "::1"}`，回环地址强制 `httpx.Client(trust_env=False)` / `httpx.AsyncClient(trust_env=False)`。
- `build_embedding_client(identity, timeout_seconds=...)`：只按 `embedding_identity` 解析出的建库记录构建 `OllamaEmbeddingClient`，provider 不是 Ollama 时返回 `rag_embedding_unavailable`。
- `OllamaEmbeddingClient`：
  - `verify_model_digest(expected)`：`GET {base_url}/api/tags`，按 `model_name` 或 `model_name:latest` 取第一条匹配；未安装或请求失败返回 `rag_embedding_unavailable`，digest 不同返回 `rag_embedding_changed`；
  - `POST {base_url}/api/embed` 计算向量，校验向量非空且所有分量为有限浮点数（`math.isfinite`）。
- 可选 `OpenAICompatibleChatClient`（用于 `use_hyde=true` 和 `rag_search_and_summarize`）。

### 5.3.1 `embedding_identity.py`（查询 Embedding 身份）
- `resolve_embedding_identity(snapshot)` 按存储契约 `query_embedding.read_side_checks` 的顺序做离线校验：指纹与 `rag_generations.embedding_fingerprint` 一致、knowledge 与 notes 配置一致、键与类型合法、取值受支持、receipt 维度与配置一致、`user_embedding_configs` 未漂移。
- 指纹算法与契约测试向量一致：`sha256(json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))`。

### 5.4 `retrieval.py`（混合检索与降级语义）
- 检索流程：
  1. `sql_snapshot.read_snapshot(owner)` → 获取活跃 `artifacts` 与 `query_config`；
  2. 若 `use_hyde=true`：调用 LLM 生成假设文档作为 `retrieval_query`；
  3. `resolve_embedding_identity(snapshot)` 校验建库记录（空索引也执行）。有切片时，在生成查询向量前后分别调用 `verify_model_digest`，并检查向量长度等于记录的 `dimension`。若请求期间同名模型被替换，丢弃向量并返回 `rag_embedding_changed`。
  4. 按 `include_notes` 与 `source_ids` 过滤，对每个活跃集合执行 Chroma 向量 Top-`3*top_k` 召回；
  5. 若 `use_bm25=true`：对当前 owner 授权切片做 BM25 词法打分，按 `vector_weight * vector_score + (1 - vector_weight) * bm25_score` 融合；
  6. 若 `use_rerank=true`：调用懒加载 Reranker 对候选 Top-`3*top_k` 精排；
  7. 确定性排序：`(-score, index_kind, source_id, position, chunk_id)` 截取 `top_k`；
  8. `sql_snapshot.assert_snapshot_current(owner, snapshot)` 复核一致性；
  9. 记录分阶段耗时 `timing_ms`（`snapshot`、`hyde`、`embed`、`vector`、`bm25`、`rerank`、`total`）。
- 任一预期降级错误（如重建中 `rag_rebuild_in_progress`、快照漂移 `rag_snapshot_changed`）均返回结构化 `{"status": "degraded", "degraded_reason": "<code>", ...}`，不抛未捕获 traceback 给调用方。

### 5.5 `server.py` & `cli.py`（FastMCP 服务与双传输）
- 严格按 [`contracts/mcp_tools_v1.json`](../contracts/mcp_tools_v1.json) 注册 5 个工具并设置 `ToolAnnotations(readOnlyHint=True, destructiveHint=False, ...)`。
- **Owner 解析（v0.1 单 Owner 边界）**：严格从进程级环境变量 `DOKI_RAG_OWNER_ID` 解析，工具参数签名中**不包含 `user_id`**；v0.1 的 `streamable-http` 仅限本机回环地址（`127.0.0.1` / `localhost` / `::1`）单 Owner 运行，禁止在无认证中间件时绑定非回环地址或用于多用户共享。
- CLI 入口 `doki-rag-mcp`：
  - `doki-rag-mcp`（默认 `--transport stdio`）
  - `doki-rag-mcp --transport streamable-http --host 127.0.0.1 --port 18090`

---

## 6. 多智能体并行执行拆包（Workstreams W1–W5）

各智能体使用独立 `git worktree` 或按阶段顺序执行，**严禁跨白名单修改文件**：

| Workstream | 阶段 / 依赖 | 建议执行角色 | 严格文件白名单 | 唯一完成标准 |
| --- | --- | --- | --- | --- |
| **W1：工程骨架与基础类型** | 第 1 步（前置，冻结内部接口基线） | 主控 | `pyproject.toml`, `uv.lock`, `.gitignore`, `.env.example`, `src/doki_rag_mcp/__init__.py`, `src/doki_rag_mcp/config.py`, `src/doki_rag_mcp/errors.py`, `src/doki_rag_mcp/models.py`, `tests/test_contracts.py` | `uv sync --extra dev` 与 `uv run --frozen pytest tests/test_contracts.py` 退出码 `0` |
| **W2：MySQL 只读快照层** | 第 2 步（与 W3/W4 **并行**） | 主力执行（GPT Astra） | `src/doki_rag_mcp/sql_snapshot.py`, `tests/test_sql_snapshot.py` | `uv run --frozen pytest tests/test_sql_snapshot.py` 退出码 `0`（覆盖 ready / building / stale / scope mismatch / snapshot drift / cleanup_status drift） |
| **W3：Chroma 只读读取层** | 第 2 步（与 W2/W4 **并行**） | 主力执行（GPT Astra） | `src/doki_rag_mcp/chroma_reader.py`, `tests/test_chroma_reader.py` | `uv run --frozen pytest tests/test_chroma_reader.py` 退出码 `0`（覆盖只读禁写、精确 4/3 键 metadata、owner/generation UUID 校验、`list_sources`、`get_source_chunks`） |
| **W4：Embedding / LLM 客户端与 Reranker** | 第 2 步（与 W2/W3 **并行**） | 主力/外援执行（GPT Astra / Claude） | `src/doki_rag_mcp/clients.py`, `src/doki_rag_mcp/reranker.py`, `tests/test_config_and_clients.py` | `uv run --frozen pytest tests/test_config_and_clients.py` 退出码 `0`（覆盖回环 `trust_env=False`、分批、乱序 `index`、拒绝 `bool` index） |
| **W5：混合检索编排 + FastMCP Server + CLI** | 第 3 步（W2/W3/W4 合入后） | 主力执行（GPT Astra） | `src/doki_rag_mcp/retrieval.py`, `src/doki_rag_mcp/server.py`, `src/doki_rag_mcp/cli.py`, `tests/test_retrieval.py`, `tests/test_mcp_server.py` | `uv run --frozen ruff check src tests` 与全量 `uv run --frozen pytest -p no:cacheprovider` 退出码 `0` |

> **审阅门禁**：W1 契约落定后及 W5 合入后，由主控并行拉起 **GPT Astra + Step-5** 进行只读交叉审阅（重点核查：零写操作保证、Owner 越权边界、快照一致性与错误处理）。

---

## 7. 外部 Harness 接入配置参考（实现完成后使用）

### 7.1 Doki 工作台（`backend/app/config/mcp.local.yaml`）

```yaml
servers:
  - id: doki_rag_mcp
    label: Doki RAG MCP
    description: Independent read-only hybrid RAG search over Doki knowledge base and notes.
    enabled: true
    transport: stdio
    command: uv
    args:
      - run
      - --project
      - <path-to-doki-rag-mcp>
      - --frozen
      - doki-rag-mcp
    env:
      DOKI_RAG_OWNER_ID: <your-user-uuid>
      DOKI_CHROMA_PERSIST_DIRECTORY: <path-to-chroma-dir>
    allow_tools:
      - rag_search
      - rag_list_sources
      - rag_get_source_chunks
      - rag_search_and_summarize
      - rag_status
    deny_tools: []
    default_risk_level: low
    default_requires_confirmation: false
    timeout_seconds: 120
    max_output_chars: 30000
```

### 7.2 Codex CLI（`~/.codex/config.toml`）

```toml
[mcp_servers.doki_rag]
command = "uv"
args = ["run", "--project", "<path-to-doki-rag-mcp>", "--frozen", "doki-rag-mcp"]
startup_timeout_sec = 30

[mcp_servers.doki_rag.env]
DOKI_RAG_OWNER_ID = "<your-user-uuid>"
DOKI_CHROMA_PERSIST_DIRECTORY = "<path-to-chroma-dir>"
MYSQL_HOST = "127.0.0.1"
MYSQL_PORT = "18010"
MYSQL_DATABASE = "doki_assistant"
```

---

## 8. 验收清单（全部通过方可交付 v0.1.0）

1. **静态与隔离检查**：
   - `uv lock --check`、`uv run --frozen ruff check src tests`、`git diff --check` 全部退出码 `0`；
   - 源码中零 `from app.` / `import app.`、零写 SQL、零 Chroma 写方法调用。
2. **离线自动化测试**：
   - 全部测试文件全绿，覆盖 `contracts/*.json` 契约校验、Owner 隔离、回环绕过代理、Embedding 身份校验、快照漂移 fail-closed 与 5 个 MCP 工具。
3. **本机真实只读联调**：
   - 启动 `doki-mysql` 与建库记录中 `base_url` 指向的 Ollama（已安装记录的模型与 digest），在**不启动 Doki FastAPI/Vite** 的前提下，通过 `doki-rag-mcp` 调用 `rag_status` / `rag_list_sources` / `rag_search` / `rag_get_source_chunks` 验证端到端只读检索，且 `rag_status.embedding.identity_check == "passed"`。
