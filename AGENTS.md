# doki-rag-mcp 仓库规则

本仓库是 **Doki RAG 只读检索 MCP 核心服务**（独立于 `Doki-assistant-v2` 的数据面/检索面），供 Doki 工作台及任意外部 Agent Harness（Codex、Claude Code、DeepSeek Harness、Antigravity、Cursor 等）通过 MCP 协议调用。

**所有参与开发的智能体在修改任何文件前，必须先通读本文件、[`docs/DEV.md`](docs/DEV.md) 与 [`contracts/`](contracts/)。**

## 1. 不可突破的架构红线

1. **零代码耦合 Doki 后端**：
   - 严禁 `import app.*`、严禁把 `Doki-Assistant/backend` 加入 `sys.path`、严禁引入 FastAPI / SQLAlchemy / LangChain 等重型框架。
   - 与 Doki 控制面之间的唯一契约是 [`contracts/rag_projection_storage_v1.json`](contracts/rag_projection_storage_v1.json)。
2. **严格只读数据面**：
   - MySQL 连接**只允许执行 `SELECT`**（建议开启只读事务 `SET TRANSACTION READ ONLY`），严禁执行 `INSERT` / `UPDATE` / `DELETE` / DDL。
   - Chroma 连接**只允许 `get_collection()`**，严禁 `create_collection()` / `get_or_create_collection()` / `add()` / `upsert()` / `delete()`。
   - 严禁修改主机 MySQL 全局只读设置，严禁重启或修改本机 `new-api` 服务。
3. **Owner 隔离硬边界（防越权）**：
   - 对外暴露的 MCP 工具入参**绝不允许由 LLM 自由传入任意 `user_id`**。
   - 外部 Harness 调用通过启动环境变量 `DOKI_RAG_OWNER_ID` 绑定单一 owner；内部多用户宿主（如 Doki）仅可通过受信任宿主上下文/内部认证机制注入 owner，且每次查询必须校验 MySQL `owner_scope_id` 与 Chroma `e5_owner` / `user_id` 三重一致。
4. **回环地址绕过系统代理**：
   - 所有指向 `127.0.0.1`、`localhost`、`::1` 的 HTTP 请求（Embedding / HyDE / 摘要 LLM）必须设置 `trust_env=False`，避免被系统代理拦截。
5. **敏感信息零提交**：
   - 严禁将 `.env`、数据库密码、API Key、本机私有路径（如 `E:\AI\...`）硬编码进源码或提交到 Git。

## 2. 多智能体并行协作规则

1. **严格遵守文件白名单**：并行执行时（参见 [`docs/DEV.md`](docs/DEV.md) 第 6 节的 Workstream 划分 W1–W5），每个智能体**只能修改分配给自己的文件白名单**，严禁越界修改公共契约或其他 Workstream 的文件。
2. **契约优先**：若实现过程中发现 [`contracts/rag_projection_storage_v1.json`](contracts/rag_projection_storage_v1.json) 或 [`contracts/mcp_tools_v1.json`](contracts/mcp_tools_v1.json) 存在缺漏，必须先向总控报告，由总控统一修订契约后再继续。
3. **提交与推送边界**：
   - 提交采用 Conventional Commits（`feat(<scope>): ...`、`fix(<scope>): ...`、`test: ...`、`docs: ...`、`chore: ...`）。
   - 智能体默认只做本地验证与本地提交，**严禁未经用户明确授权执行 `git push`**。

## 3. 提交前必跑门禁

```powershell
uv lock --check
uv run --frozen ruff check src tests
uv run --frozen pytest -p no:cacheprovider
git diff --check
```
