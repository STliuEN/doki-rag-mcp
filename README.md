# doki-rag-mcp

**Doki 个人知识库与笔记的独立只读 RAG MCP 核心服务。**

`doki-rag-mcp` 将检索面与 Doki 工作台控制面彻底解耦：

- **Doki 工作台（控制面）**：负责文档上传、PDF 多模态解析、切片与检索参数配置、索引构建与可视化运维。
- **`doki-rag-mcp`（只读检索面）**：独立 Python 包与虚拟环境、零复用 Doki 后端代码、严格只读访问 MySQL + Chroma 投影。即使 Doki 面板停服或重构，任意外部 Harness（Codex、Claude Code、DeepSeek Harness、Antigravity、Cursor 等）依然可以稳定检索你的全部知识库与笔记。

## 架构概览

```mermaid
flowchart LR
  HARNESS["任意 Agent Harness<br/>(Doki / Codex / Claude / DSH / Antigravity)"] -->|"MCP (stdio / streamable-http)"| MCP["doki-rag-mcp"]
  MCP -->|"纯 SELECT 快照校验"| SQL[("MySQL 8.0<br/>Doki 业务权威")]
  MCP -->|"只读 get_collection"| CHROMA[("ChromaDB<br/>owner 隔离投影")]
  MCP -->|"查询向量（按建库记录的模型与 digest）"| EMB["Ollama Embedding"]
  MCP -.->|"可选 HyDE / 摘要"| LLM["OpenAI 兼容 LLM 网关<br/>(支持本地按需唤醒)"]
```

## 核心工具（v1，全部只读免确认）

| 工具名 | 用途 |
| --- | --- |
| `rag_search` | 向量 + BM25 混合检索（可选 HyDE / Rerank），返回结构化原文片段、分数、出处与耗时 |
| `rag_list_sources` | 列出当前活跃投影下已索引的知识文档与笔记清单 |
| `rag_get_source_chunks` | 按 `source_id` + `position` 连续展开切片上下文 |
| `rag_search_and_summarize` | 在检索基础上按需生成带来源引用的摘要 |
| `rag_status` | 只读自检 MySQL、Chroma、活跃 generation、Embedding 身份校验与切片统计 |

## 文档导航

- [仓库规则与红线](AGENTS.md)
- [开发与多智能体执行指南](docs/DEV.md)
- [存储层只读契约 v1](contracts/rag_projection_storage_v1.json)
- [MCP 工具契约 v1](contracts/mcp_tools_v1.json)
