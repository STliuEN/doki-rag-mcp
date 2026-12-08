from __future__ import annotations

from typing import Any

try:
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
except ModuleNotFoundError:
    from mcp.server.mcpserver import MCPServer as FastMCP
    from mcp_types import ToolAnnotations

from doki_rag_mcp.config import RagMcpConfig
from doki_rag_mcp.retrieval import HybridRagService


def create_mcp_server(
    config: RagMcpConfig | None = None, *, service: HybridRagService | None = None
) -> FastMCP:
    active_service = service or HybridRagService(config or RagMcpConfig.from_env())
    mcp = FastMCP("doki-rag-mcp")

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
        )
    )
    def rag_search(
        query: str, top_k: int = 6, include_notes: bool = True, use_bm25: bool = True,
        use_hyde: bool = False, use_rerank: bool = False, vector_weight: float = 0.7,
        source_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        return active_service.search(
            query, top_k=top_k, include_notes=include_notes, use_bm25=use_bm25,
            use_hyde=use_hyde, use_rerank=use_rerank, vector_weight=vector_weight,
            source_ids=source_ids,
        ).model_dump()

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
        )
    )
    def rag_list_sources(kind: str = "all", keyword: str | None = None, limit: int = 50) -> dict[str, Any]:
        return active_service.list_sources(kind=kind, keyword=keyword, limit=limit).model_dump()

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
        )
    )
    def rag_get_source_chunks(
        source_id: str, index_kind: str | None = None, start_position: int = 0, limit: int = 10
    ) -> dict[str, Any]:
        return active_service.get_source_chunks(
            source_id, index_kind=index_kind, start_position=start_position, limit=limit
        ).model_dump()

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=False, openWorldHint=False
        )
    )
    def rag_search_and_summarize(
        query: str, top_k: int = 6, include_notes: bool = True, use_bm25: bool = True,
        source_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        return active_service.search_and_summarize(
            query, top_k=top_k, include_notes=include_notes, use_bm25=use_bm25, source_ids=source_ids
        ).model_dump()

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
        )
    )
    def rag_status() -> dict[str, Any]:
        return active_service.status().model_dump()

    return mcp
