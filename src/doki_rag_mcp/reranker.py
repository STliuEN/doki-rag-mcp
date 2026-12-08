from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

from doki_rag_mcp.errors import RagProjectionError
from doki_rag_mcp.models import SearchHit


class LocalCrossEncoderReranker:
    def __init__(self, model_path: str, scorer: Callable[[str, list[str]], list[float]] | None = None) -> None:
        self.model_path, self.scorer, self._model = model_path, scorer, None

    def _load(self):
        if self._model is not None:
            return self._model
        if not self.model_path or not Path(self.model_path).exists():
            raise RagProjectionError("rag_reranker_unavailable", "Reranker model path is missing")
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_path)
        except Exception as exc:
            raise RagProjectionError("rag_reranker_unavailable", str(exc)) from exc
        return self._model

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        try:
            scores = (
                self.scorer(query, [hit.text for hit in hits])
                if self.scorer
                else self._load().predict([(query, hit.text) for hit in hits])
            )
            scores = [float(score) for score in scores]
            if len(scores) != len(hits) or not all(math.isfinite(score) for score in scores):
                raise ValueError("Reranker scores must be finite and match hit count")
            updated = [hit.model_copy(update={"score": score}) for hit, score in zip(hits, scores, strict=True)]
            return sorted(updated, key=lambda hit: hit.score, reverse=True)
        except RagProjectionError:
            raise
        except Exception as exc:
            raise RagProjectionError("rag_reranker_unavailable", str(exc)) from exc
