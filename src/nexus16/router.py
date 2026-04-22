from __future__ import annotations

import re

import torch

from nexus16.amm import AssociativeMemoryModule
from nexus16.factgraph import FactGraph
from nexus16.types import RetrievalResult


class QueryRankRouter:
    def __init__(
        self,
        amm: AssociativeMemoryModule,
        factgraph: FactGraph,
        *,
        rank_threshold: float | None = None,
        fallback_mode: str = "dual_query",
    ):
        self.amm = amm
        self.factgraph = factgraph
        self.rank_threshold = rank_threshold
        self.fallback_mode = fallback_mode

    def compute_query_rank(self, query_embedding: torch.Tensor) -> float:
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.unsqueeze(0)
        projected = self.amm.read_key_proj(query_embedding)
        centered = projected - projected.mean(dim=0, keepdim=True)
        if centered.shape[0] < 2:
            return 1.0
        singular_values = torch.linalg.svdvals(centered)
        total = singular_values.sum().clamp_min(1e-8)
        return float(((singular_values.sum() ** 2) / (singular_values.square().sum().clamp_min(1e-8))).item() / total.item())

    def route(self, query: str, query_embedding: torch.Tensor) -> RetrievalResult:
        if self._is_comparison(query) or self._is_multihop(query):
            return self.factgraph.query(query)
        if self.rank_threshold is None or self.fallback_mode == "dual_query":
            return self._dual_query(query, query_embedding)
        rank = self.compute_query_rank(query_embedding)
        if rank <= self.rank_threshold:
            return self._amm_query(query_embedding)
        return self.factgraph.query(query)

    def _amm_query(self, query_embedding: torch.Tensor) -> RetrievalResult:
        value, indices, weights = self.amm.read(query_embedding)
        confidence = float(weights.max().detach().cpu().item()) if weights.numel() else 0.0
        slot = int(indices[0, 0].detach().cpu().item()) if indices.numel() else -1
        return RetrievalResult(
            answer=f"amm_slot:{slot}",
            route="amm",
            confidence=confidence,
            metadata={"value_norm": float(value.norm().detach().cpu().item())},
        )

    def _dual_query(self, query: str, query_embedding: torch.Tensor) -> RetrievalResult:
        graph_result = self.factgraph.query(query)
        amm_result = self._amm_query(query_embedding)
        if self._is_question(query):
            graph_result.metadata["fallback_compared_to"] = "amm"
            graph_result.metadata["amm_confidence"] = amm_result.confidence
            return graph_result
        if graph_result.confidence >= amm_result.confidence and graph_result.answer:
            graph_result.metadata["fallback_compared_to"] = "amm"
            return graph_result
        amm_result.metadata["fallback_compared_to"] = "factgraph"
        return amm_result

    def _is_question(self, query: str) -> bool:
        lowered = query.lower().strip()
        if lowered.endswith("?"):
            return True
        return any(
            lowered.startswith(prefix)
            for prefix in ("what ", "where ", "who ", "which ", "when ", "why ", "how ")
        )

    def _is_multihop(self, query: str) -> bool:
        lowered = query.lower()
        markers = ["through", "via", "whose", "which country", "what is the capital of the country"]
        return any(marker in lowered for marker in markers) or len(re.findall(r"\bof\b", lowered)) >= 2

    def _is_comparison(self, query: str) -> bool:
        lowered = query.lower()
        return any(word in lowered for word in ["compare", "larger", "smaller", "more than", "less than", "highest"])
