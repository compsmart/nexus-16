"""HSM-keyed retrieval — the lab's claimed "single-pass multi-hop" path.

After enough chain-format replay, a chain-trained HSM is supposed to answer
multi-hop queries directly: encode the query through HSM, read the AMM, and
decode the value vector by cosine similarity to candidate entity embeddings.

This module implements the minimum mechanism. Whether the trained model
actually has queryable chain knowledge is a measurement question, answered
by `tests/test_hsm_keyed_retriever.py` and `scripts/probe_hsm_inference.py`.

If the benefit test passes, integrate as a parallel path in `Nexus16Engine`.
If it fails, this module stays opt-in research code documenting the gap.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from nexus16.amm import AssociativeMemoryModule
from nexus16.hsm import HolonomicSequenceModel
from nexus16.types import RetrievalResult
from nexus16.utils import hash_embedding, tokenize


@dataclass(slots=True)
class HSMKeyedRetriever:
    hsm: HolonomicSequenceModel
    amm: AssociativeMemoryModule

    def encode_query(self, query: str) -> torch.Tensor:
        """Tokenize, hash-embed, run HSM forward, return pooled output."""
        d_model = self.hsm.d_model
        tokens = tokenize(query) or [query]
        embeddings = torch.stack(
            [hash_embedding(tok, d_model) for tok in tokens], dim=0
        ).unsqueeze(0)
        self.hsm.eval()
        try:
            with torch.no_grad():
                pooled, _ = self.hsm(embeddings)
        finally:
            self.hsm.train()
        return pooled.squeeze(0)

    def retrieve(self, query: str, *, candidates: list[str]) -> RetrievalResult:
        """Encode the query through HSM + AMM, score against candidates by
        cosine similarity to their hash embeddings, return argmax."""
        if not candidates:
            return RetrievalResult(answer="", route="hsm_keyed", confidence=0.0)

        d_value = self.amm.config.d_value
        pooled = self.encode_query(query)
        # AMM read expects [batch, d_value] — only meaningful when pooled
        # shape matches. If it doesn't, fall back to using pooled directly
        # (degenerate case for mismatched configs).
        if pooled.shape[-1] == d_value:
            with torch.no_grad():
                value_vec, _, _ = self.amm.read(pooled.unsqueeze(0))
            value_vec = value_vec.squeeze(0)
        else:
            value_vec = pooled

        # Score against candidate entity hash-embeddings (same encoder as
        # what the engine writes facts with) by cosine similarity.
        cand_vecs = torch.stack(
            [hash_embedding(c, d_value) for c in candidates], dim=0
        )
        cand_norm = F.normalize(cand_vecs, dim=-1)
        value_norm = F.normalize(value_vec.unsqueeze(0), dim=-1)
        sims = (value_norm @ cand_norm.T).squeeze(0)
        # Map cosine [-1, 1] to confidence [0, 1] for downstream comparability
        # with FactGraph/AMM confidences.
        best_idx = int(torch.argmax(sims).item())
        confidence = float((sims[best_idx].item() + 1.0) / 2.0)
        return RetrievalResult(
            answer=candidates[best_idx],
            route="hsm_keyed",
            confidence=round(confidence, 3),
            evidence=[],
            metadata={"cosine": float(sims[best_idx].item())},
        )
