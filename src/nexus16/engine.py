from __future__ import annotations

import json
from pathlib import Path

import torch

from nexus16.answering import GeminiEvidenceAnswerer, result_from_evidence_answer
from nexus16.amm import AMMConfig, AssociativeMemoryModule
from nexus16.config import load_config
from nexus16.factgraph import FactGraph
from nexus16.hsm import HSMConfig, HolonomicSequenceModel
from nexus16.ingestion import IngestionLayer
from nexus16.router import QueryRankRouter
from nexus16.sleep import SleepEngine
from nexus16.storage.sqlite import SQLiteStore
from nexus16.types import ChainSample, CycleMetrics, FormattedFact, RetrievalResult
from nexus16.utils import hash_embedding


class Nexus16Engine:
    def __init__(self, config: dict):
        self.config = config
        hsm_cfg = HSMConfig(**config["hsm"])
        amm_cfg = AMMConfig(**config["amm"])
        self.hsm = HolonomicSequenceModel(hsm_cfg)
        self.amm = AssociativeMemoryModule(amm_cfg)
        self.factgraph = FactGraph(**config["factgraph"])
        self.ingestion = IngestionLayer(
            self.factgraph,
            model=config["ingestion"]["extraction_model"],
            format_variants=config["ingestion"]["format_variants"],
            google_api_key=config["ingestion"].get("google_api_key"),
            google_api_key_env=config["ingestion"].get("google_api_key_env", "GOOGLE_API_KEY"),
        )
        self.router = QueryRankRouter(self.amm, self.factgraph, **config["router"])
        self.answerer = GeminiEvidenceAnswerer(self.ingestion)
        self.sleep = SleepEngine(self.hsm, self.amm, self.factgraph, config=config.get("sleep"))
        self.store = SQLiteStore(config["storage"]["sqlite_path"])
        for fact in self.store.list_facts():
            self.factgraph.add_fact(fact)
        self.cycle = 0

    @classmethod
    def from_config(cls, path: str | Path | None = None) -> "Nexus16Engine":
        return cls(load_config(path))

    def ingest_text(self, text: str, *, source: str = "", domain: str = "default") -> list[FormattedFact]:
        formatted = self.ingestion.ingest(text, source=source, domain=domain)
        for item in formatted:
            item.fact.metadata["domain"] = item.domain
            embedding = hash_embedding(item.text, self.hsm.d_model)
            self.amm.write(embedding, force=True)
            self.store.upsert_fact(item.fact)
        return formatted

    def run_cycle(self, text: str, *, source: str = "", domain: str = "default") -> CycleMetrics:
        self.cycle += 1
        formatted = self.ingest_text(text, source=source, domain=domain)
        explicit = {item.fact.canonical_key for item in formatted if item.fact.kind == "explicit"}
        enrichment = len({item.fact.canonical_key for item in formatted}) / max(1, len(explicit))
        acq = self.sleep.run_acquisition(formatted)
        unconsumed = self.store.unconsumed_chains()
        extras = [sample for _, sample in unconsumed]
        cons = self.sleep.run_consolidation(extra_chains=extras)
        if unconsumed:
            self.store.mark_chains_consumed([cid for cid, _ in unconsumed], self.cycle)
            cons["chain_log_consumed"] = len(unconsumed)
        metrics = CycleMetrics(
            cycle=self.cycle,
            ingested_facts=len({item.fact.canonical_key for item in formatted}),
            formatted_facts=len(formatted),
            extraction_enrichment=enrichment,
            metadata={"acquisition": acq, "consolidation": cons},
        )
        self.store.insert_metrics(metrics)
        return metrics

    def query(self, query: str) -> RetrievalResult:
        if self.config.get("inference", {}).get("iterative_multihop", True):
            result = self.answer_iterative(query)
        else:
            result = self._query_single_pass(query)
        return self._maybe_abstain(result)

    def _maybe_abstain(self, result: RetrievalResult) -> RetrievalResult:
        # Confidence-floor abstain. Below `inference.abstain_threshold`,
        # blank the answer and tag the route so application code that does
        # `if res.answer` correctly skips low-confidence guesses. The
        # original answer is preserved in metadata for UIs that want to
        # show a "best guess (low confidence)" affordance.
        threshold = float(
            self.config.get("inference", {}).get("abstain_threshold", 0.0)
        )
        if threshold <= 0.0 or not result.answer:
            return result
        if result.confidence >= threshold:
            return result
        metadata = dict(result.metadata)
        metadata["abstained_answer"] = result.answer
        metadata["abstain_threshold"] = threshold
        return RetrievalResult(
            answer="",
            route="abstain",
            confidence=result.confidence,
            sources=list(result.sources),
            evidence=list(result.evidence),
            metadata=metadata,
        )

    def _query_single_pass(self, query: str) -> RetrievalResult:
        if self.config.get("answering", {}).get("use_gemini", True) and self.ingestion._api_key():
            evidence_top_k = int(self.config.get("answering", {}).get("evidence_top_k", 20))
            evidence = self.factgraph.bm25.search(query)[:evidence_top_k]
            answer = self.answerer.generate_evidence_answer(query, evidence)
            return result_from_evidence_answer(query, answer, evidence)
        embedding = hash_embedding(query, self.hsm.d_model)
        return self.router.route(query, embedding)

    def answer_iterative(self, query: str) -> RetrievalResult:
        inference = self.config.get("inference", {})
        tau = float(inference.get("multihop_confidence_tau", 0.6))
        max_hops = int(inference.get("multihop_max_hops", 3))
        max_candidates = int(inference.get("multihop_max_candidates", 5))

        result1 = self._query_single_pass(query)

        candidates = self.factgraph.suggest_relation_chain(
            query, max_hops=max_hops, max_candidates=max_candidates
        )
        # Separate query intent from graph availability:
        # - is_multi_hop_query: the user's wording suggests multiple hops
        #   (router._is_multihop counts "of" tokens, etc.)
        # - has_multi_hop_candidates: the graph has 2-hop chains seeded by
        #   the query's BM25 hits.
        # For iteration to fire we need BOTH — otherwise hop-1 queries on a
        # graph that happens to contain chains would always over-iterate to
        # the chain endpoint.
        is_multi_hop_query = self.router._is_multihop(query)
        has_multi_hop_candidates = bool(candidates)
        # D-2961's tau-shortcut assumes single-pass can synthesize multi-hop
        # answers (Gemini-style). When use_gemini is false, _query_single_pass
        # routes multi-hop to factgraph.query() which returns a single-fact
        # answer — typically the bridge, with high confidence. Short-circuiting
        # there returns the bridge as the answer (e.g. "Paris" for a query
        # asking the continent of France). Only honor the tau-shortcut for
        # multi-hop when Gemini is actually answering.
        gemini_active = bool(
            self.config.get("answering", {}).get("use_gemini", True)
            and self.ingestion._api_key()
        )
        if not is_multi_hop_query or not has_multi_hop_candidates:
            return result1
        if gemini_active and result1.confidence >= tau:
            return result1

        traversal_fallback: RetrievalResult | None = None
        for start, chain in candidates:
            hop1 = self.factgraph.traverse_path(start, chain[:1])
            if not hop1:
                continue
            bridge = hop1[-1].target
            hop2_subquery = f"{chain[1].replace('_', ' ')} of {bridge}"
            result2 = self._query_single_pass(hop2_subquery)
            if result2.confidence >= tau:
                evidence = list(result1.evidence) + list(result2.evidence)
                metadata = {
                    "bridge": bridge,
                    "chain": list(chain),
                    "tau": tau,
                    "subquery": hop2_subquery,
                }
                full_path = self.factgraph.traverse_path(start, chain)
                if full_path and len(full_path) >= 2:
                    self._log_iterative_chain(
                        query=query,
                        hop1_fact=full_path[0].fact,
                        hop2_fact=full_path[1].fact,
                        confidence=result2.confidence,
                    )
                return RetrievalResult(
                    answer=result2.answer,
                    route="iterative_multihop",
                    confidence=result2.confidence,
                    sources=list({*result1.sources, *result2.sources}),
                    evidence=evidence,
                    metadata=metadata,
                )
            full = self.factgraph.traverse_path(start, chain)
            if full and (traversal_fallback is None or full[-1].fact.confidence > traversal_fallback.confidence):
                traversal_fallback = RetrievalResult(
                    answer=full[-1].target,
                    route="iterative_multihop_traversal",
                    confidence=round(full[-1].fact.confidence, 3),
                    sources=[full[-1].fact.source] if full[-1].fact.source else [],
                    evidence=[hop.fact for hop in full],
                    metadata={"bridge": full[0].target, "chain": list(chain), "tau": tau},
                )

        if traversal_fallback is not None and traversal_fallback.confidence > result1.confidence:
            return traversal_fallback
        return result1

    def _log_iterative_chain(
        self,
        *,
        query: str,
        hop1_fact,
        hop2_fact,
        confidence: float,
    ) -> None:
        # Anti-poisoning gate: per-hop confidence floor matches FactGraph's
        # min_confidence (0.5) so we never consolidate a chain through a
        # low-confidence fact, even if the iterative result clears tau.
        min_hop_conf = float(
            self.config.get("factgraph", {}).get("min_confidence", 0.5)
        )
        if hop1_fact.confidence < min_hop_conf or hop2_fact.confidence < min_hop_conf:
            return
        domain = (
            hop1_fact.metadata.get("domain")
            or hop2_fact.metadata.get("domain")
            or "default"
        )
        sample = ChainSample(
            text=f"{hop1_fact.as_sentence()} {hop2_fact.as_sentence()}",
            triples=[hop1_fact, hop2_fact],
            domain=domain,
            direction="forward",
            format="sentence",
        )
        self.store.log_chain(
            sample,
            source_query=query,
            cycle=self.cycle,
            confidence=confidence,
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.config,
                "hsm": self.hsm.state_dict(),
                "amm": self.amm.state_dict(),
                "cycle": self.cycle,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "Nexus16Engine":
        checkpoint = torch.load(path, map_location="cpu")
        engine = cls(checkpoint["config"])
        engine.hsm.load_state_dict(checkpoint["hsm"])
        engine.amm.load_state_dict(checkpoint["amm"])
        engine.cycle = checkpoint.get("cycle", 0)
        return engine

    def write_run_summary(self, run_dir: str | Path, payload: dict) -> None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
