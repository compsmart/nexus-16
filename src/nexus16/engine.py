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
from nexus16.types import CycleMetrics, FormattedFact, RetrievalResult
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
        cons = self.sleep.run_consolidation()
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
        if self.config.get("answering", {}).get("use_gemini", True) and self.ingestion._api_key():
            evidence_top_k = int(self.config.get("answering", {}).get("evidence_top_k", 20))
            evidence = self.factgraph.bm25.search(query)[:evidence_top_k]
            answer = self.answerer.generate_evidence_answer(query, evidence)
            return result_from_evidence_answer(query, answer, evidence)
        embedding = hash_embedding(query, self.hsm.d_model)
        return self.router.route(query, embedding)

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
