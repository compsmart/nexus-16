from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import networkx as nx
from rank_bm25 import BM25Okapi

from nexus16.types import Fact, RetrievalResult
from nexus16.utils import tokenize


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "whose",
}


class RelationRegistry:
    def __init__(self):
        self.aliases = {
            "capital": "capital_of",
            "capital of": "capital_of",
            "has capital": "has_capital",
            "currency": "uses_currency",
            "uses": "uses_currency",
            "borders": "borders",
            "border": "borders",
            "flows through": "flows_through",
            "located in": "located_in",
            "is a": "is_a",
        }

    def resolve(self, relation_text: str) -> str:
        normalized = " ".join(tokenize(relation_text))
        return self.aliases.get(normalized, normalized.replace(" ", "_"))


@dataclass(slots=True)
class BM25Prefilter:
    top_k: int = 20
    documents: list[str] = field(default_factory=list, init=False)
    facts: list[Fact] = field(default_factory=list, init=False)
    index: BM25Okapi | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.documents = []
        self.facts = []
        self.index = None

    def rebuild(self, facts: Iterable[Fact]) -> None:
        self.facts = list(facts)
        self.documents = [fact.as_sentence() for fact in self.facts]
        tokenized = [tokenize(doc) for doc in self.documents]
        self.index = BM25Okapi(tokenized) if tokenized else None

    def search(self, query: str) -> list[Fact]:
        if self.index is None:
            return []
        scores = self.index.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
        return [self.facts[idx] for idx in ranked[: self.top_k]]


@dataclass(slots=True)
class TraversalHop:
    source: str
    relation: str
    target: str
    direction: str
    fact: Fact


class FactGraph:
    def __init__(self, *, bm25_top_k: int = 20, max_hops: int = 5, min_confidence: float = 0.5):
        self.graph = nx.MultiDiGraph()
        self.registry = RelationRegistry()
        self.bm25 = BM25Prefilter(top_k=bm25_top_k)
        self.max_hops = max_hops
        self.min_confidence = min_confidence
        self.facts: list[Fact] = []

    def add_entity(self, entity_id: str, metadata: dict | None = None) -> None:
        self.graph.add_node(entity_id, metadata=metadata or {})

    def add_relation(
        self,
        source_id: str,
        relation: str,
        target_id: str,
        *,
        confidence: float = 1.0,
        source: str = "",
        kind: str = "explicit",
    ) -> Fact:
        resolved = self.registry.resolve(relation)
        self.add_entity(source_id)
        self.add_entity(target_id)
        fact = Fact(
            subject=source_id,
            relation=resolved,
            object=target_id,
            confidence=confidence,
            source=source,
            kind=kind,
        )
        self.graph.add_edge(source_id, target_id, key=resolved, relation=resolved, fact=fact)
        self.facts.append(fact)
        self.bm25.rebuild(self.facts)
        return fact

    def rebuild_from_facts(self, facts: list[Fact]) -> None:
        self.graph.clear()
        self.facts.clear()
        for fact in facts:
            resolved = self.registry.resolve(fact.relation)
            if fact.subject not in self.graph:
                self.graph.add_node(fact.subject, metadata={})
            if fact.object not in self.graph:
                self.graph.add_node(fact.object, metadata={})
            stored = Fact(
                subject=fact.subject,
                relation=resolved,
                object=fact.object,
                confidence=fact.confidence,
                source=fact.source,
                kind=fact.kind,
                metadata=fact.metadata,
            )
            self.graph.add_edge(fact.subject, fact.object, key=resolved, relation=resolved, fact=stored)
            self.facts.append(stored)
        self.bm25.rebuild(self.facts)

    def add_fact(self, fact: Fact) -> Fact:
        return self.add_relation(
            fact.subject,
            fact.relation,
            fact.object,
            confidence=fact.confidence,
            source=fact.source,
            kind=fact.kind,
        )

    def traverse(self, start_entity: str, relation_chain: list[str]) -> str | None:
        path = self.traverse_path(start_entity, relation_chain)
        if path is None:
            return None
        if not path:
            return start_entity if start_entity in self.graph else None
        return path[-1].target

    def traverse_path(self, start_entity: str, relation_chain: list[str]) -> list[TraversalHop] | None:
        current = start_entity
        path: list[TraversalHop] = []
        for relation in relation_chain[: self.max_hops]:
            resolved = self.registry.resolve(relation)
            if current not in self.graph:
                return None
            hop = self._find_traversal_hop(current, resolved)
            if hop is None:
                return None
            path.append(hop)
            current = hop.target
        return path

    def _find_traversal_hop(self, current: str, relation: str) -> TraversalHop | None:
        for _, target, key, data in self.graph.out_edges(current, keys=True, data=True):
            fact = data["fact"]
            if key == relation and fact.confidence >= self.min_confidence:
                return TraversalHop(
                    source=current,
                    relation=relation,
                    target=target,
                    direction="forward",
                    fact=fact,
                )
        for source, _, key, data in self.graph.in_edges(current, keys=True, data=True):
            fact = data["fact"]
            if key == relation and fact.confidence >= self.min_confidence:
                return TraversalHop(
                    source=current,
                    relation=relation,
                    target=source,
                    direction="reverse",
                    fact=fact,
                )
        return None

    def query(self, query: str) -> RetrievalResult:
        hits = self.bm25.search(query)
        if not hits:
            return RetrievalResult(answer="", route="factgraph", confidence=0.0)
        scored = [
            (fact, self._query_score(query, fact))
            for fact in hits
        ]
        scored = [(fact, score) for fact, score in scored if score > 0.0]
        if not scored:
            return RetrievalResult(
                answer="",
                route="factgraph",
                confidence=0.0,
                metadata={"reason": "no_entity_or_relation_match"},
            )
        scored.sort(key=lambda item: item[1], reverse=True)
        best, best_score = scored[0]
        answer = self._answer_for_query(query, best)
        return RetrievalResult(
            answer=answer,
            route="factgraph",
            confidence=self._score_to_confidence(best_score, best),
            sources=[best.source] if best.source else [],
            evidence=[fact for fact, _ in scored[:5]],
            metadata={"match_score": best_score},
        )

    def _query_score(self, query: str, fact: Fact) -> float:
        query_tokens = self._content_tokens(query)
        subject_tokens = self._content_tokens(fact.subject)
        object_tokens = self._content_tokens(fact.object)
        relation_tokens = self._content_tokens(fact.relation.replace("_", " "))
        entity_overlap = len(query_tokens & (subject_tokens | object_tokens))
        if entity_overlap == 0:
            return 0.0

        relation_score = float(len(query_tokens & relation_tokens))
        if "capital" in query_tokens and fact.relation in {"capital_of", "has_capital"}:
            relation_score += 2.0
        if {"currency", "money"} & query_tokens and fact.relation == "uses_currency":
            relation_score += 2.0
        if {"border", "borders", "bordering"} & query_tokens and fact.relation == "borders":
            relation_score += 2.0

        return float(entity_overlap * 3.0 + relation_score)

    def _score_to_confidence(self, score: float, fact: Fact) -> float:
        retrieval_confidence = min(0.99, score / 5.0)
        return round(retrieval_confidence * fact.confidence, 3)

    def _content_tokens(self, text: str) -> set[str]:
        return {token for token in tokenize(text) if token not in STOPWORDS}

    def _answer_for_query(self, query: str, fact: Fact) -> str:
        query_tokens = set(tokenize(query))
        relation_tokens = set(tokenize(fact.relation.replace("_", " ")))
        subject_tokens = set(tokenize(fact.subject))
        object_tokens = set(tokenize(fact.object))
        if "capital" in query_tokens or "capital" in relation_tokens:
            if fact.relation == "capital_of" and object_tokens & query_tokens:
                return fact.subject
            if fact.relation == "has_capital" and subject_tokens & query_tokens:
                return fact.object
        return fact.object
