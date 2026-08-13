from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import networkx as nx
from rank_bm25 import BM25Okapi

from nexus16.types import Fact, RetrievalResult
from nexus16.utils import tokenize, tokenize_for_search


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
    def resolve(self, relation_text: str) -> str:
        normalized = " ".join(tokenize(relation_text))
        return normalized.replace(" ", "_")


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
        tokenized = [tokenize_for_search(doc) for doc in self.documents]
        self.index = BM25Okapi(tokenized) if tokenized else None

    def search(self, query: str) -> list[Fact]:
        if self.index is None:
            return []
        scores = self.index.get_scores(tokenize_for_search(query))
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

    def add_facts(self, facts: list[Fact]) -> list[Fact]:
        """Bulk insert with a single BM25 rebuild at the end.

        `add_fact` (and its `add_relation` backing) calls `bm25.rebuild` on
        every insert, making ingestion O(n²). For corpora >100 facts the
        quadratic term dominates (`probe_scale.py` showed 2.77s at n=1000).
        Use `add_facts` when you have a known batch of facts to insert.
        """
        added: list[Fact] = []
        for fact in facts:
            resolved = self.registry.resolve(fact.relation)
            self.add_entity(fact.subject)
            self.add_entity(fact.object)
            stored = Fact(
                subject=fact.subject,
                relation=resolved,
                object=fact.object,
                confidence=fact.confidence,
                source=fact.source,
                kind=fact.kind,
                metadata=fact.metadata,
            )
            self.graph.add_edge(
                fact.subject, fact.object, key=resolved, relation=resolved, fact=stored
            )
            self.facts.append(stored)
            added.append(stored)
        if added:
            self.bm25.rebuild(self.facts)
        return added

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

    def suggest_relation_chain(
        self,
        query: str,
        *,
        max_hops: int = 2,
        max_candidates: int = 5,
    ) -> list[tuple[str, list[str]]]:
        if max_hops < 2:
            return []
        seeds = self.bm25.search(query)
        suggestions: list[tuple[str, list[str]]] = []
        seen: set[tuple[str, tuple[str, ...]]] = set()
        for seed in seeds:
            mid = seed.object
            if mid not in self.graph:
                continue
            for _, _, key, data in self.graph.out_edges(mid, keys=True, data=True):
                second = data.get("fact")
                if second is None:
                    continue
                if second.confidence < self.min_confidence:
                    continue
                chain = (seed.relation, second.relation)
                dedup_key = (seed.subject, chain)
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                suggestions.append((seed.subject, list(chain)))
                if len(suggestions) >= max_candidates:
                    return suggestions
        return suggestions

    def query(self, query: str) -> RetrievalResult:
        hits = self.bm25.search(query)
        if not hits:
            return RetrievalResult(answer="", route="factgraph", confidence=0.0)
        query_content = self._content_tokens(query)
        scored: list[tuple[Fact, float, float]] = []
        for fact in hits:
            score = self._query_score(query, fact)
            if score <= 0.0:
                continue
            # Subject coverage: fraction of the subject's tokens that appear
            # in the query. Prefers tight matches when the query mentions a
            # subject substring — query "what is New York" should pick the
            # "New York" entity (coverage=1.0), not "New York City"
            # (coverage=0.67). Subject-only because the query verb usually
            # points at the subject; using subject ∪ object hides the signal
            # whenever a token appears on both sides.
            subj_tokens = self._content_tokens(fact.subject)
            coverage = (
                len(query_content & subj_tokens) / max(1, len(subj_tokens))
                if subj_tokens else 0.0
            )
            scored.append((fact, score, coverage))
        if not scored:
            return RetrievalResult(
                answer="",
                route="factgraph",
                confidence=0.0,
                metadata={"reason": "no_entity_or_relation_match"},
            )
        # Sort by (score, coverage, confidence, canonical_key) descending.
        # score: token-overlap weight (existing).
        # coverage: tight-match preference (new — for substring-collision cases).
        # confidence: contradictory-fact tiebreak (tick-10 fix).
        # canonical_key: full determinism across reloads.
        scored.sort(
            key=lambda item: (item[1], item[2], item[0].confidence, item[0].canonical_key),
            reverse=True,
        )
        best, best_score, _ = scored[0]
        answer = self._answer_for_query(query, best)
        return RetrievalResult(
            answer=answer,
            route="factgraph",
            confidence=self._score_to_confidence(best_score, best),
            sources=[best.source] if best.source else [],
            evidence=[fact for fact, _, _ in scored[:5]],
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

        # Unmatched-content penalty: content tokens in the query that aren't
        # in the fact's entity or relation token sets. Without this, queries
        # like "national_dance of France" return "Paris" at 0.6 confidence
        # because "France" alone gets entity_overlap=1, ignoring that the
        # requested relation isn't present in any fact for this entity.
        # Normalize possessive forms so "Hamlet's" doesn't count as unmatched
        # when "Hamlet" already matches the subject.
        def _strip_pos(toks: set[str]) -> set[str]:
            return {(t[:-2] if t.endswith("'s") and len(t) > 2 else t) for t in toks}

        unmatched = _strip_pos(query_tokens) - _strip_pos(
            subject_tokens | object_tokens | relation_tokens
        )
        # Cap the penalty at one unmatched token's worth: enough to drop a
        # mismatched-relation query below the tau threshold, but not so much
        # that legitimate synonym queries ("how many people in Tokyo" — many
        # unmatched but the fact still answers it) are zeroed out.
        unmatched_penalty = min(1, len(unmatched)) * 1.5

        return float(entity_overlap * 3.0 + relation_score - unmatched_penalty)

    def _score_to_confidence(self, score: float, fact: Fact) -> float:
        retrieval_confidence = min(0.99, score / 5.0)
        return round(retrieval_confidence * fact.confidence, 3)

    def _content_tokens(self, text: str) -> set[str]:
        # tokenize_for_search emits both "france's" and "france" so that
        # possessive query forms (e.g. "France's capital") match facts whose
        # subject/object are the bare entity ("France").
        return {token for token in tokenize_for_search(text) if token not in STOPWORDS}

    def _answer_for_query(self, query: str, fact: Fact) -> str:
        return fact.object
