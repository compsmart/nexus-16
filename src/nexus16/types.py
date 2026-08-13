from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Fact:
    subject: str
    relation: str
    object: str
    confidence: float = 1.0
    source: str = ""
    kind: str = "explicit"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def canonical_key(self) -> tuple[str, str, str]:
        return (
            self.subject.strip().lower(),
            self.relation.strip().lower(),
            self.object.strip().lower(),
        )

    def as_sentence(self) -> str:
        return f"{self.subject} {self.relation.replace('_', ' ')} {self.object}."


@dataclass(slots=True)
class ExtractedFact(Fact):
    pass


@dataclass(slots=True)
class FormattedFact:
    fact: Fact
    text: str
    variant: str = "canonical"
    domain: str = "default"


@dataclass(slots=True)
class RetrievalResult:
    answer: str
    route: str
    confidence: float
    sources: list[str] = field(default_factory=list)
    evidence: list[Fact] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ChainSample:
    text: str
    triples: list[Fact]
    domain: str = "default"
    direction: str = "forward"
    format: str = "sentence"


@dataclass(slots=True)
class CycleMetrics:
    cycle: int
    ingested_facts: int
    formatted_facts: int
    retention: float | None = None
    hop2_em: float | None = None
    hop3_em: float | None = None
    extraction_enrichment: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
