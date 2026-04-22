from __future__ import annotations

import json
from typing import Protocol

from pydantic import BaseModel, Field, ValidationError

from nexus16.types import Fact, RetrievalResult


class EvidenceAnswer(BaseModel):
    answer: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_indices: list[int] = Field(default_factory=list)
    abstain: bool = False
    rationale: str = ""


class AnswerClient(Protocol):
    def generate_evidence_answer(self, query: str, evidence: list[Fact]) -> EvidenceAnswer:
        ...


class GeminiEvidenceAnswerer:
    def __init__(self, ingestion_layer):
        self.ingestion = ingestion_layer

    def generate_evidence_answer(self, query: str, evidence: list[Fact]) -> EvidenceAnswer:
        if not evidence:
            return EvidenceAnswer(abstain=True, rationale="No retrieved evidence")
        client = self.ingestion._client()
        evidence_payload = [
            {
                "index": idx,
                "subject": fact.subject,
                "relation": fact.relation,
                "object": fact.object,
                "confidence": fact.confidence,
                "source": fact.source,
                "kind": fact.kind,
            }
            for idx, fact in enumerate(evidence)
        ]
        prompt = (
            "Answer the user's question using only the evidence triples. "
            "The triples are directional: subject --relation--> object. "
            "Infer the answer from relation meaning, not from token overlap alone. "
            "Prefer the shortest direct answer supported by the closest evidence path. "
            "Do not generalize to a broader inferred place, category, or parent entity unless the question asks for that broader level. "
            "When several supported answers are plausible, choose the most specific answer rather than a broader region or category. "
            "Prefer explicit evidence over implied or derived evidence when both support plausible answers. "
            "If the evidence does not answer the question, abstain with confidence 0. "
            "Return JSON matching the provided schema. Do not invent facts.\n\n"
            f"QUESTION: {query}\n\n"
            f"EVIDENCE: {json.dumps(evidence_payload, ensure_ascii=True)}"
        )
        response = client.models.generate_content(
            model=self.ingestion.model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": EvidenceAnswer,
                "temperature": 0.0,
            },
        )
        payload = getattr(response, "parsed", None)
        if isinstance(payload, EvidenceAnswer):
            return payload
        text = getattr(response, "text", "")
        try:
            return EvidenceAnswer.model_validate_json(text)
        except (ValidationError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Gemini answer response did not match schema: {text[:500]}") from exc


def result_from_evidence_answer(query: str, answer: EvidenceAnswer, evidence: list[Fact]) -> RetrievalResult:
    selected = [
        evidence[idx]
        for idx in answer.evidence_indices
        if 0 <= idx < len(evidence)
    ]
    if answer.abstain or not answer.answer.strip():
        return RetrievalResult(
            answer="",
            route="gemini_evidence",
            confidence=0.0,
            evidence=selected,
            metadata={"query": query, "abstain": True, "rationale": answer.rationale},
        )
    return RetrievalResult(
        answer=answer.answer.strip(),
        route="gemini_evidence",
        confidence=round(answer.confidence, 3),
        sources=[fact.source for fact in selected if fact.source],
        evidence=selected,
        metadata={"query": query, "rationale": answer.rationale},
    )
