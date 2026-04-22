from __future__ import annotations

import json
import os
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from nexus16.factgraph import FactGraph
from nexus16.types import Fact, FormattedFact


class GeminiFact(BaseModel):
    subject: str
    relation: str
    object: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    kind: Literal["explicit", "missed", "implied", "derived"] = "explicit"


class GeminiFactResponse(BaseModel):
    estimated_fact_count: int = 0
    facts: list[GeminiFact] = Field(default_factory=list)


class PreprocessedTextResponse(BaseModel):
    title: str = ""
    source_type: str = "text"
    relevant_text: str = ""
    warnings: list[str] = Field(default_factory=list)


class IngestionLayer:
    def __init__(
        self,
        factgraph: FactGraph,
        *,
        model: str = "gemini-2.5-flash-lite",
        format_variants: int = 4,
        google_api_key: str | None = None,
        google_api_key_env: str = "GOOGLE_API_KEY",
    ):
        self.factgraph = factgraph
        self.model = model
        self.format_variants = format_variants
        self.google_api_key = google_api_key
        self.google_api_key_env = google_api_key_env

    def ingest(self, raw_text: str, *, source: str = "", domain: str = "default") -> list[FormattedFact]:
        pass1 = self._pass1_extract(raw_text)
        pass2 = self._pass2_enrich(raw_text, pass1.facts, pass1.estimated_fact_count)
        facts = self._deduplicate([*self._to_facts(pass1.facts, source), *self._to_facts(pass2.facts, source)])
        formatted: list[FormattedFact] = []
        for fact in facts:
            self.factgraph.add_fact(fact)
            formatted.extend(self._diversify_format(fact, domain=domain))
        return formatted

    def _client(self):
        api_key = self._api_key()
        if not api_key:
            raise RuntimeError(
                f"{self.google_api_key_env} is required for Gemini ingestion; "
                "set it in the environment or ingestion.google_api_key in config"
            )
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError("google-genai is required for Gemini ingestion") from exc
        return genai.Client(api_key=api_key)

    def _api_key(self) -> str | None:
        return self.google_api_key or os.getenv(self.google_api_key_env)

    def _generate_json(self, prompt: str) -> GeminiFactResponse:
        client = self._client()
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": GeminiFactResponse,
                "temperature": 0.0,
            },
        )
        payload = getattr(response, "parsed", None)
        if isinstance(payload, GeminiFactResponse):
            return payload
        text = getattr(response, "text", "")
        try:
            return GeminiFactResponse.model_validate_json(text)
        except (ValidationError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Gemini response did not match extraction schema: {text[:500]}") from exc

    def preprocess_text(
        self,
        raw_text: str,
        *,
        source: str = "",
        source_type: str = "text",
        use_gemini: bool = True,
    ) -> PreprocessedTextResponse:
        text = raw_text.strip()
        if not text:
            raise ValueError("Source text is empty")
        if not use_gemini:
            return self._local_preprocess(text, source=source, source_type=source_type)
        prompt = (
            "Prepare this source for factual triple extraction. Remove boilerplate, navigation, "
            "ads, citations-only fragments, cookie notices, and duplicated text. Preserve concrete "
            "factual claims as concise plain English statements. Keep entity names, dates, numbers, "
            "locations, and relations exact. Do not invent facts. Return JSON matching the provided schema.\n\n"
            f"SOURCE_TYPE: {source_type}\n"
            f"SOURCE: {source}\n\n"
            f"RAW_TEXT:\n{text[:60000]}"
        )
        client = self._client()
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": PreprocessedTextResponse,
                "temperature": 0.0,
            },
        )
        payload = getattr(response, "parsed", None)
        if isinstance(payload, PreprocessedTextResponse):
            return payload
        response_text = getattr(response, "text", "")
        try:
            return PreprocessedTextResponse.model_validate_json(response_text)
        except (ValidationError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Gemini response did not match preprocessing schema: {response_text[:500]}"
            ) from exc

    def _local_preprocess(self, text: str, *, source: str = "", source_type: str = "text") -> PreprocessedTextResponse:
        lines = []
        seen = set()
        skip_markers = {
            "cookie",
            "privacy policy",
            "terms of use",
            "subscribe",
            "advertisement",
            "navigation",
            "jump to",
        }
        for raw_line in text.splitlines():
            line = " ".join(raw_line.strip().split())
            if len(line) < 24:
                continue
            lowered = line.lower()
            if any(marker in lowered for marker in skip_markers):
                continue
            if line in seen:
                continue
            seen.add(line)
            lines.append(line)
        relevant_text = "\n".join(lines) or text[:60000]
        return PreprocessedTextResponse(
            title=source,
            source_type=source_type,
            relevant_text=relevant_text,
            warnings=["local_preprocess_used"],
        )

    def _pass1_extract(self, text: str) -> GeminiFactResponse:
        prompt = (
            "Extract explicit factual triples from the text. Count the factual claims first. "
            "Return JSON matching the provided schema. Use short canonical relation labels.\n\n"
            f"TEXT:\n{text}"
        )
        return self._generate_json(prompt)

    def _pass2_enrich(
        self, raw_text: str, pass1_facts: list[GeminiFact], estimated_count: int
    ) -> GeminiFactResponse:
        known = [fact.model_dump() for fact in pass1_facts]
        prompt = (
            "Find factual triples missed by pass 1, plus strongly implied and derived facts. "
            "Do not repeat existing facts. Mark kind as missed, implied, or derived. "
            "Return JSON matching the provided schema.\n\n"
            f"PASS_1_ESTIMATED_COUNT: {estimated_count}\n"
            f"PASS_1_FACTS: {json.dumps(known, ensure_ascii=True)}\n\n"
            f"TEXT:\n{raw_text}"
        )
        return self._generate_json(prompt)

    def _to_facts(self, facts: list[GeminiFact], source: str) -> list[Fact]:
        return [
            Fact(
                subject=fact.subject,
                relation=fact.relation,
                object=fact.object,
                confidence=fact.confidence,
                source=source,
                kind=fact.kind,
            )
            for fact in facts
        ]

    def _deduplicate(self, facts: list[Fact]) -> list[Fact]:
        seen: dict[tuple[str, str, str], Fact] = {}
        for fact in facts:
            existing = seen.get(fact.canonical_key)
            if existing is None or fact.confidence > existing.confidence:
                seen[fact.canonical_key] = fact
        return list(seen.values())

    def _diversify_format(self, fact: Fact, *, domain: str = "default") -> list[FormattedFact]:
        variants = [
            ("canonical", fact.as_sentence()),
            ("qa", f"Q: What is {fact.relation} for {fact.subject}? A: {fact.object}"),
            ("triple", f"{fact.subject}\t{fact.relation}\t{fact.object}"),
            ("natural", f"The {fact.relation.replace('_', ' ')} of {fact.subject} is {fact.object}."),
        ]
        return [
            FormattedFact(fact=fact, text=text, variant=name, domain=domain)
            for name, text in variants[: self.format_variants]
        ]
