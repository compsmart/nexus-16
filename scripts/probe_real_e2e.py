"""End-to-end honesty check: can a fresh user ingest a paragraph of real
natural text and get accurate multi-hop answers in natural language?

Two paths to test:
  Path A (manual triples): build engine, add facts via API, query in NL
  Path B (Gemini ingestion): build engine, ingest a paragraph, query in NL

Both use the production default config (iterative_multihop=true,
abstain_threshold=0.5). Tests realistic — slightly messy — natural language
on both ends: human-written paragraph in, human-phrased questions out.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "src")

from nexus16.config import load_config  # noqa: E402
from nexus16.engine import Nexus16Engine  # noqa: E402
from nexus16.types import Fact  # noqa: E402


PARAGRAPH = """\
France is a country in Western Europe. Its capital is Paris, which sits on the
Seine river. Paris is also the most populous city in France and home to the
Eiffel Tower. Germany is another country in Western Europe, and its capital
is Berlin. Berlin lies on the Spree river. Japan is an island country in East
Asia. The capital of Japan is Tokyo, which is on the Pacific coast.
"""


QUESTIONS = [
    # 1-hop, direct
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Japan?", "Tokyo"),
    # 1-hop, paraphrased
    ("What city is France's capital?", "Paris"),
    # 2-hop, multi-fact
    ("What continent is the capital of France in?", "Europe"),
    ("What region is Japan's capital in?", "Asia"),
    # 2-hop, requires bridging
    ("What river flows through the capital of Germany?", "Spree"),
    # An out-of-knowledge question
    ("What is the capital of Atlantis?", None),  # should abstain
]


def make_engine(tmp: Path, *, use_gemini: bool) -> Nexus16Engine:
    cfg = load_config()
    cfg["storage"]["sqlite_path"] = str(tmp / "n.sqlite")
    cfg["answering"]["use_gemini"] = use_gemini
    # Defaults already set: iterative_multihop=true, abstain_threshold=0.5
    return Nexus16Engine(cfg)


def manual_seed(engine: Nexus16Engine):
    """Path A: hand-formed triples that mirror what Gemini SHOULD extract."""
    facts = [
        Fact(subject="France", relation="located_in", object="Western Europe"),
        Fact(subject="France", relation="has_capital", object="Paris"),
        Fact(subject="Paris", relation="located_on", object="Seine"),
        Fact(subject="Paris", relation="is_in", object="France"),
        Fact(subject="Germany", relation="located_in", object="Western Europe"),
        Fact(subject="Germany", relation="has_capital", object="Berlin"),
        Fact(subject="Berlin", relation="located_on", object="Spree"),
        Fact(subject="Japan", relation="located_in", object="East Asia"),
        Fact(subject="Japan", relation="has_capital", object="Tokyo"),
        Fact(subject="Tokyo", relation="located_on", object="Pacific"),
        # Add Continent links so multi-hop can traverse to "Europe" / "Asia"
        Fact(subject="Western Europe", relation="part_of", object="Europe"),
        Fact(subject="East Asia", relation="part_of", object="Asia"),
    ]
    engine.factgraph.add_facts(facts)
    for f in facts:
        engine.store.upsert_fact(f)


def run_path(label: str, *, use_gemini: bool, seed_via: str):
    print(f"\n=== {label} ===")
    tmp = Path(tempfile.mkdtemp(prefix=f"probe_e2e_{seed_via}_"))
    engine = make_engine(tmp, use_gemini=use_gemini)

    if seed_via == "manual":
        manual_seed(engine)
    elif seed_via == "ingest":
        # Real Gemini extraction
        formatted = engine.ingest_text(
            PARAGRAPH, source="probe_paragraph", domain="geography"
        )
        print(f"  Gemini extracted {len(formatted)} formatted facts")
        # Also report the facts in the graph for inspection
        print(f"  Facts now in graph: {len(engine.factgraph.facts)}")
        for f in engine.factgraph.facts[:15]:
            print(f"    - ({f.subject}, {f.relation}, {f.object})")

    print(f"\n  {'question':<60} {'answer':<25} {'expected':<15} {'route':<22} {'conf':>5}")
    print("  " + "-" * 130)
    correct = 0
    abstained = 0
    total_answerable = 0
    for q, expected in QUESTIONS:
        try:
            res = engine.query(q)
        except Exception as exc:
            print(f"  [CRASH] q={q!r:<58} -> {type(exc).__name__}: {exc}")
            continue
        ans_short = (res.answer[:22] + "..") if len(res.answer) > 24 else res.answer
        exp_str = "(abstain)" if expected is None else expected
        ok = "OK" if (
            (expected is None and res.route == "abstain") or
            (expected is not None and expected.lower() in res.answer.lower())
        ) else "MISS"
        if expected is not None:
            total_answerable += 1
            if expected.lower() in res.answer.lower():
                correct += 1
        if res.route == "abstain":
            abstained += 1
        print(
            f"  [{ok:<4}] {q[:58]!r:<60} {ans_short!r:<25} {exp_str!r:<15} "
            f"{res.route[:20]:<22} {res.confidence:>5.2f}"
        )
    print(f"\n  EM on answerable: {correct}/{total_answerable}")
    print(f"  Abstentions: {abstained}")


def main():
    print("End-to-end real-world honesty probe")
    run_path("Path A: manual triples (no Gemini extraction)",
             use_gemini=False, seed_via="manual")
    run_path("Path B: Gemini-extracted from natural-language paragraph",
             use_gemini=True, seed_via="ingest")


if __name__ == "__main__":
    main()
