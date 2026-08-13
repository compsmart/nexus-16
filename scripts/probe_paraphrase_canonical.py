"""Honest test: can the system match paraphrased + canonicalized references?

The hard case the user asked about:
  Fact: "my favorite car is a bmw"
  Question: "what vehicle do i like?"

The match requires four things at once:
  1. Pronoun resolution: "I"/"my"/"me" -> the same subject
  2. Relation synonymy: "favorite" ~ "like"
  3. Category implication: BMW -> vehicle (subclass of car)
  4. Question form: "what X" -> retrieve object of type X

This is the test where Gemini's pretrained world knowledge is doing the heavy
lifting on the production path. The local-only path needs explicit relation
matching and has no notion of categories.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "src")

from nexus16.config import load_config  # noqa: E402
from nexus16.engine import Nexus16Engine  # noqa: E402
from nexus16.types import Fact  # noqa: E402


PARAGRAPH = "My favorite car is a BMW. I also love sushi and play guitar."


QUESTIONS = [
    # Direct paraphrase, same surface form
    ("What is my favorite car?", "BMW"),
    # Pronoun + relation synonym
    ("What car do I like?", "BMW"),
    # Pronoun + relation synonym + category jump
    ("What vehicle do I like?", "BMW"),
    # Different sentence subject
    ("What food do I love?", "sushi"),
    # Relation synonym + category jump
    ("What instrument do I play?", "guitar"),
    # No-knowledge case
    ("What language do I speak?", None),  # should abstain
]


def make_engine(tmp: Path, *, use_gemini: bool) -> Nexus16Engine:
    cfg = load_config()
    cfg["storage"]["sqlite_path"] = str(tmp / "n.sqlite")
    cfg["answering"]["use_gemini"] = use_gemini
    return Nexus16Engine(cfg)


def manual_seed(engine: Nexus16Engine):
    """What you'd get if a user typed in their preferences as triples,
    or if Gemini extracted them in a literal way."""
    facts = [
        Fact(subject="I", relation="favorite_car", object="BMW"),
        Fact(subject="I", relation="loves", object="sushi"),
        Fact(subject="I", relation="plays", object="guitar"),
    ]
    engine.factgraph.add_facts(facts)
    for f in facts:
        engine.store.upsert_fact(f)


def run_path(label: str, *, use_gemini: bool, seed_via: str):
    print(f"\n=== {label} ===")
    tmp = Path(tempfile.mkdtemp(prefix=f"probe_para_{seed_via}_"))
    engine = make_engine(tmp, use_gemini=use_gemini)

    if seed_via == "manual":
        manual_seed(engine)
        print("  Seeded with: (I, favorite_car, BMW), (I, loves, sushi), (I, plays, guitar)")
    elif seed_via == "ingest":
        formatted = engine.ingest_text(
            PARAGRAPH, source="probe", domain="personal"
        )
        print(f"  Gemini extracted {len(engine.factgraph.facts)} unique facts:")
        for f in engine.factgraph.facts:
            print(f"    - ({f.subject}, {f.relation}, {f.object})")

    print(f"\n  {'question':<40} {'answer':<20} {'expected':<10} {'route':<22} {'conf':>5}")
    print("  " + "-" * 105)
    correct = 0
    answerable = 0
    for q, expected in QUESTIONS:
        try:
            res = engine.query(q)
        except Exception as exc:
            print(f"  [CRASH] {q!r:<38} -> {type(exc).__name__}")
            continue
        ans = res.answer
        ans_short = (ans[:18] + "..") if len(ans) > 20 else ans
        if expected is None:
            ok = res.answer == "" or res.route == "abstain"
            exp_str = "(abstain)"
        else:
            answerable += 1
            ok = expected.lower() in ans.lower()
            if ok:
                correct += 1
            exp_str = expected
        marker = "OK" if ok else "MISS"
        print(
            f"  [{marker:<4}] {q[:38]!r:<40} {ans_short!r:<20} {exp_str!r:<10} "
            f"{res.route[:20]:<22} {res.confidence:>5.2f}"
        )
    print(f"\n  EM on answerable: {correct}/{answerable}")


def main():
    print("Paraphrase + canonical-name probe")
    print(f"Source paragraph: {PARAGRAPH!r}")
    run_path("Path A: hand-formed triples, no Gemini",
             use_gemini=False, seed_via="manual")
    run_path("Path B: Gemini ingestion + Gemini answers",
             use_gemini=True, seed_via="ingest")


if __name__ == "__main__":
    main()
