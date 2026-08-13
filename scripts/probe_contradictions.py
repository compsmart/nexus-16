"""Real-world robustness probe: contradictory / conflicting facts.

In real ingestion, raw text may produce conflicting (subject, relation, object)
triples — two sources disagree, OR the user inputs corrections without explicit
revision. The FactGraph's add_fact doesn't dedup on (subject, relation), it
just appends an edge. What does engine.query() return?

This probe characterizes:
1. High-vs-low confidence: does higher confidence win?
2. Identical confidence: deterministic answer?
3. Older-vs-newer: does later add win? (BM25 is order-agnostic by design.)

It's a characterization probe — not a test. We don't necessarily WANT high
confidence to win (the user might have good reason to add a low-confidence
correction); we want to KNOW the behavior so we can document it.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "src")

from nexus16.config import load_config  # noqa: E402
from nexus16.engine import Nexus16Engine  # noqa: E402
from nexus16.types import Fact  # noqa: E402


def fresh(tmp: Path) -> Nexus16Engine:
    cfg = load_config()
    cfg["storage"]["sqlite_path"] = str(tmp / "n.sqlite")
    cfg["answering"]["use_gemini"] = False
    cfg["inference"]["iterative_multihop"] = True
    return Nexus16Engine(cfg)


def case(name, *facts, query):
    tmp = Path(tempfile.mkdtemp(prefix="probe_contra_"))
    e = fresh(tmp)
    for f in facts:
        e.factgraph.add_fact(f)
        e.store.upsert_fact(f)
    res = e.query(query)
    print(f"[{name:<40}] q={query!r}")
    print(f"  -> answer={res.answer!r:<20} confidence={res.confidence:.3f} route={res.route}")
    return res.answer


def main():
    print("Contradictions probe — what does engine.query() return when facts conflict?\n")

    # 1. Same confidence, both contradictory facts.
    case("same-confidence Paris vs Lyon",
         Fact(subject="France", relation="has_capital", object="Paris", confidence=1.0),
         Fact(subject="France", relation="has_capital", object="Lyon", confidence=1.0),
         query="capital of France")

    # 2. Higher-confidence Paris, lower-confidence Lyon.
    case("higher-conf Paris > lower Lyon",
         Fact(subject="France", relation="has_capital", object="Paris", confidence=0.95),
         Fact(subject="France", relation="has_capital", object="Lyon", confidence=0.30),
         query="capital of France")

    # 3. Reversed: lower Paris, higher Lyon.
    case("lower-conf Paris < higher Lyon",
         Fact(subject="France", relation="has_capital", object="Paris", confidence=0.30),
         Fact(subject="France", relation="has_capital", object="Lyon", confidence=0.95),
         query="capital of France")

    # 4. Three-way: medium, high, low.
    case("3-way medium/high/low",
         Fact(subject="France", relation="has_capital", object="Paris", confidence=0.50),
         Fact(subject="France", relation="has_capital", object="Lyon", confidence=0.95),
         Fact(subject="France", relation="has_capital", object="Marseille", confidence=0.20),
         query="capital of France")

    # 5. Order swapped — does insertion order matter?
    print("\nOrder dependence (same confidence):")
    a = case("Paris first",
             Fact(subject="France", relation="has_capital", object="Paris", confidence=1.0),
             Fact(subject="France", relation="has_capital", object="Lyon", confidence=1.0),
             query="capital of France")
    b = case("Lyon first",
             Fact(subject="France", relation="has_capital", object="Lyon", confidence=1.0),
             Fact(subject="France", relation="has_capital", object="Paris", confidence=1.0),
             query="capital of France")
    print(f"\n  insertion order {'MATTERS' if a != b else 'does NOT matter'} (Paris-first={a!r}, Lyon-first={b!r})")


if __name__ == "__main__":
    main()
