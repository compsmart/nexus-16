"""End-to-end paraphrase probe: ingest canonical facts, query with paraphrased
natural-language questions, measure final-answer EM.

Differs from probe_iterative_paraphrase.py in that:
- this drives the full Nexus16Engine (router + factgraph + AMM) not just FactGraph
- queries go through `Nexus16Engine.query()` end-to-end
- 1-hop queries are tested too (the simpler case the user is most likely to hit)

This simulates a real conversation: facts ingested in canonical form, then a
user asks the same question multiple ways. The bar: 1-hop facts should be
trivially recoverable across paraphrases; 2-hop should hold up under the
iterative path.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "src")

from nexus16.config import load_config  # noqa: E402
from nexus16.engine import Nexus16Engine  # noqa: E402
from nexus16.types import Fact  # noqa: E402


CHAINS = [
    ("France", "has_capital", "Paris", "located_in", "Europe"),
    ("Japan", "has_capital", "Tokyo", "located_in", "Asia"),
    ("Brazil", "has_capital", "Brasilia", "located_in", "South_America"),
    ("Egypt", "has_capital", "Cairo", "located_in", "Africa"),
    ("Australia", "has_capital", "Canberra", "located_in", "Oceania"),
]


def make_engine(tmp_path: Path) -> Nexus16Engine:
    config = load_config()
    config["storage"]["sqlite_path"] = str(tmp_path / "n.sqlite")
    config["answering"]["use_gemini"] = False
    config["inference"]["iterative_multihop"] = True
    return Nexus16Engine(config)


def seed_facts(engine: Nexus16Engine):
    for subj, r1, bridge, r2, tgt in CHAINS:
        for fact in [
            Fact(subject=subj, relation=r1, object=bridge, confidence=1.0),
            Fact(subject=bridge, relation=r2, object=tgt, confidence=1.0),
        ]:
            engine.factgraph.add_fact(fact)
            engine.store.upsert_fact(fact)


def hop1_variants(subj: str, r1: str, bridge: str):
    """Five surface forms for a 1-hop query whose answer is `bridge`."""
    return [
        ("canonical", f"{r1.replace('_', ' ')} of {subj}"),
        ("registry_alias", f"capital of {subj}"),
        ("nl_natural", f"What is the capital of {subj}?"),
        ("nl_possessive", f"What is {subj}'s capital city?"),
        ("nl_inverted", f"Which city is the capital of {subj}?"),
    ]


def hop2_variants(subj: str, bridge: str, r2: str, tgt: str):
    """Five surface forms for a 2-hop query whose answer is `tgt`."""
    return [
        ("canonical", f"{r2.replace('_', ' ')} of has_capital of {subj}"),
        ("registry_alias", f"located_in of capital of {subj}"),
        ("nl_natural", f"What continent is the capital of {subj} in?"),
        ("nl_short", f"continent of capital of {subj}"),
        ("nl_inverted", f"In which continent is {subj}'s capital located?"),
    ]


def evaluate_hop1(engine: Nexus16Engine):
    results = {name: 0 for name, _ in hop1_variants("X", "r", "Y")}
    for subj, r1, bridge, _, _ in CHAINS:
        for name, q in hop1_variants(subj, r1, bridge):
            try:
                res = engine.query(q)
            except Exception:
                continue
            if res.answer.strip().lower() == bridge.strip().lower():
                results[name] += 1
    return results


def evaluate_hop2(engine: Nexus16Engine):
    results = {name: 0 for name, _ in hop2_variants("X", "Y", "r", "Z")}
    for subj, _, bridge, r2, tgt in CHAINS:
        for name, q in hop2_variants(subj, bridge, r2, tgt):
            try:
                res = engine.query(q)
            except Exception:
                continue
            if res.answer.strip().lower() == tgt.strip().lower():
                results[name] += 1
    return results


def main():
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="probe_"))
    engine = make_engine(tmp)
    seed_facts(engine)
    n = len(CHAINS)

    print(f"End-to-end paraphrase probe — {n} chains, full Nexus16Engine")
    print()
    print("HOP-1 (single-hop: 'capital of France' -> 'Paris')")
    print(f"{'variant':<20} {'em':>6}")
    print("-" * 30)
    for name, hits in evaluate_hop1(engine).items():
        print(f"{name:<20} {hits/n:>6.2f}")

    print()
    print("HOP-2 (multi-hop: 'continent of capital of France' -> 'Europe')")
    print(f"{'variant':<20} {'em':>6}")
    print("-" * 30)
    for name, hits in evaluate_hop2(engine).items():
        print(f"{name:<20} {hits/n:>6.2f}")


if __name__ == "__main__":
    main()
