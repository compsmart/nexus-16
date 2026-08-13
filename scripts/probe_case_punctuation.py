"""Real-world robustness probe: case + punctuation variation.

Real users write "france", "FRANCE", "France,", and "France ." — all of which
should resolve to a stored fact whose subject is "France". This probe drives
the full Nexus16Engine over hop-1 queries with mixed casing and punctuation.

Builds on probe_end_to_end_paraphrase.py; this one is narrower (hop-1 only)
but stresses surface-form variations a paraphrase test wouldn't catch.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "src")

from nexus16.config import load_config  # noqa: E402
from nexus16.engine import Nexus16Engine  # noqa: E402
from nexus16.types import Fact  # noqa: E402


PAIRS = [
    ("France", "Paris"),
    ("Japan", "Tokyo"),
    ("Brazil", "Brasilia"),
    ("Egypt", "Cairo"),
    ("Australia", "Canberra"),
]


def make_engine(tmp: Path) -> Nexus16Engine:
    cfg = load_config()
    cfg["storage"]["sqlite_path"] = str(tmp / "n.sqlite")
    cfg["answering"]["use_gemini"] = False
    cfg["inference"]["iterative_multihop"] = True
    e = Nexus16Engine(cfg)
    for subj, obj in PAIRS:
        f = Fact(subject=subj, relation="has_capital", object=obj, confidence=1.0)
        e.factgraph.add_fact(f)
        e.store.upsert_fact(f)
    return e


def variants(subj: str):
    return [
        ("canonical", f"capital of {subj}"),
        ("lowercase", f"capital of {subj.lower()}"),
        ("uppercase", f"CAPITAL OF {subj.upper()}"),
        ("trailing_period", f"capital of {subj}."),
        ("trailing_comma", f"capital of {subj},"),
        ("question_mark", f"capital of {subj}?"),
        ("doubled_space", f"capital  of  {subj}"),
        ("apostrophe_quote", f"capital of '{subj}'"),
    ]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="probe_case_"))
    engine = make_engine(tmp)
    n = len(PAIRS)
    results = {name: 0 for name, _ in variants("X")}
    for subj, obj in PAIRS:
        for name, q in variants(subj):
            try:
                res = engine.query(q)
            except Exception:
                continue
            if res.answer.strip().lower() == obj.lower():
                results[name] += 1
    print(f"Case/punctuation probe — {n} hop-1 chains × {len(results)} variants")
    print(f"{'variant':<22} {'em':>6}")
    print("-" * 32)
    for name, hits in results.items():
        print(f"{name:<22} {hits/n:>6.2f}")


if __name__ == "__main__":
    main()
