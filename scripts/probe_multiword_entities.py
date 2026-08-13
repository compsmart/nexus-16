"""Real-world robustness probe: multi-word entities and name collisions.

Real ingestion produces entity names like "The University of California,
Berkeley", "New York City", or "Paris (Texas)" — and homographs where the
same surface form refers to different entities ("Apple" the fruit vs "Apple"
the company; "Paris" the city vs "Paris" the person).

This probe drives the full Nexus16Engine over:
1. Multi-word entities — does BM25 + factgraph correctly retrieve them?
2. Substring collisions — "New York" vs "New York City" vs "York"
3. Homographs — same surface form, different facts in same graph
4. Disambiguators — entity (qualifier) form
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


def case(label, facts, queries):
    """facts: list[Fact]; queries: list[(query_str, expected_answer)]"""
    tmp = Path(tempfile.mkdtemp(prefix="probe_mw_"))
    e = fresh(tmp)
    for f in facts:
        e.factgraph.add_fact(f)
        e.store.upsert_fact(f)
    print(f"\n[{label}]")
    print(f"  facts: {[(f.subject, f.relation, f.object) for f in facts]}")
    hits = 0
    for q, expected in queries:
        try:
            res = e.query(q)
        except Exception as exc:
            print(f"  q={q!r:<60} -> EXCEPTION {exc!r}")
            continue
        ok = res.answer.strip().lower() == expected.lower()
        hits += int(ok)
        marker = "OK" if ok else "MISS"
        print(f"  [{marker:<4}] q={q!r:<60} got={res.answer!r:<25} expected={expected!r}")
    print(f"  -> {hits}/{len(queries)}")
    return hits, len(queries)


def main():
    print("Multi-word entity / collision probe")

    total_hits = 0
    total_q = 0

    # 1. Multi-word entities
    h, n = case(
        "multi-word entities",
        [
            Fact(subject="New York City", relation="located_in", object="United States"),
            Fact(subject="University of California Berkeley", relation="founded_in", object="1868"),
            Fact(subject="Hong Kong", relation="located_in", object="China"),
        ],
        [
            ("located_in of New York City", "United States"),
            ("where is New York City", "United States"),
            ("Hong Kong's location", "China"),
            ("when was University of California Berkeley founded", "1868"),
        ],
    )
    total_hits += h; total_q += n

    # 2. Substring collisions: "New York" vs "New York City"
    h, n = case(
        "substring collisions",
        [
            Fact(subject="New York", relation="is_a", object="State"),
            Fact(subject="New York City", relation="is_a", object="City"),
        ],
        [
            ("what is New York", "State"),
            ("what is New York City", "City"),
        ],
    )
    total_hits += h; total_q += n

    # 3. Homographs: same surface form, two different facts.
    h, n = case(
        "homographs (same name, different facts)",
        [
            Fact(subject="Apple", relation="is_a", object="Company"),
            Fact(subject="Apple", relation="is_a", object="Fruit"),
        ],
        [
            ("what is Apple", "Company"),  # determinism: should pick one consistently
        ],
    )
    total_hits += h; total_q += n

    # 4. Disambiguators
    h, n = case(
        "disambiguator parens",
        [
            Fact(subject="Paris (France)", relation="located_in", object="Europe"),
            Fact(subject="Paris (Texas)", relation="located_in", object="United States"),
        ],
        [
            ("located_in of Paris (France)", "Europe"),
            ("Paris (Texas) location", "United States"),
        ],
    )
    total_hits += h; total_q += n

    print(f"\nTOTAL: {total_hits}/{total_q} = {total_hits/total_q:.2f}")


if __name__ == "__main__":
    main()
