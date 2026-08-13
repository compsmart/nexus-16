"""Probe whether our RelationRegistry + BM25 approach has a real
relation-synonymy gap (motivation for D-3050 sentence-transformer integration).

Stores canonical facts using one relation surface form; queries with synonym
surface forms NOT in RelationRegistry. Measures hop-1 EM. If EM drops, ST
integration would help. If EM is fine, the existing entity-overlap heuristic
already absorbs synonymy and we don't need ST.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "src")

from nexus16.config import load_config  # noqa: E402
from nexus16.engine import Nexus16Engine  # noqa: E402
from nexus16.types import Fact  # noqa: E402


# Each row: (subject, stored_relation, object, query_synonym_phrases...)
# Query synonyms are NOT in RelationRegistry.
ROWS = [
    # birthplace family
    ("Einstein", "born_in", "Ulm",
     "birthplace of {s}", "where was {s} born", "{s}'s birthplace"),
    # creator family
    ("Wikipedia", "founded_by", "Wales",
     "creator of {s}", "who started {s}", "{s}'s founder"),
    # language family
    ("Spain", "speaks", "Spanish",
     "language of {s}", "which language does {s} speak", "{s}'s language"),
    # population family — relation NOT in registry at all
    ("Tokyo", "population", "37000000",
     "how many people in {s}", "size of {s}", "{s}'s population"),
    # author family
    ("Hamlet", "written_by", "Shakespeare",
     "author of {s}", "who wrote {s}", "{s}'s author"),
]


def make_engine(tmp: Path) -> Nexus16Engine:
    cfg = load_config()
    cfg["storage"]["sqlite_path"] = str(tmp / "n.sqlite")
    cfg["answering"]["use_gemini"] = False
    cfg["inference"]["iterative_multihop"] = True
    e = Nexus16Engine(cfg)
    for subj, rel, obj, *_ in ROWS:
        f = Fact(subject=subj, relation=rel, object=obj, confidence=1.0)
        e.factgraph.add_fact(f)
        e.store.upsert_fact(f)
    return e


def main():
    tmp = Path(tempfile.mkdtemp(prefix="probe_syn_"))
    engine = make_engine(tmp)
    n = len(ROWS)
    cols = max(len(r) - 3 for r in ROWS)
    totals = [0] * cols
    print(f"Relation-synonymy probe — {n} facts, {cols} synonym variants each")
    print(f"{'subject':<14} {'stored_rel':<14} " +
          " ".join(f"{'syn'+str(i):<8}" for i in range(cols)))
    print("-" * 80)
    for subj, rel, obj, *syns in ROWS:
        row = []
        for syn in syns:
            q = syn.format(s=subj)
            try:
                res = engine.query(q)
            except Exception:
                row.append(0)
                continue
            hit = 1 if res.answer.strip().lower() == obj.lower() else 0
            row.append(hit)
        for i, h in enumerate(row):
            totals[i] += h
        print(f"{subj:<14} {rel:<14} " +
              " ".join(f"{('OK' if h else '--'):<8}" for h in row))
    print("-" * 80)
    print(f"{'totals':<14} {'':<14} " +
          " ".join(f"{t}/{n:<6}" for t in totals))
    print(f"\noverall EM: {sum(totals)}/{n*cols} = {sum(totals)/(n*cols):.3f}")


if __name__ == "__main__":
    main()
