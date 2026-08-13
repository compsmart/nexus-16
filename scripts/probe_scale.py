"""Real-world probe: behavior at scale.

We've validated correctness with 5-10 fact corpora. What about 100? 1000?
Two dimensions to characterize:
1. Correctness — does EM hold as the graph grows?
2. Latency — query time vs fact count.

Builds 5 graph sizes (10, 100, 500, 1000 facts), measures EM on a fixed query
set + ingestion / query latency at each scale.
"""

from __future__ import annotations

import sys
import tempfile
import time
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


def build_graph(engine, n_facts: int, n_target: int = 10, *, bulk: bool = False):
    """Insert n_facts synthetic 1-hop facts; the first n_target are 'real' subjects
    we'll query against; the rest are noise sharing relation with overlapping
    surface forms."""
    facts: list[Fact] = []
    targets = []
    for i in range(n_target):
        f = Fact(subject=f"Country{i:04d}", relation="has_capital", object=f"City{i:04d}")
        facts.append(f)
        targets.append((f.subject, f.object))
    for i in range(n_facts - n_target):
        f = Fact(subject=f"Noise{i:04d}", relation="has_capital", object=f"NoiseCity{i:04d}")
        facts.append(f)
    if bulk:
        engine.factgraph.add_facts(facts)
        for f in facts:
            engine.store.upsert_fact(f)
    else:
        for f in facts:
            engine.factgraph.add_fact(f)
            engine.store.upsert_fact(f)
    return targets


def measure(scale: int, *, bulk: bool):
    tmp = Path(tempfile.mkdtemp(prefix=f"probe_scale_{scale}_"))
    e = fresh(tmp)

    t0 = time.perf_counter()
    targets = build_graph(e, scale, bulk=bulk)
    ingest_s = time.perf_counter() - t0

    correct = 0
    t0 = time.perf_counter()
    for subj, expected in targets:
        res = e.query(f"capital of {subj}")
        if res.answer == expected:
            correct += 1
    query_s = time.perf_counter() - t0
    em = correct / len(targets)
    return {
        "scale": scale,
        "em": em,
        "ingest_s": ingest_s,
        "query_s_per_q": query_s / max(1, len(targets)),
    }


def main():
    for label, bulk in [("per-fact add_fact", False), ("bulk add_facts", True)]:
        print(f"\n=== {label} ===")
        print(f"{'scale':>6} {'em':>6} {'ingest_s':>10} {'query_ms_each':>16}")
        print("-" * 44)
        for n in [10, 100, 500, 1000]:
            r = measure(n, bulk=bulk)
            print(f"{r['scale']:>6} {r['em']:>6.2f} {r['ingest_s']:>10.2f} {r['query_s_per_q']*1000:>16.1f}")


if __name__ == "__main__":
    main()
