"""Seed the NEXUS-16 SQLite store with the committed demo corpus.

Run this once after cloning and the CLI and web UI are immediately usable:

    python scripts/seed_demo.py
    nexus16 query "What continent is the capital of France in?"
    nexus16 web

No GOOGLE_API_KEY is required. Facts are written straight into the FactGraph
and SQLite store, bypassing the Gemini extraction path (which is only needed
to turn raw prose into triples). Answering runs with `use_gemini=false`, so
every answer you see is the deterministic FactGraph + BM25 route.

    python scripts/seed_demo.py --check     # seed, then run the demo questions
    python scripts/seed_demo.py --reset     # drop the existing store first
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nexus16.config import load_config  # noqa: E402
from nexus16.engine import Nexus16Engine  # noqa: E402
from nexus16.types import Fact  # noqa: E402

DEMO_PATH = ROOT / "data" / "demo_facts.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--check", action="store_true",
                    help="run the demo question set after seeding")
    ap.add_argument("--reset", action="store_true",
                    help="delete the existing SQLite store before seeding")
    ap.add_argument("--domains", default="geography",
                    help='comma-separated domains to seed, or "all". Default is '
                         '"geography" -- the corpus the traversal is validated on. '
                         'See README "Known limitations" before using "all".')
    ap.add_argument("--gemini", action="store_true",
                    help="use the Gemini evidence answerer for --check instead of "
                         "the deterministic FactGraph route (needs GOOGLE_API_KEY)")
    args = ap.parse_args()

    with DEMO_PATH.open(encoding="utf-8") as fh:
        demo = json.load(fh)

    config = load_config(args.config)
    # Default off: the demo should be reproducible and key-free. --gemini turns
    # on the evidence answerer, which is what fixes natural-language multi-hop
    # phrasings the deterministic traversal returns the bridge fact for.
    config["answering"]["use_gemini"] = args.gemini

    db_path = ROOT / config["storage"]["sqlite_path"]
    if args.reset and db_path.exists():
        db_path.unlink()
        print(f"[seed] removed {db_path}")
    db_path.parent.mkdir(parents=True, exist_ok=True)

    engine = Nexus16Engine(config)

    if args.domains == "all":
        wanted = list(demo["domains"])
    else:
        wanted = [d.strip() for d in args.domains.split(",") if d.strip()]
        unknown = [d for d in wanted if d not in demo["domains"]]
        if unknown:
            ap.error(f"unknown domain(s): {unknown}. "
                     f"Available: {sorted(demo['domains'])}")

    n = 0
    for domain in wanted:
        triples = demo["domains"][domain]
        for subject, relation, obj in triples:
            fact = Fact(subject=subject, relation=relation, object=obj, confidence=1.0)
            fact.metadata["domain"] = domain
            engine.factgraph.add_fact(fact)
            engine.store.upsert_fact(fact)
            n += 1

    print(f"[seed] {n} facts from {wanted} -> {db_path}")
    print("[seed] ready: `nexus16 query \"...\"` or `nexus16 web`")

    if not args.check:
        return 0

    print()
    hits = 0
    cases = [c for c in demo["demo_questions"] if c["domain"] in wanted or not c["domain"]]
    for case in cases:
        result = engine.query(case["q"])
        answer = (result.answer or "").strip()
        correct = answer == case["expect"]
        hits += correct
        mark = "OK  " if correct else "MISS"
        label = f"{case['hops']}-hop" if case["hops"] else "unknown"
        print(f"[{mark}] ({label}) {case['q']}")
        print(f"         expected={case['expect']!r}  answer={answer!r}  route={result.route}")

    mode = "Gemini evidence answerer" if args.gemini else "no LLM in the loop"
    print(f"\n[seed] {hits}/{len(cases)} exact match ({mode}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
