"""Real-world robustness probe: graceful failure on unknown entities,
malformed queries, and out-of-graph facts.

Real users ask about things the system doesn't know. The right behavior is:
- Return an empty answer with low confidence (NOT confidently wrong)
- Don't crash on weird input (empty string, only stopwords, very long, unicode)
- Still answer correctly when the graph DOES contain the answer

This probe characterizes the engine's failure modes — what does query() return
when there's no good answer?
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
    e = Nexus16Engine(cfg)
    # Seed a small known set
    for f in [
        Fact(subject="France", relation="has_capital", object="Paris"),
        Fact(subject="Japan", relation="has_capital", object="Tokyo"),
    ]:
        e.factgraph.add_fact(f)
        e.store.upsert_fact(f)
    return e


def main():
    tmp = Path(tempfile.mkdtemp(prefix="probe_unk_"))
    e = fresh(tmp)
    print("Unknown / malformed query probe — characterize failure modes\n")

    cases = [
        # label,                        query,                                   expected_answer (None = ANY low-conf)
        ("known good",                  "capital of France",                     "Paris"),
        ("unknown entity",              "capital of Atlantis",                   ""),
        ("unknown relation",            "national_dance of France",              ""),
        ("empty string",                "",                                      ""),
        ("only stopwords",              "what is the of",                        ""),
        ("only punctuation",            "?!.,",                                  ""),
        ("very long noise",             "x " * 200 + "France",                   "Paris"),  # noisy but recoverable
        ("unicode entity name",         "capital of Frânçé",                     None),  # graceful — anything goes
        ("numeric noise",               "12345 67890 capital of France",         "Paris"),
        ("mixed-case stopwords",        "WHAT IS THE CAPITAL OF FRANCE",         "Paris"),
        ("typo in entity",              "capital of Frence",                     None),  # graceful
    ]

    crash_count = 0
    confidently_wrong = 0
    for label, q, expected in cases:
        try:
            res = e.query(q)
        except Exception as exc:
            print(f"[CRASH] {label:<28} q={q[:50]!r:<55} -> {type(exc).__name__}: {exc}")
            crash_count += 1
            continue
        ans = res.answer.strip() if res.answer else ""
        conf = res.confidence
        if expected is None:
            # graceful is fine: any answer or empty, just don't crash
            print(f"[GRACE] {label:<28} q={q[:50]!r:<55} -> ans={ans!r:<10} conf={conf:.2f}")
        elif expected == "":
            # Should be empty or very low confidence
            if ans == "":
                print(f"[OK   ] {label:<28} q={q[:50]!r:<55} -> empty conf={conf:.2f}")
            elif conf < 0.5:
                print(f"[OK?  ] {label:<28} q={q[:50]!r:<55} -> ans={ans!r} conf={conf:.2f} (low conf)")
            else:
                print(f"[WRONG] {label:<28} q={q[:50]!r:<55} -> ans={ans!r:<10} conf={conf:.2f} (CONFIDENTLY WRONG)")
                confidently_wrong += 1
        else:
            # Should match expected
            if ans.lower() == expected.lower():
                print(f"[OK   ] {label:<28} q={q[:50]!r:<55} -> ans={ans!r:<10} conf={conf:.2f}")
            else:
                print(f"[MISS ] {label:<28} q={q[:50]!r:<55} -> ans={ans!r:<10} conf={conf:.2f} expected={expected!r}")

    print(f"\nCrashes: {crash_count}")
    print(f"Confidently-wrong on unknown queries: {confidently_wrong}")


if __name__ == "__main__":
    main()
