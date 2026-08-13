"""Probe Step 3 (iterative_multihop) under paraphrased queries.

Step 3 rests on the assumption that BM25 + RelationRegistry resolve
paraphrased relation surface forms to canonical relations BEFORE traversal.
This probe checks that assumption end-to-end:

1. canonical: query uses the exact relation token stored on the fact.
2. registry_alias: query uses a relation surface form that the registry
   has an alias for (e.g. "capital" -> "capital_of").
3. paraphrase: query uses a relation surface form NOT in the registry
   ("located in" vs "is in" vs "geographic region of").
4. nl_wrapper: full natural-language wrapper around either form.

For each variant we measure (a) whether BM25 retrieves the canonical
seed fact, (b) whether suggest_relation_chain returns the right chain,
(c) whether the final answer would be reachable via traversal.
"""

from __future__ import annotations

import sys

sys.path.insert(0, "src")

from nexus16.factgraph import FactGraph  # noqa: E402
from nexus16.types import Fact  # noqa: E402


CHAINS = [
    # (subject, r1, bridge, r2, target)
    ("France", "has_capital", "Paris", "located_in", "Europe"),
    ("Japan", "has_capital", "Tokyo", "located_in", "Asia"),
    ("Brazil", "has_capital", "Brasilia", "located_in", "South_America"),
    ("Egypt", "has_capital", "Cairo", "located_in", "Africa"),
    ("Australia", "has_capital", "Canberra", "located_in", "Oceania"),
]


def build_graph() -> FactGraph:
    fg = FactGraph()
    for subj, r1, bridge, r2, tgt in CHAINS:
        fg.add_fact(Fact(subject=subj, relation=r1, object=bridge))
        fg.add_fact(Fact(subject=bridge, relation=r2, object=tgt))
    return fg


def run_variants():
    """For each chain, build query variants and measure."""
    fg = build_graph()
    variants = {}
    # canonical: uses underscored relation form
    variants["canonical"] = lambda subj: f"located_in of has_capital of {subj}"
    # registry_alias: registry has "capital" -> "capital_of" but our facts
    # use "has_capital", so this also doubles as a paraphrase test for r1.
    variants["registry_alias_r1"] = lambda subj: f"located_in of capital of {subj}"
    # paraphrase: human-readable
    variants["paraphrase_natural"] = lambda subj: f"continent of capital of {subj}"
    # nl_wrapper: full sentence
    variants["nl_wrapper"] = lambda subj: f"What continent is the capital of {subj} in?"
    # nl_wrapper_alt: different surface form
    variants["nl_wrapper_alt"] = lambda subj: f"In which continent is {subj}'s capital located?"

    results = {name: {"bm25_seed": 0, "chain_match": 0, "traversal_em": 0}
               for name in variants}

    for subj, r1, bridge, r2, tgt in CHAINS:
        for name, q_fn in variants.items():
            q = q_fn(subj)
            seeds = fg.bm25.search(q)[:3]
            # 1. did BM25 surface a seed pointing at our subject?
            seed_hit = any(s.subject == subj and s.object == bridge for s in seeds)
            if seed_hit:
                results[name]["bm25_seed"] += 1
            # 2. does suggest_relation_chain return the right (subject, [r1, r2])?
            candidates = fg.suggest_relation_chain(q, max_hops=2, max_candidates=5)
            chain_match = any(
                start == subj and chain[:2] == [r1, r2]
                for start, chain in candidates
            )
            if chain_match:
                results[name]["chain_match"] += 1
            # 3. Given the chain, can we traverse to tgt?
            for start, chain in candidates:
                if start != subj:
                    continue
                full = fg.traverse_path(start, chain)
                if full and len(full) >= 2 and full[-1].target == tgt:
                    results[name]["traversal_em"] += 1
                    break
    return results


def main():
    n = len(CHAINS)
    print(f"Step 3 paraphrase probe — {n} chains, FactGraph + BM25 + RelationRegistry")
    print(f"{'variant':<26} {'bm25_seed':>10} {'chain_match':>13} {'traversal_em':>14}")
    print("-" * 70)
    res = run_variants()
    for name, r in res.items():
        bm = r["bm25_seed"] / n
        cm = r["chain_match"] / n
        tr = r["traversal_em"] / n
        print(f"{name:<26} {bm:>10.2f} {cm:>13.2f} {tr:>14.2f}")


if __name__ == "__main__":
    main()
