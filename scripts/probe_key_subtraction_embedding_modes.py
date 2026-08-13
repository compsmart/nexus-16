"""Probe: does key subtraction need PRETRAINED semantic embeddings, or do
random/local embeddings also work?

D-3098 says GPT-2 token embeddings achieve 1.0 EM. D-3037 originally tested
with synthetic Gaussian embeddings. We want to know:

1. Does key subtraction reproduce on simple unnormalized RANDOM GAUSSIAN
   per-token embeddings (no pretraining at all) under canonical queries?
2. Does it survive PARAPHRASE under random Gaussian? (Prediction: no, because
   paraphrased relation tokens ≠ stored relation tokens, and random vectors
   for different surface forms are orthogonal-ish — no semantic clustering.)

If random Gaussian embeddings work on canonical but fail on paraphrase, then
the lab's success at 95-100% EM in D-3056/D-3098 is *load-bearing on
pretrained semantic similarity*. That tells us:
- Cheapest viable integration is a pretrained token embedding table
  (Qwen2.5 0.5B ~115MB, GPT-2 ~150MB).
- Random/local embeddings are NOT sufficient — pretraining is required.

If random Gaussian embeddings fail even on canonical, the math itself is
delicate and adoption risk is higher than the lab numbers suggest.

This probe answers both questions on the cheapest possible setup.
"""
from __future__ import annotations

import random
import sys

import torch

sys.path.insert(0, "src")

from nexus16.utils import stable_hash_int, tokenize  # noqa: E402


D = 256
N_CHAINS = 30
SEEDS = [42, 137, 256]


# ---------- embedding modes ---------------------------------------------------

def hash_embed(text: str, dim: int = D) -> torch.Tensor:
    """Lexical hash sum (the existing system's flavor, unnormalized)."""
    v = torch.zeros(dim)
    for tok in tokenize(text) or [text]:
        idx = stable_hash_int(tok) % dim
        sign = -1.0 if stable_hash_int("sign:" + tok) % 2 else 1.0
        v[idx] += sign
    return v


_GAUSS_TABLE: dict[str, torch.Tensor] = {}

def gauss_embed(text: str, dim: int = D) -> torch.Tensor:
    """Per-token Gaussian embedding table — same token → same random vector.
    Unrelated tokens are orthogonal-ish, no semantic clustering. Mimics what
    a freshly initialized (non-pretrained) embedding layer looks like."""
    v = torch.zeros(dim)
    for tok in tokenize(text) or [text]:
        if tok not in _GAUSS_TABLE:
            g = torch.Generator()
            g.manual_seed(stable_hash_int(tok) & 0x7FFFFFFF)
            _GAUSS_TABLE[tok] = torch.randn(dim, generator=g)
        v += _GAUSS_TABLE[tok]
    return v


# ---------- experiment harness -----------------------------------------------

def build_chains(n: int, seed: int):
    rng = random.Random(seed)
    relations = [
        ("has_capital", "capital of", "is the capital city of"),
        ("located_in", "is in", "geographic region of"),
        ("founded_by", "was founded by", "creator of"),
        ("born_in", "was born in", "birthplace of"),
        ("speaks", "speaks the language", "language of"),
    ]
    chains = []
    for i in range(n):
        a = f"entity_a_{i}_{rng.randint(0, 9999)}"
        b = f"entity_b_{i}_{rng.randint(0, 9999)}"
        c = f"entity_c_{i}_{rng.randint(0, 9999)}"
        r1 = relations[i % len(relations)]
        r2 = relations[(i + 1) % len(relations)]
        chains.append({
            "a": a, "b": b, "c": c,
            "r1_canon": r1[0], "r1_para_a": r1[1],
            "r2_canon": r2[0], "r2_para_a": r2[1],
        })
    return chains


def build_memory(chains, embed):
    keys, values, labels = [], [], []
    for ch in chains:
        keys.append(embed(ch["a"]) + embed(ch["r1_canon"]))
        values.append(embed(ch["b"]))
        labels.append(("hop1", ch["c"]))
        keys.append(embed(ch["b"]) + embed(ch["r2_canon"]))
        values.append(embed(ch["c"]))
        labels.append(("hop2", ch["c"]))
    return torch.stack(keys), torch.stack(values), labels


def key_subtract_2hop(query, K, V):
    sims = K @ query
    hop1_idx = int(torch.argmax(sims).item())
    residual = query - K[hop1_idx] + V[hop1_idx]
    sims2 = K @ residual
    hop2_idx = int(torch.argmax(sims2).item())
    return hop2_idx


def evaluate(query_builder, chains, K, V, labels) -> float:
    correct = 0
    for ch in chains:
        q = query_builder(ch)
        idx = key_subtract_2hop(q, K, V)
        if labels[idx][0] == "hop2" and labels[idx][1] == ch["c"]:
            correct += 1
    return correct / len(chains)


def run_for_embed(name, embed, seed):
    chains = build_chains(N_CHAINS, seed)
    K, V, labels = build_memory(chains, embed)
    canonical = lambda ch: embed(ch["a"]) + embed(ch["r1_canon"]) + embed(ch["r2_canon"])
    paraphrase = lambda ch: embed(ch["a"]) + embed(ch["r1_para_a"]) + embed(ch["r2_para_a"])
    nl = lambda ch: embed(f"what is the {ch['r2_para_a']} of the {ch['r1_para_a']} of {ch['a']}")
    return {
        "canonical": evaluate(canonical, chains, K, V, labels),
        "paraphrase": evaluate(paraphrase, chains, K, V, labels),
        "nl_wrapper": evaluate(nl, chains, K, V, labels),
    }


def main():
    print(f"Embedding-mode probe — N_chains={N_CHAINS}, D={D}\n")
    for name, embed in [("hash (lexical)", hash_embed), ("random Gaussian", gauss_embed)]:
        print(f"--- {name} ---")
        rows = []
        for seed in SEEDS:
            random.seed(seed)
            torch.manual_seed(seed)
            _GAUSS_TABLE.clear()
            r = run_for_embed(name, embed, seed)
            rows.append(r)
        conds = list(rows[0].keys())
        print(f"{'condition':<14} " + " ".join(f"seed={s:>3}" for s in SEEDS) + "  mean")
        for c in conds:
            vals = [r[c] for r in rows]
            mean = sum(vals) / len(vals)
            print(f"{c:<14} " + " ".join(f"  {v:.3f}" for v in vals) + f"  {mean:.3f}")
        print()


if __name__ == "__main__":
    main()
