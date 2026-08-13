"""Probe whether D-3037 key subtraction holds outside the synthetic regime.

The lab's setup: keys k_i = e(subj) + e(rel), values v_i = e(obj), all
unnormalized; query q = e(A) + e(r1) + e(r2). One subtraction step:
q - k*(hop1) + v*(hop1) -> hop-2 key residual; argmax over keys -> hop-2 value.

Real-world failure modes we need to test:
- Paraphrased relations: query mentions "capital of" but fact uses "has_capital".
- Natural-language wrapper tokens ("what is the", "who"), bag-of-tokens query.
- Multi-token entities and relations.

We use unnormalized hash sums (sum of signed-hash one-hots, no L2 norm) so
the additive-key math holds.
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


def unnorm_embed(text: str, dim: int = D) -> torch.Tensor:
    """Unnormalized signed-hash bag-of-tokens embedding."""
    v = torch.zeros(dim)
    for tok in tokenize(text) or [text]:
        idx = stable_hash_int(tok) % dim
        sign = -1.0 if stable_hash_int("sign:" + tok) % 2 else 1.0
        v[idx] += sign
    return v


def build_chains(n: int, seed: int):
    """Synthetic chains with surface forms we can paraphrase."""
    rng = random.Random(seed)
    relations = [
        # (canonical, paraphrase_a, paraphrase_b)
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
            "r1_canon": r1[0], "r1_para_a": r1[1], "r1_para_b": r1[2],
            "r2_canon": r2[0], "r2_para_a": r2[1], "r2_para_b": r2[2],
        })
    return chains


def build_memory(chains):
    """Store hop-1 and hop-2 keys + values from the canonical relations."""
    keys, values, labels = [], [], []
    for ch in chains:
        # hop-1 key: e(A) + e(r1_canon), value: e(B)
        keys.append(unnorm_embed(ch["a"]) + unnorm_embed(ch["r1_canon"]))
        values.append(unnorm_embed(ch["b"]))
        labels.append(("hop1", ch["a"], ch["r1_canon"], ch["b"]))
        # hop-2 key: e(B) + e(r2_canon), value: e(C)
        keys.append(unnorm_embed(ch["b"]) + unnorm_embed(ch["r2_canon"]))
        values.append(unnorm_embed(ch["c"]))
        labels.append(("hop2", ch["b"], ch["r2_canon"], ch["c"]))
    K = torch.stack(keys)
    V = torch.stack(values)
    return K, V, labels


def key_subtract_2hop(query: torch.Tensor, K: torch.Tensor, V: torch.Tensor):
    """One step: q - k* + v* -> hop2 key candidate; argmax over K."""
    # Step 1: find hop-1 key (max dot product with q)
    sims = K @ query
    hop1_idx = int(torch.argmax(sims).item())
    k_hop1 = K[hop1_idx]
    v_hop1 = V[hop1_idx]
    # Step 2: residual = q - k_hop1 + v_hop1 (should equal hop-2 key)
    residual = query - k_hop1 + v_hop1
    # Step 3: find hop-2 key
    sims2 = K @ residual
    hop2_idx = int(torch.argmax(sims2).item())
    return hop1_idx, hop2_idx


def evaluate(query_builder, chains, K, V, labels) -> float:
    """For each chain, build a query, run key-subtract, EM on final answer."""
    correct = 0
    for ch in chains:
        q = query_builder(ch)
        _, hop2_idx = key_subtract_2hop(q, K, V)
        pred_label = labels[hop2_idx]
        # Correct if the predicted hop-2 entry's value-entity is C
        if pred_label[0] == "hop2" and pred_label[3] == ch["c"]:
            correct += 1
    return correct / len(chains)


def run_seed(seed: int) -> dict:
    chains = build_chains(N_CHAINS, seed)
    K, V, labels = build_memory(chains)

    # Test 1 (D-3037 replication): clean atomic, canonical relations.
    q_clean = lambda ch: (
        unnorm_embed(ch["a"]) + unnorm_embed(ch["r1_canon"]) + unnorm_embed(ch["r2_canon"])
    )

    # Test 2: relations replaced by paraphrase A.
    q_para_a = lambda ch: (
        unnorm_embed(ch["a"]) + unnorm_embed(ch["r1_para_a"]) + unnorm_embed(ch["r2_para_a"])
    )

    # Test 3: relations replaced by paraphrase B (different surface form).
    q_para_b = lambda ch: (
        unnorm_embed(ch["a"]) + unnorm_embed(ch["r1_para_b"]) + unnorm_embed(ch["r2_para_b"])
    )

    # Test 4: NL wrapper, bag-of-tokens of the whole question string.
    q_nl = lambda ch: unnorm_embed(
        f"what is the {ch['r2_para_a']} of the {ch['r1_para_a']} of {ch['a']}"
    )

    # Test 5: NL wrapper, paraphrase B + filler.
    q_nl_noisy = lambda ch: unnorm_embed(
        f"could you please tell me about {ch['r2_para_b']} where {ch['r1_para_b']} is {ch['a']}"
    )

    return {
        "clean_canonical": evaluate(q_clean, chains, K, V, labels),
        "paraphrase_a": evaluate(q_para_a, chains, K, V, labels),
        "paraphrase_b": evaluate(q_para_b, chains, K, V, labels),
        "nl_wrapper": evaluate(q_nl, chains, K, V, labels),
        "nl_noisy": evaluate(q_nl_noisy, chains, K, V, labels),
    }


def main():
    print(f"D-3037 key subtraction probe — N_chains={N_CHAINS}, D={D}")
    print(f"{'condition':<22} " + " ".join(f"seed={s:>3}" for s in SEEDS) + "  mean")
    print("-" * 60)
    all_results = {}
    for seed in SEEDS:
        random.seed(seed)
        torch.manual_seed(seed)
        all_results[seed] = run_seed(seed)
    conds = list(all_results[SEEDS[0]].keys())
    for cond in conds:
        vals = [all_results[s][cond] for s in SEEDS]
        mean = sum(vals) / len(vals)
        row = f"{cond:<22} " + " ".join(f"  {v:.3f} " for v in vals) + f"  {mean:.3f}"
        print(row)


if __name__ == "__main__":
    main()
