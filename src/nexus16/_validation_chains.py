"""Synthetic 2-hop chain dataset + closed-set EM eval primitive.

Shared between `nexus16.validation` and `scripts/train_remote.py` so the
arm A vs arm B comparison uses identical data and identical scoring.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from nexus16.types import Fact
from nexus16.utils import hash_embedding


@dataclass(slots=True)
class ChainPair:
    f1: Fact
    f2: Fact


def build_synthetic_chains(n: int, seed: int) -> list[ChainPair]:
    rng = random.Random(seed)
    chains: list[ChainPair] = []
    for i in range(n):
        a = f"A{i:04d}_{rng.randint(0, 9999):04d}"
        b = f"B{i:04d}_{rng.randint(0, 9999):04d}"
        c = f"C{i:04d}_{rng.randint(0, 9999):04d}"
        chains.append(
            ChainPair(
                f1=Fact(subject=a, relation="r1", object=b, confidence=1.0),
                f2=Fact(subject=b, relation="r2", object=c, confidence=1.0),
            )
        )
    return chains


def split_chains(
    chains: list[ChainPair],
    holdout: int,
    seed: int,
) -> tuple[list[ChainPair], list[ChainPair]]:
    rng = random.Random(seed)
    indices = list(range(len(chains)))
    rng.shuffle(indices)
    holdout_idx = set(indices[:holdout])
    train: list[ChainPair] = []
    test: list[ChainPair] = []
    for i, ch in enumerate(chains):
        (test if i in holdout_idx else train).append(ch)
    test_mids = {ch.f1.object for ch in test}
    train = [ch for ch in train if ch.f1.object not in test_mids and ch.f2.subject not in test_mids]
    return train, test


def closed_set_em(
    *,
    hsm,
    amm,
    holdout: list[ChainPair],
    device: torch.device,
) -> tuple[float, float]:
    """Closed-set classifier EM: predict argmax cosine over the candidate set.

    Returns (one_hop_em, two_hop_em). Random baseline = 1/len(holdout).
    """
    if not holdout:
        return 0.0, 0.0
    d_model = hsm.d_model
    candidates_b = [hash_embedding(ch.f1.object, d_model, device=device) for ch in holdout]
    candidates_c = [hash_embedding(ch.f2.object, d_model, device=device) for ch in holdout]
    cand_b = torch.stack(candidates_b)
    cand_c = torch.stack(candidates_c)

    def predict_idx(query_text: str, candidate_matrix: torch.Tensor) -> int:
        emb = hash_embedding(query_text, d_model, device=device).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            pooled, _ = hsm(emb)
            value, _, _ = amm.read(pooled)
        sims = torch.nn.functional.cosine_similarity(
            value.squeeze(0).unsqueeze(0), candidate_matrix, dim=-1
        )
        return int(torch.argmax(sims).item())

    one_hop_correct = 0
    two_hop_correct = 0
    for i, ch in enumerate(holdout):
        q1 = f"{ch.f1.relation.replace('_', ' ')} of {ch.f1.subject}"
        if predict_idx(q1, cand_b) == i:
            one_hop_correct += 1
        q2 = (
            f"{ch.f2.relation.replace('_', ' ')} of "
            f"{ch.f1.relation.replace('_', ' ')} of {ch.f1.subject}"
        )
        if predict_idx(q2, cand_c) == i:
            two_hop_correct += 1
    n = len(holdout)
    return one_hop_correct / n, two_hop_correct / n
