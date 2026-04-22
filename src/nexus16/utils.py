from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable

import torch

TOKEN_RE = re.compile(r"[A-Za-z0-9_'-]+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def stable_hash_int(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def hash_embedding(text: str, dim: int, *, device: torch.device | str | None = None) -> torch.Tensor:
    vector = torch.zeros(dim, dtype=torch.float32, device=device)
    tokens = tokenize(text) or [text]
    for token in tokens:
        idx = stable_hash_int(token) % dim
        sign = -1.0 if stable_hash_int("sign:" + token) % 2 else 1.0
        vector[idx] += sign
    norm = vector.norm()
    if norm > 0:
        vector = vector / norm
    return vector


def batched_hash_embeddings(
    texts: Iterable[str], dim: int, *, device: torch.device | str | None = None
) -> torch.Tensor:
    return torch.stack([hash_embedding(text, dim, device=device) for text in texts], dim=0)


def exact_match(prediction: str, target: str) -> float:
    return float(prediction.strip().lower() == target.strip().lower())


def sqrt_adaptive_size(base_size: int, n_domains: int) -> int:
    return max(base_size, int(math.ceil(base_size * math.sqrt(max(1, n_domains)))))
