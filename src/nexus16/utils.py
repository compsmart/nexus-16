from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable

import torch

TOKEN_RE = re.compile(r"[A-Za-z0-9_'-]+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


_PRONOUN_NORMALIZATION = {
    # First person -> "i"
    "i": "i", "me": "i", "my": "i", "mine": "i", "myself": "i",
    # Second person -> "you"
    "you": "you", "your": "you", "yours": "you", "yourself": "you",
    # Third person masculine -> "he"
    "he": "he", "him": "he", "his": "he", "himself": "he",
    # Third person feminine -> "she"
    "she": "she", "her": "she", "hers": "she", "herself": "she",
    # Plural first -> "we"
    "we": "we", "us": "we", "our": "we", "ours": "we", "ourselves": "we",
    # Plural third -> "they"
    "they": "they", "them": "they", "their": "they", "theirs": "they", "themselves": "they",
}


def tokenize_for_search(text: str) -> list[str]:
    """BM25-search tokenization that normalizes possessive and pronoun forms.

    Adds the bare form alongside any "X's" possessive token so document and
    query both index "France" when the surface form is "France's". Also emits
    the canonical pronoun form alongside any pronoun ("my" -> "i") so a fact
    stored as "(I, favorite_car, BMW)" matches a query like "what is my
    favorite car?". `tokenize` is kept unchanged because it backs
    `hash_embedding` and HSM training, which rely on stable token identity.
    """
    out: list[str] = []
    for raw in TOKEN_RE.findall(text):
        tok = raw.lower()
        # Strip surrounding apostrophes/dashes that aren't grammatically part
        # of the word ("'France'" -> "france", "—word—" -> "word").
        stripped = tok.strip("'-")
        if not stripped:
            continue
        out.append(stripped)
        if stripped.endswith("'s") and len(stripped) > 2:
            out.append(stripped[:-2])
        canon = _PRONOUN_NORMALIZATION.get(stripped)
        if canon and canon != stripped:
            out.append(canon)
    return out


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
