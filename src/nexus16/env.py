"""`.env` loading.

NEXUS-16 is the one system in the family that needs no embedding model at all:
retrieval is BM25 over fact sentences plus typed graph traversal, and the AMM
write path uses deterministic hashed token embeddings (`utils.hash_embedding`)
rather than a learned encoder. Nothing is downloaded and nothing runs locally,
which makes it the cheapest of the five to host.

Gemini is used for the two roles that genuinely need a model:

  - `ingestion.py`  -- extracting triples from raw prose
  - `answering.py`  -- synthesising an answer from retrieved evidence

Both read the key via `config["ingestion"]["google_api_key"]` or the env var
named by `google_api_key_env` (default `GOOGLE_API_KEY`). This module lets you
keep that key in a `.env` file instead; it is imported from
`nexus16/__init__.py`, so every entry point picks the file up.

See .env.example for the full set of variables.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

# src/nexus16/env.py -> src/nexus16 -> src -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]


def load_env(path: Optional[Path] = None) -> None:
    """Load KEY=VALUE lines from `.env` into os.environ.

    Real environment variables always win, so a container's injected secrets
    are never clobbered by a stray committed file. Stdlib only -- no dependency
    on python-dotenv.
    """
    env_path = Path(path) if path else REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value

    # The config default looks for GOOGLE_API_KEY only.
    if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("GEMINI_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]


def api_key() -> str:
    """The Gemini API key, or "" if none is configured."""
    load_env()
    return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or ""


def gemini_available() -> bool:
    return bool(api_key())
