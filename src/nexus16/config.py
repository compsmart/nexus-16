from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "hsm": {
        "d_model": 256,
        "n_layers": 2,
        "metric_hidden": 128,
        "scale_net_hidden": 128,
        "scale_net_depth": 2,
        "generator_scale": 0.01,
    },
    "amm": {"n_slots": 256, "d_key": 128, "d_value": 256, "top_k_read": 5},
    "factgraph": {"bm25_top_k": 20, "max_hops": 5, "min_confidence": 0.5},
    "router": {"rank_threshold": None, "fallback_mode": "dual_query"},
    "answering": {"use_gemini": True, "evidence_top_k": 20},
    "inference": {
        "iterative_multihop": True,
        "multihop_confidence_tau": 0.6,
        "multihop_max_hops": 3,
        "multihop_max_candidates": 5,
        "abstain_threshold": 0.5,
    },
    "sleep": {
        "acquisition": {
            "optimizer": "muon",
            "lr": 3e-4,
            "replay_ratio": 1.0,
            "early_stopping": "udcs",
        },
        "consolidation": {
            "optimizer": "adamw_sleepopt",
            "adamw_lr": 0.01,
            "muon_lr": 3e-4,
            "chain_ratio": 0.50,
            "buffer_strategy": "sqrt_adaptive",
            "buffer_base_size": 64,
            "replay_min_doms_lte7": 4,
            "replay_min_doms_gte8": 64,
        },
    },
    "ingestion": {
        "extraction_model": "gemini-2.5-flash-lite",
        "extraction_passes": 2,
        "format_variants": 4,
        "google_api_key": None,
        "google_api_key_env": "GOOGLE_API_KEY",
    },
    "storage": {"sqlite_path": "artifacts/nexus16.sqlite", "artifacts_dir": "artifacts"},
}


def deep_update(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config = deepcopy(DEFAULT_CONFIG)
    if path is None:
        default_path = Path("configs/default.yaml")
        path = default_path if default_path.exists() else None
    if path is not None:
        with Path(path).open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        config = deep_update(config, loaded)
    return config
