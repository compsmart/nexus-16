from __future__ import annotations

import random
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import torch

from nexus16.types import FormattedFact
from nexus16.utils import sqrt_adaptive_size


class Muon(torch.optim.AdamW):
    """Pragmatic Muon placeholder with the same optimizer interface.

    The CLI records this as an implementation caveat; replacing it with a
    published Muon optimizer only requires changing this class.
    """


DEFAULT_SLEEP_CONFIG: dict[str, Any] = {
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
}


def _deep_update(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


@dataclass
class SqrtAdaptiveBuffer:
    base_size: int = 64
    by_domain: dict[str, list[FormattedFact]] = field(default_factory=lambda: defaultdict(list))

    @property
    def n_domains(self) -> int:
        return max(1, len(self.by_domain))

    @property
    def adaptive_size(self) -> int:
        return sqrt_adaptive_size(self.base_size, self.n_domains)

    def add(self, items: list[FormattedFact], domain: str = "default") -> None:
        bucket = self.by_domain[domain]
        bucket.extend(items)
        overflow = max(0, len(bucket) - self.adaptive_size)
        if overflow:
            del bucket[:overflow]

    def sample(self, n: int) -> list[FormattedFact]:
        all_items = [item for items in self.by_domain.values() for item in items]
        if not all_items:
            return []
        return random.sample(all_items, k=min(n, len(all_items)))


class SleepEngine:
    def __init__(
        self,
        hsm,
        amm,
        factgraph,
        *,
        config: dict[str, Any] | None = None,
        buffer_base_size: int | None = None,
    ):
        self.hsm = hsm
        self.amm = amm
        self.factgraph = factgraph
        self.config = _deep_update(DEFAULT_SLEEP_CONFIG, config or {})
        if buffer_base_size is not None:
            self.config["consolidation"]["buffer_base_size"] = buffer_base_size
        self._validate_consolidation_config()
        self.buffer = SqrtAdaptiveBuffer(
            base_size=int(self.config["consolidation"]["buffer_base_size"])
        )

    def run_acquisition(self, new_facts: list[FormattedFact]) -> dict:
        for formatted in new_facts:
            self.buffer.add([formatted], domain=formatted.domain)
        acquisition = self.config["acquisition"]
        return {
            "acquired": len(new_facts),
            "buffer_size": self.buffer.adaptive_size,
            "optimizer": acquisition["optimizer"],
            "lr": acquisition["lr"],
            "replay_ratio": acquisition["replay_ratio"],
            "early_stopping": acquisition["early_stopping"],
            "protocol_findings": ["D-2692", "D-2702", "L-913"],
        }

    def run_consolidation(self) -> dict:
        epochs = self._compute_sleep_epochs(self.buffer.n_domains)
        replay_min = self._compute_replay_min(self.buffer.n_domains)
        requested_replay = max(self.buffer.adaptive_size, replay_min)
        replay = self.buffer.sample(requested_replay)
        chains = self._generate_chains(replay)
        optimizer, lr = self._consolidation_optimizer_and_lr()
        return {
            "optimizer": optimizer,
            "lr": lr,
            "epochs": epochs,
            "replay_items": len(replay),
            "replay_min": replay_min,
            "requested_replay_items": requested_replay,
            "chains": len(chains),
            "chain_ratio": self.config["consolidation"]["chain_ratio"],
            "domains": self.buffer.n_domains,
            "protocol_findings": self._protocol_findings(self.buffer.n_domains, optimizer),
        }

    def _compute_sleep_epochs(self, n_domains: int) -> int:
        if n_domains <= 3:
            return 3
        if n_domains <= 7:
            return 2
        return 1

    def _compute_replay_min(self, n_domains: int) -> int:
        consolidation = self.config["consolidation"]
        if n_domains >= 8:
            return int(consolidation["replay_min_doms_gte8"])
        return int(consolidation["replay_min_doms_lte7"])

    def _consolidation_optimizer_and_lr(self) -> tuple[str, float]:
        consolidation = self.config["consolidation"]
        optimizer = str(consolidation["optimizer"])
        if optimizer == "adamw_sleepopt":
            return optimizer, float(consolidation["adamw_lr"])
        if optimizer == "muon":
            return optimizer, float(consolidation["muon_lr"])
        raise ValueError(f"Unsupported consolidation optimizer: {optimizer}")

    def _validate_consolidation_config(self) -> None:
        optimizer, lr = self._consolidation_optimizer_and_lr()
        if optimizer == "adamw_sleepopt" and abs(lr - 0.01) > 1e-12:
            raise ValueError("L-920 requires AdamW sleep consolidation lr=0.01")

    def _protocol_findings(self, n_domains: int, optimizer: str) -> list[str]:
        findings = ["D-2696", "D-2717", "D-2724", "L-913"]
        if optimizer == "adamw_sleepopt":
            findings.append("L-920")
        if n_domains <= 3:
            findings.append("D-2739")
        if n_domains >= 8:
            findings.append("D-2738")
        return findings

    def _generate_chains(self, facts: list[FormattedFact]) -> list[tuple[FormattedFact, FormattedFact]]:
        by_subject: dict[str, list[FormattedFact]] = defaultdict(list)
        for item in facts:
            by_subject[item.fact.subject].append(item)
        chains = []
        for item in facts:
            for next_item in by_subject.get(item.fact.object, []):
                chains.append((item, next_item))
        return chains
