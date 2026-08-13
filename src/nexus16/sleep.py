from __future__ import annotations

import random
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import torch

from nexus16.types import ChainSample, Fact, FormattedFact
from nexus16.utils import hash_embedding, sqrt_adaptive_size, tokenize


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
        # D-3017: composition saturates at 20% chain fraction (0.97 EM at perfect
        # hop1 retention); 25% begins eroding hop1, and 50% is deep in the
        # retention-degradation zone. Floor lowered to 10% (0.89 EM, still
        # well above the 0.30 track target) to allow tuning headroom.
        "chain_ratio": 0.20,
        "chain_ratio_min": 0.10,
        "buffer_strategy": "sqrt_adaptive",
        "buffer_base_size": 64,
        "replay_min_doms_lte7": 4,
        "replay_min_doms_gte8": 64,
        # D-3007: emitting both sentence and query surface forms for every
        # forward chain closes the format-specificity gap (single-format leaks
        # ~65%; dual-format → 0.961/0.957 across both eval formats).
        "dual_format_chains": True,
        # D-3004: random_shuffle yields the highest cross-domain gradient
        # alignment (0.239 vs round_robin 0.193 vs block 0.181) at no recall
        # cost. round_robin remains the documented fallback for sequential
        # ingestion regimes where full shuffle is infeasible.
        "sampling_strategy": "random_shuffle",
        # D-2974/D-2996: bottom-up predictive coding loss at w=0.5 eliminates
        # catastrophic forgetting (22.2% → 0%) by preventing hidden-state
        # drift across consolidation cycles. Anchor refreshes once per cycle.
        "pc_loss_enabled": True,
        "pc_loss_weight": 0.5,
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

    def sample(self, n: int, *, strategy: str = "random_shuffle") -> list[FormattedFact]:
        all_items = [item for items in self.by_domain.values() for item in items]
        if not all_items:
            return []
        k = min(n, len(all_items))
        if strategy == "random_shuffle":
            return random.sample(all_items, k=k)
        if strategy == "round_robin":
            domains = list(self.by_domain.keys())
            cursors = {d: 0 for d in domains}
            picks: list[FormattedFact] = []
            exhausted = 0
            while len(picks) < k and exhausted < len(domains):
                exhausted = 0
                for d in domains:
                    bucket = self.by_domain[d]
                    if cursors[d] < len(bucket):
                        picks.append(bucket[cursors[d]])
                        cursors[d] += 1
                        if len(picks) >= k:
                            break
                    else:
                        exhausted += 1
            if len(picks) < k:
                remaining = [it for it in all_items if it not in picks]
                random.shuffle(remaining)
                picks.extend(remaining[: k - len(picks)])
            return picks
        if strategy == "block":
            picks = []
            for bucket in self.by_domain.values():
                picks.extend(bucket)
                if len(picks) >= k:
                    break
            return picks[:k]
        raise ValueError(f"Unknown sampling_strategy: {strategy!r}")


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

    def run_consolidation(self, *, extra_chains: list[ChainSample] | None = None) -> dict:
        epochs = self._compute_sleep_epochs(self.buffer.n_domains)
        replay_min = self._compute_replay_min(self.buffer.n_domains)
        requested_replay = max(self.buffer.adaptive_size, replay_min)
        batch = self.build_replay_batch(requested_replay, extra_chains=extra_chains)
        chain_count = sum(1 for s in batch if len(s.triples) > 1)
        single_count = len(batch) - chain_count
        optimizer, lr = self._consolidation_optimizer_and_lr()
        result = {
            "optimizer": optimizer,
            "lr": lr,
            "epochs": epochs,
            "replay_items": len(batch),
            "replay_min": replay_min,
            "requested_replay_items": requested_replay,
            "chains": chain_count,
            "single_samples": single_count,
            "chain_ratio": self.config["consolidation"]["chain_ratio"],
            "chain_ratio_min": self.config["consolidation"]["chain_ratio_min"],
            "domains": self.buffer.n_domains,
            "protocol_findings": self._protocol_findings(self.buffer.n_domains, optimizer),
        }
        if self.hsm is not None and self.amm is not None and batch:
            training = self.run_training_step(batch, epochs=epochs)
            result.update(training)
        return result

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
        ratio = float(self.config["consolidation"].get("chain_ratio", 0.0))
        floor = float(self.config["consolidation"].get("chain_ratio_min", 0.0))
        if ratio < floor:
            raise ValueError(
                f"consolidation.chain_ratio ({ratio}) must be >= chain_ratio_min ({floor})"
            )

    def _protocol_findings(self, n_domains: int, optimizer: str) -> list[str]:
        findings = ["D-2696", "D-2717", "D-2724", "L-913"]
        if optimizer == "adamw_sleepopt":
            findings.append("L-920")
        if n_domains <= 3:
            findings.append("D-2739")
        if n_domains >= 8:
            findings.append("D-2738")
        return findings

    def _validate_consolidation_config_chain_ratio(self) -> None:
        ratio = float(self.config["consolidation"].get("chain_ratio", 0.0))
        floor = float(self.config["consolidation"].get("chain_ratio_min", 0.0))
        if ratio < floor:
            raise ValueError(
                f"consolidation.chain_ratio ({ratio}) must be >= chain_ratio_min ({floor})"
            )

    def _mine_chains_from_replay(self, facts: list[FormattedFact]) -> list[ChainSample]:
        chains: list[ChainSample] = []
        seen: set[tuple[tuple[str, str, str], tuple[str, str, str], str, str]] = set()
        in_replay_by_subject: dict[str, list[FormattedFact]] = defaultdict(list)
        for item in facts:
            in_replay_by_subject[item.fact.subject].append(item)
        dual_format = bool(
            self.config["consolidation"].get("dual_format_chains", True)
        )

        def emit(first: Fact, second: Fact, domain: str) -> None:
            forward_key = (first.canonical_key, second.canonical_key, "forward", "sentence")
            if forward_key not in seen:
                seen.add(forward_key)
                chains.append(
                    ChainSample(
                        text=f"{first.as_sentence()} {second.as_sentence()}",
                        triples=[first, second],
                        domain=domain,
                        direction="forward",
                        format="sentence",
                    )
                )
            if dual_format:
                # D-3006/D-3007: a query-style surface form targeting the final
                # answer (v2). Both formats share triples; training on both
                # closes the cross-format leakage gap.
                # CAVEAT (D-3034 / D-3052): dual-format is safe in our
                # continuous sleep regime (gradient signal accumulates across
                # many cycles, per D-3007). It is NOT safe as a post-hoc
                # retrofit at <200 total steps, where simultaneous dual-format
                # causes destructive gradient competition (0.704 vs 0.994 for
                # single-format). D-3052 refines the threshold: at 400 total
                # steps split across two formats both formats reach >=0.906,
                # so the issue is BUDGET, not CONCURRENCY. Sequential injection
                # is *worse* than simultaneous at any budget (catastrophic
                # overwriting). Our continuous sleep accumulates well beyond
                # 400 effective steps so we're in the safe regime by default.
                query_key = (first.canonical_key, second.canonical_key, "forward", "query")
                if query_key not in seen:
                    seen.add(query_key)
                    r1 = first.relation.replace("_", " ")
                    r2 = second.relation.replace("_", " ")
                    query_text = f"query {r2} of {r1} of {first.subject} : {second.object}."
                    chains.append(
                        ChainSample(
                            text=query_text,
                            triples=[first, second],
                            domain=domain,
                            direction="forward",
                            format="query",
                        )
                    )
            reverse_key = (second.canonical_key, first.canonical_key, "reverse", "sentence")
            if reverse_key not in seen:
                seen.add(reverse_key)
                chains.append(
                    ChainSample(
                        text=f"{second.as_sentence()} {first.as_sentence()}",
                        triples=[second, first],
                        domain=domain,
                        direction="reverse",
                        format="sentence",
                    )
                )

        for item in facts:
            mid_entity = item.fact.object
            graph = getattr(self.factgraph, "graph", None)
            if graph is not None and mid_entity in graph:
                for _, target, _, data in graph.out_edges(mid_entity, keys=True, data=True):
                    second_fact = data.get("fact")
                    if second_fact is None:
                        continue
                    if second_fact.canonical_key == item.fact.canonical_key:
                        continue
                    emit(item.fact, second_fact, item.domain)
            for next_item in in_replay_by_subject.get(mid_entity, []):
                if next_item.fact.canonical_key == item.fact.canonical_key:
                    continue
                emit(item.fact, next_item.fact, item.domain)
        return chains

    def build_replay_batch(
        self,
        n: int,
        *,
        extra_chains: list[ChainSample] | None = None,
    ) -> list[ChainSample]:
        strategy = str(
            self.config["consolidation"].get("sampling_strategy", "random_shuffle")
        )
        replay = self.buffer.sample(n, strategy=strategy)
        if not replay and not extra_chains:
            return []
        self._validate_consolidation_config_chain_ratio()
        floor = float(self.config["consolidation"]["chain_ratio_min"])
        target_ratio = float(self.config["consolidation"]["chain_ratio"])

        mined = self._mine_chains_from_replay(replay)
        chains: list[ChainSample] = list(extra_chains or []) + mined
        singles: list[ChainSample] = [
            ChainSample(
                text=item.fact.as_sentence(),
                triples=[item.fact],
                domain=item.domain,
                direction="forward",
            )
            for item in replay
        ]

        target_total = max(len(replay), 1)
        target_chain_count = int(round(target_total * target_ratio))
        target_chain_count = max(target_chain_count, int((floor * target_total) + 0.999))
        target_chain_count = min(target_chain_count, len(chains))

        if target_chain_count == 0 and chains and floor > 0 and target_total > 0:
            target_chain_count = min(1, len(chains))

        random.shuffle(chains)
        random.shuffle(singles)
        selected_chains = chains[:target_chain_count]
        remaining = max(0, target_total - len(selected_chains))
        batch = selected_chains + singles[:remaining]
        random.shuffle(batch)
        return batch

    def run_training_step(
        self,
        batch: list[ChainSample],
        *,
        epochs: int | None = None,
    ) -> dict:
        if self.hsm is None or self.amm is None or not batch:
            return {
                "loss": 0.0,
                "chain_samples": 0,
                "single_samples": 0,
                "training_epochs": 0,
                "grad_norm": 0.0,
                "amm_writes": 0,
            }
        chain_count = sum(1 for s in batch if len(s.triples) > 1)
        single_count = len(batch) - chain_count
        epochs = int(epochs) if epochs is not None else self._compute_sleep_epochs(self.buffer.n_domains)

        params = [p for p in self.hsm.parameters() if p.requires_grad]
        optimizer_name, lr = self._consolidation_optimizer_and_lr()
        if optimizer_name == "adamw_sleepopt":
            optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        else:
            optimizer = Muon(params, lr=lr)

        device = next(iter(params)).device if params else torch.device("cpu")
        d_model = self.hsm.d_model

        consolidation = self.config["consolidation"]
        pc_enabled = bool(consolidation.get("pc_loss_enabled", False))
        pc_weight = float(consolidation.get("pc_loss_weight", 0.0))
        pc_anchor: torch.nn.Module | None = None
        if pc_enabled and pc_weight > 0.0:
            pc_anchor = deepcopy(self.hsm)
            pc_anchor.eval()
            for p in pc_anchor.parameters():
                p.requires_grad_(False)
            self._pc_anchor = pc_anchor

        last_loss = 0.0
        last_grad_norm = 0.0
        last_pc_residual = 0.0
        amm_writes = 0
        for _ in range(max(1, epochs)):
            for sample in batch:
                tokens = tokenize(sample.text)
                if len(tokens) < 2:
                    continue
                embeddings = torch.stack(
                    [hash_embedding(tok, d_model, device=device) for tok in tokens],
                    dim=0,
                ).unsqueeze(0)
                optimizer.zero_grad()
                seq_out, _state = self.hsm(embeddings, return_sequence=True)
                pred = seq_out[:, :-1, :]
                target = embeddings[:, 1:, :]
                base_loss = torch.nn.functional.mse_loss(pred, target)
                if pc_anchor is not None:
                    with torch.no_grad():
                        anchor_out, _ = pc_anchor(embeddings, return_sequence=True)
                    pc_residual = torch.nn.functional.mse_loss(seq_out, anchor_out)
                    loss = base_loss + pc_weight * pc_residual
                    last_pc_residual = float(pc_residual.item())
                else:
                    loss = base_loss
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                last_loss = float(loss.item())
                last_grad_norm = float(grad_norm)

                if self.amm is not None and d_model == self.amm.config.d_value:
                    with torch.no_grad():
                        pooled, _ = self.hsm(embeddings)
                        self.amm.write(pooled.detach(), force=True)
                        amm_writes += 1
        return {
            "loss": last_loss,
            "chain_samples": chain_count,
            "single_samples": single_count,
            "training_epochs": epochs,
            "grad_norm": last_grad_norm,
            "amm_writes": amm_writes,
            "pc_loss_enabled": pc_anchor is not None,
            "pc_residual": last_pc_residual,
            "pc_weight": pc_weight if pc_anchor is not None else 0.0,
        }
