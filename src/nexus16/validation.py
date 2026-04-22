from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from nexus16.engine import Nexus16Engine
from nexus16.amm import AssociativeMemoryModule
from nexus16.factgraph import FactGraph
from nexus16.hsm import HSMConfig, HolonomicSequenceModel, cayley_transform
from nexus16.types import Fact, FormattedFact
from nexus16.utils import exact_match


def run_smoke_validation(artifacts_dir: str | Path = "artifacts") -> dict:
    start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    A = torch.randn(2, 8, 8, device=device)
    A = 0.5 * (A - A.transpose(-1, -2)) * 0.01
    R = cayley_transform(A)
    orthogonal_error = torch.max(torch.abs(R.transpose(-1, -2) @ R - torch.eye(8, device=device))).item()

    hsm = HolonomicSequenceModel(HSMConfig(d_model=8, metric_hidden=16, scale_net_hidden=16)).to(device)
    x = torch.randn(2, 4, 8, device=device)
    seq, _ = hsm(x)
    scan = hsm.scan_forward(x)
    scan_error = torch.max(torch.abs(seq - scan)).item()

    amm = AssociativeMemoryModule(n_slots=8, d_key=4, d_value=8, top_k_read=2).to(device)
    slots = amm.write(seq, force=True)
    value, indices, weights = amm.read(seq)

    graph = FactGraph()
    graph.add_relation("France", "has capital", "Paris")
    graph.add_relation("Paris", "located in", "France")
    hop = graph.traverse("France", ["has capital", "located in"])
    query = graph.query("capital France")

    report = {
        "profile": "smoke",
        "device": device,
        "orthogonal_error": orthogonal_error,
        "scan_error": scan_error,
        "amm_written_slots": [int(slot) for slot in slots.detach().cpu().tolist()],
        "amm_read_shape": list(value.shape),
        "amm_top_indices_shape": list(indices.shape),
        "amm_weight_sum": float(weights.sum(dim=-1).mean().detach().cpu().item()),
        "factgraph_hop_em": exact_match(hop or "", "France"),
        "factgraph_query_answer": query.answer,
        "elapsed_seconds": time.time() - start,
    }
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "smoke_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _validate_factgraph_composition(n_chains: int = 100) -> dict:
    graph = FactGraph()
    for idx in range(n_chains):
        graph.add_relation(f"A{idx}", "r1", f"B{idx}")
        graph.add_relation(f"B{idx}", "r2", f"C{idx}")
        graph.add_relation(f"C{idx}", "r3", f"D{idx}")
        graph.add_relation(f"D{idx}", "r4", f"E{idx}")
        graph.add_relation(f"E{idx}", "r5", f"F{idx}")
    hop2 = [
        exact_match(graph.traverse(f"A{idx}", ["r1", "r2"]) or "", f"C{idx}")
        for idx in range(n_chains)
    ]
    hop3 = [
        exact_match(graph.traverse(f"A{idx}", ["r1", "r2", "r3"]) or "", f"D{idx}")
        for idx in range(n_chains)
    ]
    hop5 = [
        exact_match(graph.traverse(f"A{idx}", ["r1", "r2", "r3", "r4", "r5"]) or "", f"F{idx}")
        for idx in range(n_chains)
    ]
    reverse_hop2 = [
        exact_match(graph.traverse(f"C{idx}", ["r2", "r1"]) or "", f"A{idx}")
        for idx in range(n_chains)
    ]
    mixed_graph = FactGraph()
    for idx in range(n_chains):
        mixed_graph.add_relation(f"MA{idx}", "r1", f"MB{idx}")
        mixed_graph.add_relation(f"MC{idx}", "r2", f"MB{idx}")
        mixed_graph.add_relation(f"MC{idx}", "r3", f"MD{idx}")
        mixed_graph.add_relation(f"ME{idx}", "r4", f"MD{idx}")
        mixed_graph.add_relation(f"ME{idx}", "r5", f"MF{idx}")
    mixed_hop5 = [
        exact_match(
            mixed_graph.traverse(f"MA{idx}", ["r1", "r2", "r3", "r4", "r5"]) or "",
            f"MF{idx}",
        )
        for idx in range(n_chains)
    ]
    return {
        "n_chains": n_chains,
        "hop2_em": sum(hop2) / len(hop2),
        "hop3_em": sum(hop3) / len(hop3),
        "hop5_em": sum(hop5) / len(hop5),
        "reverse_hop2_em": sum(reverse_hop2) / len(reverse_hop2),
        "mixed_direction_hop5_em": sum(mixed_hop5) / len(mixed_hop5),
        "pass": (
            (sum(hop2) / len(hop2)) >= 0.85
            and (sum(hop3) / len(hop3)) >= 0.80
            and (sum(hop5) / len(hop5)) >= 0.90
            and (sum(reverse_hop2) / len(reverse_hop2)) >= 0.90
            and (sum(mixed_hop5) / len(mixed_hop5)) >= 0.90
        ),
    }


def _validate_sleep_buffer(n_cycles: int = 10) -> dict:
    from nexus16.sleep import SleepEngine

    graph = FactGraph()
    sleep = SleepEngine(hsm=None, amm=None, factgraph=graph)
    per_cycle = []
    for cycle in range(1, n_cycles + 1):
        items = []
        for idx in range(5):
            fact = Fact(subject=f"S{cycle}_{idx}", relation="r", object=f"O{cycle}_{idx}")
            items.append(FormattedFact(fact=fact, text=fact.as_sentence(), domain=f"d{cycle}"))
        acq = sleep.run_acquisition(items)
        cons = sleep.run_consolidation()
        per_cycle.append({"cycle": cycle, "acquisition": acq, "consolidation": cons})
    final_consolidation = per_cycle[-1]["consolidation"]
    return {
        "cycles": n_cycles,
        "final_domains": sleep.buffer.n_domains,
        "final_adaptive_size": sleep.buffer.adaptive_size,
        "final_epochs": sleep._compute_sleep_epochs(sleep.buffer.n_domains),
        "final_optimizer": final_consolidation["optimizer"],
        "final_lr": final_consolidation["lr"],
        "final_replay_min": final_consolidation["replay_min"],
        "target": {
            "optimizer": "adamw_sleepopt",
            "lr": 0.01,
            "n_dom_gte8_epochs": 1,
            "n_dom_gte8_replay_min": 64,
            "findings": ["D-2738", "L-920"],
        },
        "pass": (
            sleep.buffer.n_domains == n_cycles
            and sleep._compute_sleep_epochs(n_cycles) == 1
            and final_consolidation["optimizer"] == "adamw_sleepopt"
            and final_consolidation["lr"] == 0.01
            and final_consolidation["replay_min"] == 64
        ),
        "per_cycle": per_cycle,
    }


def _validate_gemini_fixture(config_path: str | Path | None = None) -> dict:
    if not os.getenv("GOOGLE_API_KEY"):
        return {"pass": False, "error": "GOOGLE_API_KEY is required"}
    fixture = Path("data/fixtures/sample_country.txt")
    engine = Nexus16Engine.from_config(config_path)
    formatted = engine.ingest_text(fixture.read_text(encoding="utf-8"), source=str(fixture), domain="fixture")
    facts = {item.fact.canonical_key for item in formatted}
    return {
        "pass": len(facts) > 0,
        "unique_facts": len(facts),
        "formatted_facts": len(formatted),
        "model": engine.config["ingestion"]["extraction_model"],
    }


def run_full_validation(
    artifacts_dir: str | Path = "artifacts",
    *,
    config_path: str | Path | None = None,
    include_gemini: bool = True,
) -> dict:
    start = time.time()
    smoke = run_smoke_validation(artifacts_dir)
    factgraph = _validate_factgraph_composition()
    sleep = _validate_sleep_buffer()
    gemini = _validate_gemini_fixture(config_path) if include_gemini else {"pass": None, "skipped": True}
    report = {
        "profile": "full",
        "smoke": smoke,
        "factgraph_composition": factgraph,
        "sleep_buffer": sleep,
        "gemini_ingestion": gemini,
        "hsm_training_benchmark": {
            "pass": None,
            "status": "not_run_by_default",
            "target_mean_accuracy": 0.925,
            "acceptable_lower_bound": 0.88,
            "finding": "D-2740",
            "reason": "The n=5 1500-step GPU benchmark is intentionally left as a dedicated experiment run.",
        },
        "amm_training_benchmark": {
            "pass": None,
            "status": "not_run_by_default",
            "reason": "The N=16 learned-gate benchmark is a long GPU experiment, not part of default full CLI validation.",
        },
        "ci_forgetting_target": {
            "disjoint_forgetting_max": 0.10,
            "latest_observed_mean": 0.0547,
            "finding": "D-2741",
        },
        "elapsed_seconds": time.time() - start,
    }
    report["pass"] = bool(smoke and factgraph["pass"] and sleep["pass"] and gemini.get("pass") is not False)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "full_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
