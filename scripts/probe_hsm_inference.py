"""Benefit characterization probe for HSM-keyed multi-hop inference.

Compares three retrieval modes on a chain-trained corpus:
  A. HSM-keyed (untrained baseline) — random expectation 1/|continents| = 0.20
  B. HSM-keyed after 10 cycles of chain replay — the lab's hypothesized
     "single-pass multi-hop" capability
  C. Engine.query() with FactGraph + iterative path (current default)

If B substantially beats A, integrate HSM-keyed inference as a parallel
engine path. If B ~= A, the chain replay doesn't produce queryable
parametric memory regardless of how we wire it.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, "src")

from nexus16.amm import AMMConfig, AssociativeMemoryModule  # noqa: E402
from nexus16.config import load_config  # noqa: E402
from nexus16.engine import Nexus16Engine  # noqa: E402
from nexus16.factgraph import FactGraph  # noqa: E402
from nexus16.hsm import HolonomicSequenceModel, HSMConfig  # noqa: E402
from nexus16.hsm_inference import HSMKeyedRetriever  # noqa: E402
from nexus16.sleep import SleepEngine  # noqa: E402
from nexus16.types import Fact, FormattedFact  # noqa: E402


CONTINENTS = ["Europe", "Asia", "Africa", "Oceania", "Americas"]
N_CHAINS = 20
N_CYCLES = 10
SEED = 137


def make_sleep(d_model: int = 32) -> SleepEngine:
    hsm = HolonomicSequenceModel(
        HSMConfig(d_model=d_model, metric_hidden=d_model, scale_net_hidden=d_model)
    )
    amm = AssociativeMemoryModule(
        AMMConfig(n_slots=64, d_key=d_model, d_value=d_model, top_k_read=2)
    )
    return SleepEngine(
        hsm=hsm,
        amm=amm,
        factgraph=FactGraph(),
        buffer_base_size=32,
        config={"consolidation": {"chain_ratio": 0.20, "chain_ratio_min": 0.10}},
    )


def build_chains(n: int):
    facts = []
    for i in range(n):
        country = f"Country{i:02d}"
        city = f"City{i:02d}"
        continent = CONTINENTS[i % len(CONTINENTS)]
        facts.append(Fact(subject=country, relation="has_capital", object=city, confidence=1.0))
        facts.append(Fact(subject=city, relation="located_in", object=continent, confidence=1.0))
    return facts


def measure_retriever(retriever: HSMKeyedRetriever, n_probes: int = 20) -> float:
    correct = 0
    for i in range(n_probes):
        country = f"Country{i:02d}"
        expected = CONTINENTS[i % len(CONTINENTS)]
        res = retriever.retrieve(
            f"continent of capital of {country}", candidates=CONTINENTS
        )
        if res.answer == expected:
            correct += 1
    return correct / n_probes


def measure_engine(engine: Nexus16Engine, n_probes: int = 20) -> float:
    correct = 0
    for i in range(n_probes):
        country = f"Country{i:02d}"
        expected = CONTINENTS[i % len(CONTINENTS)]
        res = engine.query(f"continent of capital of {country}")
        if res.answer == expected:
            correct += 1
    return correct / n_probes


def main():
    print(f"HSM inference benefit probe -- {N_CHAINS} chains, {N_CYCLES} cycles, seed={SEED}\n")
    facts = build_chains(N_CHAINS)
    formatted = [FormattedFact(fact=f, text=f.as_sentence(), domain="geo") for f in facts]
    random_baseline = 1 / len(CONTINENTS)

    # A. Untrained HSM-keyed retriever
    torch.manual_seed(SEED)
    sleep_a = make_sleep()
    em_a = measure_retriever(HSMKeyedRetriever(sleep_a.hsm, sleep_a.amm))

    # B. Chain-trained HSM-keyed retriever (10 cycles)
    torch.manual_seed(SEED)
    sleep_b = make_sleep()
    for f in facts:
        sleep_b.factgraph.add_fact(f)
    sleep_b.run_acquisition(formatted)
    for _ in range(N_CYCLES):
        sleep_b.run_consolidation()
    em_b = measure_retriever(HSMKeyedRetriever(sleep_b.hsm, sleep_b.amm))

    # C. Engine.query() with FactGraph + iterative (current default)
    tmp = Path(tempfile.mkdtemp(prefix="probe_hsm_inf_"))
    cfg = load_config()
    cfg["storage"]["sqlite_path"] = str(tmp / "n.sqlite")
    cfg["answering"]["use_gemini"] = False
    cfg["inference"]["abstain_threshold"] = 0.0
    engine = Nexus16Engine(cfg)
    engine.factgraph.add_facts(facts)
    for f in facts:
        engine.store.upsert_fact(f)
    em_c = measure_engine(engine)

    print(f"{'mode':<48} {'em':>6} {'vs random':>12}")
    print("-" * 70)
    print(f"{'random baseline (1/|continents|)':<48} {random_baseline:>6.2f}")
    print(f"{'A. HSM-keyed, untrained':<48} {em_a:>6.2f} {em_a - random_baseline:>+12.2%}")
    print(f"{'B. HSM-keyed, 10 cycles chain replay':<48} {em_b:>6.2f} {em_b - random_baseline:>+12.2%}")
    print(f"{'C. engine.query() (FactGraph + iterative)':<48} {em_c:>6.2f} {em_c - random_baseline:>+12.2%}")
    print()

    lift = em_b - em_a
    print("Verdict:")
    print(f"  Chain replay lift over untrained:  {lift:+.2f}")
    print(f"  Trained HSM-keyed beats random by: {em_b - random_baseline:+.2%}")
    print(f"  Trained HSM-keyed vs engine path:  {em_b:.2f} vs {em_c:.2f}")
    if em_b > 0.40:
        print("  -> INTEGRATE: HSM-keyed retrieval has real signal.")
    else:
        print("  -> DO NOT integrate: HSM-keyed retrieval is at random.")
        print("     The AMM stores write_value_proj(pooled_chain_text), not")
        print("     entity-keyed information. Training objective doesn't")
        print("     optimize for query->answer lookup. Architecture redesign")
        print("     would be needed to make this useful.")


if __name__ == "__main__":
    main()
