"""Step 6 retention gate: does PC loss prevent catastrophic forgetting in our
HSM under continual learning?

Lab claim (D-2974): pc_w=0.5 reduces forgetting from 22.2% -> 0.0%.
Our gate: domain-A retention at cycle 10 >= 0.95 of cycle-5 baseline.

Design:
1. Build a SleepEngine with two HSM/AMM stacks (one with PC, one without).
2. Train each on 5 cycles of domain-A chains, then 5 cycles of domain-B
   chains. Same data, same seed.
3. Measure HSM next-token MSE on a held-out domain-A probe set:
   - At cycle 5 (just-trained baseline)
   - At cycle 10 (after domain-B interference)
4. Retention = (cycle_5_loss + eps) / (cycle_10_loss + eps). Closer to 1.0 is
   better. Without PC we expect retention much less than 1; with PC we expect
   close to 1 (D-2974: 0% forgetting).
"""
from __future__ import annotations

import sys
from copy import deepcopy

import torch

sys.path.insert(0, "src")

from nexus16.amm import AMMConfig, AssociativeMemoryModule  # noqa: E402
from nexus16.factgraph import FactGraph  # noqa: E402
from nexus16.hsm import HolonomicSequenceModel, HSMConfig  # noqa: E402
from nexus16.sleep import SleepEngine  # noqa: E402
from nexus16.types import ChainSample, Fact, FormattedFact  # noqa: E402
from nexus16.utils import hash_embedding, tokenize  # noqa: E402


SEED = 137
N_PER_DOMAIN = 20
N_PROBE = 10
N_CYCLES_PER_PHASE = 5


def domain_chains(domain: str, n: int):
    """Return formatted facts for a single domain."""
    facts = []
    for i in range(n):
        subj = f"{domain}_S{i:02d}"
        obj = f"{domain}_O{i:02d}"
        f = Fact(subject=subj, relation="r1", object=obj, confidence=1.0)
        facts.append(FormattedFact(fact=f, text=f.as_sentence(), domain=domain))
    return facts


def make_sleep(*, pc_enabled: bool, d_model: int = 32):
    hsm = HolonomicSequenceModel(
        HSMConfig(d_model=d_model, metric_hidden=d_model, scale_net_hidden=d_model)
    )
    amm = AssociativeMemoryModule(AMMConfig(n_slots=64, d_key=d_model, d_value=d_model, top_k_read=2))
    sleep = SleepEngine(
        hsm=hsm,
        amm=amm,
        factgraph=FactGraph(),
        buffer_base_size=32,
        config={
            "consolidation": {
                "pc_loss_enabled": pc_enabled,
                "pc_loss_weight": 0.5,
                "chain_ratio": 0.20,
                "chain_ratio_min": 0.10,
            }
        },
    )
    return sleep


def measure_loss(sleep: SleepEngine, probe_facts: list[FormattedFact]) -> float:
    """Mean MSE of HSM next-position prediction on probe sequences."""
    sleep.hsm.eval()
    losses: list[float] = []
    d_model = sleep.hsm.d_model
    with torch.no_grad():
        for item in probe_facts:
            tokens = tokenize(item.text)
            if len(tokens) < 2:
                continue
            embeddings = torch.stack(
                [hash_embedding(tok, d_model) for tok in tokens], dim=0
            ).unsqueeze(0)
            seq_out, _ = sleep.hsm(embeddings, return_sequence=True)
            pred = seq_out[:, :-1, :]
            target = embeddings[:, 1:, :]
            losses.append(torch.nn.functional.mse_loss(pred, target).item())
    sleep.hsm.train()
    return sum(losses) / max(1, len(losses))


def train_phase(sleep: SleepEngine, facts: list[FormattedFact], n_cycles: int):
    sleep.run_acquisition(facts)
    for _ in range(n_cycles):
        sleep.run_consolidation()


def run_one(*, pc_enabled: bool):
    torch.manual_seed(SEED)
    sleep = make_sleep(pc_enabled=pc_enabled)
    domain_a = domain_chains("A", N_PER_DOMAIN)
    domain_b = domain_chains("B", N_PER_DOMAIN)
    probe_a = domain_a[:N_PROBE]

    # Pre-training baseline (random HSM)
    pre_loss = measure_loss(sleep, probe_a)

    # Phase 1: train on domain A only
    train_phase(sleep, domain_a, N_CYCLES_PER_PHASE)
    cycle5_loss = measure_loss(sleep, probe_a)

    # Phase 2: clear buffer, train on domain B only (no domain-A replay)
    sleep.buffer.by_domain.clear()
    train_phase(sleep, domain_b, N_CYCLES_PER_PHASE)
    cycle10_loss = measure_loss(sleep, probe_a)

    return {
        "pc_enabled": pc_enabled,
        "pre_loss": pre_loss,
        "cycle5_loss": cycle5_loss,
        "cycle10_loss": cycle10_loss,
        "absolute_drift": cycle10_loss - cycle5_loss,
        "relative_drift": (cycle10_loss - cycle5_loss) / max(1e-8, cycle5_loss),
        # retention: higher is better; 1.0 = no forgetting, <1 = forgetting
        "retention": cycle5_loss / max(1e-8, cycle10_loss),
    }


def main():
    print(f"Step 6 retention gate -- {N_PER_DOMAIN} chains/domain, "
          f"{N_CYCLES_PER_PHASE} cycles/phase, seed={SEED}\n")
    rows = []
    for pc in (False, True):
        r = run_one(pc_enabled=pc)
        rows.append(r)

    print(f"{'condition':<14} {'pre_loss':>10} {'cycle5':>10} {'cycle10':>10} "
          f"{'abs_drift':>10} {'rel_drift':>10} {'retention':>10}")
    print("-" * 80)
    for r in rows:
        cond = "pc_enabled" if r["pc_enabled"] else "pc_disabled"
        print(f"{cond:<14} {r['pre_loss']:>10.4f} {r['cycle5_loss']:>10.4f} "
              f"{r['cycle10_loss']:>10.4f} {r['absolute_drift']:>+10.4f} "
              f"{r['relative_drift']:>+10.2%} {r['retention']:>10.3f}")
    print()

    no_pc, with_pc = rows
    no_pc_drift = no_pc["relative_drift"]
    with_pc_drift = with_pc["relative_drift"]
    drift_reduction = no_pc_drift - with_pc_drift

    # D-2974 prediction: PC eliminates forgetting (drift -> 0)
    # Our gate: with_pc_drift < 5%
    # And: with_pc_drift < no_pc_drift (PC helps)
    print("Pass criteria:")
    print(f"  PC reduces relative drift:        {with_pc_drift < no_pc_drift} "
          f"({no_pc_drift:+.2%} -> {with_pc_drift:+.2%}, lift {drift_reduction:+.2%})")
    print(f"  with_pc relative drift < 5%:      {with_pc_drift < 0.05}")
    print(f"  with_pc retention >= 0.95:        {with_pc['retention'] >= 0.95}")


if __name__ == "__main__":
    main()
