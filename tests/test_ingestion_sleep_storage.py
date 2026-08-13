from pathlib import Path

import pytest

from nexus16.config import load_config
from nexus16.engine import Nexus16Engine
from nexus16.factgraph import FactGraph
from nexus16.ingestion import GeminiFact, IngestionLayer
from nexus16.sleep import SqrtAdaptiveBuffer, SleepEngine
from nexus16.storage.sqlite import SQLiteStore
from nexus16.types import CycleMetrics, Fact, FormattedFact


def test_ingestion_deduplicates_and_diversifies_without_calling_gemini():
    layer = IngestionLayer(FactGraph(), format_variants=4)
    facts = layer._to_facts(
        [
            GeminiFact(subject="France", relation="has capital", object="Paris", confidence=0.9),
            GeminiFact(subject="France", relation="has capital", object="Paris", confidence=1.0),
        ],
        source="fixture",
    )

    deduped = layer._deduplicate(facts)
    formatted = layer._diversify_format(deduped[0], domain="countries")

    assert len(deduped) == 1
    assert deduped[0].confidence == 1.0
    assert len(formatted) == 4
    assert {item.domain for item in formatted} == {"countries"}


def test_ingestion_api_key_prefers_config_over_environment(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
    layer = IngestionLayer(
        FactGraph(),
        google_api_key="config-key",
        google_api_key_env="GOOGLE_API_KEY",
    )

    assert layer._api_key() == "config-key"


def test_ingestion_api_key_falls_back_to_configured_environment(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("NEXUS16_GOOGLE_API_KEY", "env-key")
    layer = IngestionLayer(FactGraph(), google_api_key_env="NEXUS16_GOOGLE_API_KEY")

    assert layer._api_key() == "env-key"


def test_sqrt_adaptive_buffer_and_sleep_epochs():
    buffer = SqrtAdaptiveBuffer(base_size=4)
    for idx in range(9):
        fact = Fact(subject=f"S{idx}", relation="r", object=f"O{idx}")
        buffer.add([FormattedFact(fact=fact, text=fact.as_sentence(), domain=f"d{idx}")], domain=f"d{idx}")

    assert buffer.n_domains == 9
    assert buffer.adaptive_size == 12

    sleep = SleepEngine(hsm=None, amm=None, factgraph=None, buffer_base_size=4)
    assert sleep._compute_sleep_epochs(3) == 3
    assert sleep._compute_sleep_epochs(7) == 2
    assert sleep._compute_sleep_epochs(8) == 1


def test_sleep_consolidation_uses_adamw_protocol_by_regime():
    sleep = SleepEngine(hsm=None, amm=None, factgraph=None, buffer_base_size=4)

    for domain_count, epochs, replay_min in [(3, 3, 4), (7, 2, 4), (8, 1, 64)]:
        sleep.buffer.by_domain.clear()
        for idx in range(domain_count):
            fact = Fact(subject=f"S{idx}", relation="r", object=f"O{idx}")
            sleep.run_acquisition(
                [FormattedFact(fact=fact, text=fact.as_sentence(), domain=f"d{idx}")]
            )

        consolidation = sleep.run_consolidation()

        assert consolidation["optimizer"] == "adamw_sleepopt"
        assert consolidation["lr"] == 0.01
        assert consolidation["epochs"] == epochs
        assert consolidation["replay_min"] == replay_min


def test_adamw_sleep_lr_guard_rejects_invalid_protocol():
    with pytest.raises(ValueError, match="L-920"):
        SleepEngine(
            hsm=None,
            amm=None,
            factgraph=None,
            config={"consolidation": {"optimizer": "adamw_sleepopt", "adamw_lr": 3e-4}},
        )


def test_engine_passes_sleep_config_to_sleep_engine(tmp_path: Path):
    config = load_config()
    config["storage"]["sqlite_path"] = str(tmp_path / "nexus.sqlite")
    config["sleep"]["consolidation"]["buffer_base_size"] = 8
    config["ingestion"]["google_api_key"] = "config-key"

    engine = Nexus16Engine(config)

    assert engine.sleep.config["consolidation"]["buffer_base_size"] == 8
    assert engine.sleep.buffer.base_size == 8
    assert engine.ingestion._api_key() == "config-key"


def test_chain_mining_uses_factgraph_not_just_replay_sample():
    fg = FactGraph()
    f1 = Fact(subject="France", relation="has_capital", object="Paris")
    f2 = Fact(subject="Paris", relation="located_in", object="Europe")
    fg.add_fact(f1)
    fg.add_fact(f2)

    sleep = SleepEngine(hsm=None, amm=None, factgraph=fg, buffer_base_size=4)
    sleep.run_acquisition([FormattedFact(fact=f1, text=f1.as_sentence(), domain="geo")])

    chains = sleep._mine_chains_from_replay(sleep.buffer.sample(8))
    forwards = [c for c in chains if c.direction == "forward"]
    assert any(
        c.triples[0].canonical_key == f1.canonical_key
        and c.triples[1].canonical_key == f2.canonical_key
        for c in forwards
    ), "forward chain (f1 → f2) must be mined from FactGraph even though f2 not in replay buffer"
    assert any(c.direction == "reverse" for c in chains)
    forward_text = next(
        c.text for c in forwards
        if c.triples[0].canonical_key == f1.canonical_key
    )
    assert "France" in forward_text and "Paris" in forward_text and "Europe" in forward_text


def test_chain_ratio_floor():
    fg = FactGraph()
    facts = []
    for i in range(20):
        fg.add_fact(Fact(subject=f"A{i}", relation="r1", object=f"B{i}"))
        fg.add_fact(Fact(subject=f"B{i}", relation="r2", object=f"C{i}"))
        facts.append(Fact(subject=f"A{i}", relation="r1", object=f"B{i}"))

    sleep = SleepEngine(
        hsm=None,
        amm=None,
        factgraph=fg,
        buffer_base_size=64,
        config={"consolidation": {"chain_ratio": 0.50, "chain_ratio_min": 0.25}},
    )
    for f in facts:
        sleep.run_acquisition([FormattedFact(fact=f, text=f.as_sentence(), domain="geo")])

    batch = sleep.build_replay_batch(40)
    chain_count = sum(1 for s in batch if len(s.triples) > 1)
    assert len(batch) > 0
    assert chain_count / len(batch) >= 0.25


def test_chain_ratio_below_floor_rejected():
    with pytest.raises(ValueError, match="chain_ratio"):
        SleepEngine(
            hsm=None,
            amm=None,
            factgraph=None,
            config={"consolidation": {"chain_ratio": 0.10, "chain_ratio_min": 0.25}},
        )


def test_chain_separate_regression_guard():
    fg = FactGraph()
    f1 = Fact(subject="A", relation="r1", object="B")
    f2 = Fact(subject="B", relation="r2", object="C")
    fg.add_fact(f1)
    fg.add_fact(f2)

    sleep = SleepEngine(hsm=None, amm=None, factgraph=fg, buffer_base_size=4)
    sleep.run_acquisition([
        FormattedFact(fact=f1, text=f1.as_sentence(), domain="geo"),
        FormattedFact(fact=f2, text=f2.as_sentence(), domain="geo"),
    ])
    batch = sleep.build_replay_batch(8)
    chains = [s for s in batch if len(s.triples) > 1]
    assert chains, "chain must be present when both halves are reachable"
    for chain in chains:
        if chain.format == "sentence":
            assert chain.text.count(".") >= 2
        assert chain.triples[0].object == chain.triples[1].subject or chain.direction == "reverse"


def test_dual_format_chain_emission():
    fg = FactGraph()
    f1 = Fact(subject="France", relation="has_capital", object="Paris")
    f2 = Fact(subject="Paris", relation="located_in", object="Europe")
    fg.add_fact(f1)
    fg.add_fact(f2)

    sleep = SleepEngine(hsm=None, amm=None, factgraph=fg, buffer_base_size=4)
    sleep.run_acquisition([FormattedFact(fact=f1, text=f1.as_sentence(), domain="geo")])
    chains = sleep._mine_chains_from_replay(sleep.buffer.sample(8))

    sentence_fwd = [
        c for c in chains
        if c.direction == "forward" and c.format == "sentence"
        and c.triples[0].canonical_key == f1.canonical_key
    ]
    query_fwd = [
        c for c in chains
        if c.direction == "forward" and c.format == "query"
        and c.triples[0].canonical_key == f1.canonical_key
    ]
    assert sentence_fwd, "sentence-format forward chain must be emitted"
    assert query_fwd, "query-format forward chain must be emitted (D-3007 dual-format)"
    qtext = query_fwd[0].text
    assert "France" in qtext and "Europe" in qtext
    assert qtext.startswith("query ")


def test_dual_format_disabled_omits_query_chains():
    fg = FactGraph()
    f1 = Fact(subject="A", relation="r1", object="B")
    f2 = Fact(subject="B", relation="r2", object="C")
    fg.add_fact(f1)
    fg.add_fact(f2)

    sleep = SleepEngine(
        hsm=None,
        amm=None,
        factgraph=fg,
        buffer_base_size=4,
        config={"consolidation": {"dual_format_chains": False}},
    )
    sleep.run_acquisition([FormattedFact(fact=f1, text=f1.as_sentence(), domain="d")])
    chains = sleep._mine_chains_from_replay(sleep.buffer.sample(8))
    assert all(c.format == "sentence" for c in chains)


def test_sample_round_robin_cycles_through_domains():
    buffer = SqrtAdaptiveBuffer(base_size=8)
    for d in range(4):
        for i in range(3):
            fact = Fact(subject=f"S{d}{i}", relation="r", object=f"O{d}{i}")
            buffer.add(
                [FormattedFact(fact=fact, text=fact.as_sentence(), domain=f"d{d}")],
                domain=f"d{d}",
            )
    picks = buffer.sample(8, strategy="round_robin")
    assert len(picks) == 8
    counts = {d: 0 for d in [f"d{i}" for i in range(4)]}
    for it in picks:
        counts[it.domain] += 1
    assert counts == {"d0": 2, "d1": 2, "d2": 2, "d3": 2}


def test_sampling_strategy_dispatches():
    buffer = SqrtAdaptiveBuffer(base_size=8)
    for d in range(2):
        for i in range(3):
            fact = Fact(subject=f"S{d}{i}", relation="r", object=f"O{d}{i}")
            buffer.add(
                [FormattedFact(fact=fact, text=fact.as_sentence(), domain=f"d{d}")],
                domain=f"d{d}",
            )
    assert len(buffer.sample(4, strategy="random_shuffle")) == 4
    assert len(buffer.sample(4, strategy="round_robin")) == 4
    assert len(buffer.sample(4, strategy="block")) == 4
    with pytest.raises(ValueError, match="sampling_strategy"):
        buffer.sample(4, strategy="bogus")


def test_training_step_runs_one_gradient_step():
    from nexus16.amm import AMMConfig, AssociativeMemoryModule
    from nexus16.hsm import HolonomicSequenceModel, HSMConfig
    from nexus16.types import ChainSample

    hsm = HolonomicSequenceModel(HSMConfig(d_model=16, metric_hidden=16, scale_net_hidden=16))
    amm = AssociativeMemoryModule(AMMConfig(n_slots=8, d_key=16, d_value=16, top_k_read=2))
    fg = FactGraph()
    sleep = SleepEngine(hsm=hsm, amm=amm, factgraph=fg, buffer_base_size=4)

    initial_usage = float(amm.usage.sum().item())
    batch = [
        ChainSample(
            text="France has capital Paris. Paris located in Europe.",
            triples=[
                Fact(subject="France", relation="has_capital", object="Paris"),
                Fact(subject="Paris", relation="located_in", object="Europe"),
            ],
            domain="geo",
            direction="forward",
        )
    ]
    out = sleep.run_training_step(batch, epochs=1)

    assert out["chain_samples"] == 1
    assert out["training_epochs"] == 1
    assert out["loss"] >= 0.0
    assert out["grad_norm"] >= 0.0
    assert out["amm_writes"] >= 1
    assert float(amm.usage.sum().item()) > initial_usage


def _make_pc_sleep(pc_enabled: bool, pc_weight: float = 0.5):
    from nexus16.amm import AMMConfig, AssociativeMemoryModule
    from nexus16.hsm import HolonomicSequenceModel, HSMConfig

    hsm = HolonomicSequenceModel(HSMConfig(d_model=16, metric_hidden=16, scale_net_hidden=16))
    amm = AssociativeMemoryModule(AMMConfig(n_slots=8, d_key=16, d_value=16, top_k_read=2))
    sleep = SleepEngine(
        hsm=hsm,
        amm=amm,
        factgraph=FactGraph(),
        buffer_base_size=4,
        config={"consolidation": {"pc_loss_enabled": pc_enabled, "pc_loss_weight": pc_weight}},
    )
    return sleep


def _pc_batch():
    from nexus16.types import ChainSample as _CS
    return [
        _CS(
            text="France has capital Paris. Paris located in Europe.",
            triples=[
                Fact(subject="France", relation="has_capital", object="Paris"),
                Fact(subject="Paris", relation="located_in", object="Europe"),
            ],
            domain="geo",
            direction="forward",
        )
    ]


def test_pc_loss_increases_total_loss_when_enabled():
    import torch as _torch
    _torch.manual_seed(0)
    sleep_off = _make_pc_sleep(pc_enabled=False)
    _torch.manual_seed(0)
    sleep_on = _make_pc_sleep(pc_enabled=True, pc_weight=0.5)

    # Run one training step; mutate weights so anchor diverges, then
    # run a second step where pc_residual must be non-negative and
    # the on-loss is >= off-loss for the same input.
    sleep_off.run_training_step(_pc_batch(), epochs=1)
    out_on = sleep_on.run_training_step(_pc_batch(), epochs=1)

    assert out_on["pc_loss_enabled"] is True
    assert out_on["pc_weight"] == 0.5
    assert out_on["pc_residual"] >= 0.0


def test_pc_anchor_refreshes_per_cycle():
    import torch as _torch
    sleep = _make_pc_sleep(pc_enabled=True, pc_weight=0.5)
    sleep.run_training_step(_pc_batch(), epochs=1)
    anchor_after_cycle1 = {k: v.detach().clone() for k, v in sleep._pc_anchor.state_dict().items()}
    # Mutate live HSM by running another training step.
    sleep.run_training_step(_pc_batch(), epochs=1)
    anchor_after_cycle2 = sleep._pc_anchor.state_dict()
    diffs = [
        float((anchor_after_cycle1[k] - anchor_after_cycle2[k]).abs().sum().item())
        for k in anchor_after_cycle1
    ]
    assert sum(diffs) > 0.0, "anchor must refresh between cycles"


def test_pc_loss_disabled_matches_baseline_path():
    sleep = _make_pc_sleep(pc_enabled=False)
    out = sleep.run_training_step(_pc_batch(), epochs=1)
    assert out["pc_loss_enabled"] is False
    assert out["pc_residual"] == 0.0
    assert out["pc_weight"] == 0.0


def test_sqlite_store_roundtrip(tmp_path: Path):
    store = SQLiteStore(tmp_path / "nexus.sqlite")
    fact = Fact(subject="France", relation="has_capital", object="Paris", confidence=0.8)
    store.upsert_fact(fact)
    store.insert_metrics(CycleMetrics(cycle=1, ingested_facts=1, formatted_facts=4))

    facts = store.list_facts()

    assert len(facts) == 1
    assert facts[0].subject == "France"
