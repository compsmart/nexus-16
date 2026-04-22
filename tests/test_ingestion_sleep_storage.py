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


def test_sqlite_store_roundtrip(tmp_path: Path):
    store = SQLiteStore(tmp_path / "nexus.sqlite")
    fact = Fact(subject="France", relation="has_capital", object="Paris", confidence=0.8)
    store.upsert_fact(fact)
    store.insert_metrics(CycleMetrics(cycle=1, ingested_facts=1, formatted_facts=4))

    facts = store.list_facts()

    assert len(facts) == 1
    assert facts[0].subject == "France"
