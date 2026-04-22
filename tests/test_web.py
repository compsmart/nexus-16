from nexus16.config import load_config
from nexus16.engine import Nexus16Engine
from nexus16.types import CycleMetrics
from nexus16.web import WebState


def test_web_state_manual_fact_roundtrip(tmp_path):
    config = load_config()
    config["storage"]["sqlite_path"] = str(tmp_path / "nexus.sqlite")
    state = WebState(Nexus16Engine(config), artifacts_dir=tmp_path)

    result = state.add_manual_fact(
        {
            "subject": "France",
            "relation": "has capital",
            "object": "Paris",
            "domain": "countries",
        }
    )
    query = state.query({"query": "France capital"})
    facts = state.facts()

    assert result["metrics"]["ingested_facts"] == 1
    assert result["metrics"]["metadata"]["consolidation"]["optimizer"] == "adamw_sleepopt"
    assert query["result"]["answer"] == "Paris"
    assert facts["total"] == 1
    assert facts["facts"][0]["metadata"]["domain"] == "countries"


def test_web_state_status_reports_protocol(tmp_path):
    config = load_config()
    config["storage"]["sqlite_path"] = str(tmp_path / "nexus.sqlite")
    config["ingestion"]["google_api_key"] = "config-key"
    state = WebState(Nexus16Engine(config), artifacts_dir=tmp_path)

    status = state.status()

    assert status["sleep"]["consolidation"]["optimizer"] == "adamw_sleepopt"
    assert status["ingestion_model"] == "gemini-2.5-flash-lite"
    assert status["google_api_key"] is True
    assert status["google_api_key_source"] == "config"


def test_web_state_source_preprocess_and_ingest_without_gemini(tmp_path, monkeypatch):
    config = load_config()
    config["storage"]["sqlite_path"] = str(tmp_path / "nexus.sqlite")
    state = WebState(Nexus16Engine(config), artifacts_dir=tmp_path)

    payload = {
        "mode": "text",
        "text": "France is in Europe.\nParis is the capital of France.",
        "domain": "countries",
        "use_gemini": False,
    }
    prepared = state.source_preprocess(payload)

    assert prepared["preprocessed"]["source_type"] == "text"
    assert "Paris is the capital of France." in prepared["preprocessed"]["relevant_text"]

    monkeypatch.setattr(
        state.engine,
        "run_cycle",
        lambda text, source="", domain="default": CycleMetrics(
            cycle=1,
            ingested_facts=1,
            formatted_facts=4,
            metadata={"text": text, "source": source, "domain": domain},
        ),
    )
    ingested = state.source_ingest(payload)

    assert ingested["metrics"]["formatted_facts"] >= 0
    assert ingested["stats"]["used_gemini"] is False
