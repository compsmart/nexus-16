"""Tests for Step 4: self-teaching closed loop (chain_log)."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from nexus16.config import load_config
from nexus16.engine import Nexus16Engine
from nexus16.storage.sqlite import SQLiteStore
from nexus16.types import ChainSample, Fact, RetrievalResult


def test_log_chain_writes_and_reads_back(tmp_path: Path):
    store = SQLiteStore(tmp_path / "n.sqlite")
    sample = ChainSample(
        text="A r1 B. B r2 C.",
        triples=[
            Fact(subject="A", relation="r1", object="B", confidence=1.0),
            Fact(subject="B", relation="r2", object="C", confidence=1.0),
        ],
        domain="geo",
        direction="forward",
        format="sentence",
    )
    chain_id = store.log_chain(sample, source_query="r2 of r1 of A", cycle=1, confidence=0.9)
    assert chain_id > 0

    rows = store.unconsumed_chains()
    assert len(rows) == 1
    row_id, fetched = rows[0]
    assert row_id == chain_id
    assert fetched.text == sample.text
    assert fetched.domain == "geo"
    assert fetched.direction == "forward"
    assert fetched.format == "sentence"
    assert len(fetched.triples) == 2
    assert fetched.triples[0].subject == "A"
    assert fetched.triples[1].object == "C"


def test_unconsumed_chains_excludes_consumed(tmp_path: Path):
    store = SQLiteStore(tmp_path / "n.sqlite")
    sample = ChainSample(
        text="A r1 B. B r2 C.",
        triples=[
            Fact(subject="A", relation="r1", object="B"),
            Fact(subject="B", relation="r2", object="C"),
        ],
    )
    cid = store.log_chain(sample, source_query="q", cycle=1, confidence=0.8)
    store.mark_chains_consumed([cid], cycle=2)
    assert store.unconsumed_chains() == []


def _make_engine_with_test_store(tmp_path: Path) -> Nexus16Engine:
    config = load_config()
    config["storage"]["sqlite_path"] = str(tmp_path / "n.sqlite")
    config["answering"]["use_gemini"] = False
    config["inference"]["iterative_multihop"] = True
    return Nexus16Engine(config)


def test_anti_poisoning_gate_blocks_low_confidence_hops(tmp_path: Path):
    engine = _make_engine_with_test_store(tmp_path)
    low_conf_fact = Fact(subject="A", relation="r1", object="B", confidence=0.2)
    ok_fact = Fact(subject="B", relation="r2", object="C", confidence=0.9)

    engine._log_iterative_chain(
        query="r2 of r1 of A",
        hop1_fact=low_conf_fact,
        hop2_fact=ok_fact,
        confidence=0.95,
    )
    assert engine.store.unconsumed_chains() == []


def test_log_iterative_chain_writes_when_confident(tmp_path: Path):
    engine = _make_engine_with_test_store(tmp_path)
    h1 = Fact(subject="A", relation="r1", object="B", confidence=0.9)
    h2 = Fact(subject="B", relation="r2", object="C", confidence=0.9)
    engine._log_iterative_chain(query="r2 of r1 of A", hop1_fact=h1, hop2_fact=h2, confidence=0.85)
    rows = engine.store.unconsumed_chains()
    assert len(rows) == 1
    _, sample = rows[0]
    assert sample.triples[0].canonical_key == h1.canonical_key
    assert sample.triples[1].canonical_key == h2.canonical_key


def test_revision_flow_via_store_delete_and_rebuild(tmp_path: Path):
    """D-3005 / D-3030 / D-3031: revising a fact (subject,relation,object)
    should propagate through the store + factgraph rebuild cycle without
    retaining the old answer.

    This is the supporting-infrastructure test, not the consolidation test —
    it demonstrates the revision flow works end-to-end at the data layer.
    The actual consolidation-driven revision (D-3005's `always-write-first`
    mechanism) requires a full sleep cycle and is high-variance per
    D-3030/D-3031, so it's deferred to a probe rather than a unit test.
    """
    engine = _make_engine_with_test_store(tmp_path)
    old = Fact(subject="France", relation="has_capital", object="OldCity", confidence=1.0)
    new = Fact(subject="France", relation="has_capital", object="NewCity", confidence=1.0)

    engine.factgraph.add_fact(old)
    engine.store.upsert_fact(old)
    res1 = engine.query("capital of France")
    assert res1.answer == "OldCity"

    # Revision flow: delete old, add new, rebuild factgraph.
    engine.store.delete_fact("France", "has_capital", "OldCity")
    engine.store.upsert_fact(new)
    engine.factgraph.rebuild_from_facts(engine.store.list_facts())

    res2 = engine.query("capital of France")
    assert res2.answer == "NewCity"
    assert res2.answer != "OldCity"


def test_chain_log_does_not_block_revision(tmp_path: Path):
    """A logged chain referencing the old fact should not survive revision —
    if the store is rebuilt with new facts, the next consolidation should
    consume the stale chain (it's still in the log) but the engine's own
    answer should already reflect the new graph state."""
    engine = _make_engine_with_test_store(tmp_path)
    h1 = Fact(subject="France", relation="has_capital", object="OldCity", confidence=0.9)
    h2 = Fact(subject="OldCity", relation="located_in", object="Europe", confidence=0.9)
    engine.factgraph.add_fact(h1)
    engine.factgraph.add_fact(h2)
    engine.store.upsert_fact(h1)
    engine.store.upsert_fact(h2)

    # Log a chain via the iterative path (anti-poisoning gate passes).
    engine._log_iterative_chain(query="continent of capital of France",
                                hop1_fact=h1, hop2_fact=h2, confidence=0.85)
    assert len(engine.store.unconsumed_chains()) == 1

    # Revise the bridge entity through the data layer.
    new_h1 = Fact(subject="France", relation="has_capital", object="NewCity", confidence=1.0)
    new_h2 = Fact(subject="NewCity", relation="located_in", object="Europe", confidence=1.0)
    engine.store.delete_fact("France", "has_capital", "OldCity")
    engine.store.delete_fact("OldCity", "located_in", "Europe")
    engine.store.upsert_fact(new_h1)
    engine.store.upsert_fact(new_h2)
    engine.factgraph.rebuild_from_facts(engine.store.list_facts())

    # Engine answers correctly post-revision regardless of the stale chain_log row.
    res = engine.query("continent of capital of France")
    assert res.answer == "Europe"
    # The successful post-revision iterative query logs a NEW chain referencing
    # NewCity. Both the stale and fresh chains exist until consolidation
    # consumes them. This is D-3005's "always-write-first" self-correcting
    # behavior: revision doesn't require explicit chain_log purge — the next
    # successful traversal automatically records the corrected path.
    rows = engine.store.unconsumed_chains()
    assert len(rows) == 2
    bridges = {r[1].triples[0].object for r in rows}
    assert "OldCity" in bridges  # stale chain not yet purged
    assert "NewCity" in bridges  # fresh corrected chain logged


def test_run_cycle_consumes_logged_chains(tmp_path: Path):
    engine = _make_engine_with_test_store(tmp_path)
    h1 = Fact(subject="A", relation="r1", object="B", confidence=0.9)
    h2 = Fact(subject="B", relation="r2", object="C", confidence=0.9)
    engine._log_iterative_chain(query="q", hop1_fact=h1, hop2_fact=h2, confidence=0.85)
    assert len(engine.store.unconsumed_chains()) == 1

    # Run a no-op cycle (empty text triggers minimal ingestion). The cycle
    # picks up the unconsumed chain and marks it consumed.
    metrics = engine.run_cycle("Paris is in Europe.", source="test", domain="geo")
    assert engine.store.unconsumed_chains() == []
    cons = metrics.metadata["consolidation"]
    assert cons.get("chain_log_consumed") == 1
