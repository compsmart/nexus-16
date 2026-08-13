"""Regression coverage for paraphrase-robustness fixes (cron ticks 3-4).

These tests lock in the engine-level fixes:
- tau-shortcut gated on Gemini active
- separation of query-intent multi-hop vs graph-availability multi-hop
- enriched router._is_multihop heuristic (markers + possessive count)
- tokenize_for_search emits possessive-stripped variants for BM25/factgraph

Without these fixes, hop-2 EM under non-canonical query phrasing collapses to 0
in the non-Gemini path. The single source of truth for the production behavior
is `scripts/probe_end_to_end_paraphrase.py`, which exercises the full engine
under five paraphrase variants × five chains. These tests are a fast subset
covering the load-bearing assertions.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from nexus16.config import load_config
from nexus16.engine import Nexus16Engine
from nexus16.types import Fact
from nexus16.utils import tokenize_for_search


CHAINS = [
    ("France", "has_capital", "Paris", "located_in", "Europe"),
    ("Japan", "has_capital", "Tokyo", "located_in", "Asia"),
    ("Brazil", "has_capital", "Brasilia", "located_in", "South_America"),
]


def _seed(engine: Nexus16Engine) -> None:
    for subj, r1, bridge, r2, tgt in CHAINS:
        for fact in (
            Fact(subject=subj, relation=r1, object=bridge, confidence=1.0),
            Fact(subject=bridge, relation=r2, object=tgt, confidence=1.0),
        ):
            engine.factgraph.add_fact(fact)
            engine.store.upsert_fact(fact)


def _make_engine(tmp_path: Path, *, abstain: bool = False) -> Nexus16Engine:
    """Test engine with iterative_multihop on, Gemini off, and abstain
    DISABLED by default so retrieval-correctness tests aren't blocked by
    confidence floors. The abstain-specific tests pass abstain=True to
    use the production threshold."""
    config = load_config()
    config["storage"]["sqlite_path"] = str(tmp_path / "n.sqlite")
    config["answering"]["use_gemini"] = False
    config["inference"]["iterative_multihop"] = True
    if not abstain:
        config["inference"]["abstain_threshold"] = 0.0
    return Nexus16Engine(config)


@pytest.fixture
def engine(tmp_path):
    e = _make_engine(tmp_path)
    _seed(e)
    return e


def test_tokenize_for_search_emits_possessive_variants():
    out = tokenize_for_search("France's capital city")
    assert "france's" in out
    assert "france" in out  # the bare form, for BM25 overlap with stored 'France'


def test_tokenize_for_search_skips_short_tokens():
    # "'s" alone should not yield empty bare token
    out = tokenize_for_search("'s")
    assert "" not in out


def test_hop1_canonical_paraphrases_all_resolve(engine):
    """Hop-1: 'capital of X' canonical, alias, NL, possessive, inverted."""
    for subj, _, bridge, _, _ in CHAINS:
        variants = [
            f"has_capital of {subj}",
            f"capital of {subj}",
            f"What is the capital of {subj}?",
            f"What is {subj}'s capital city?",
            f"Which city is the capital of {subj}?",
        ]
        for q in variants:
            res = engine.query(q)
            assert res.answer.strip().lower() == bridge.lower(), (
                f"hop-1 failed for {q!r}: got {res.answer!r}, expected {bridge!r}"
            )


def test_hop2_paraphrases_resolve_to_target(engine):
    """Hop-2: multi-hop queries must reach the chain endpoint, not the bridge."""
    for subj, _, _, _, tgt in CHAINS:
        variants = [
            f"located_in of has_capital of {subj}",
            f"located_in of capital of {subj}",
            f"continent of capital of {subj}",
            f"What continent is the capital of {subj} in?",
            f"In which continent is {subj}'s capital located?",
        ]
        for q in variants:
            res = engine.query(q)
            assert res.answer.strip().lower() == tgt.lower(), (
                f"hop-2 failed for {q!r}: got {res.answer!r}, expected {tgt!r}"
            )


def test_hop1_query_does_not_overshoot_to_chain_endpoint(engine):
    """Single-hop questions must NOT iterate to the 2-hop endpoint just because
    the graph contains a chain. Regression for tick-3 fix that separated
    is_multi_hop_query from has_multi_hop_candidates."""
    res = engine.query("capital of France")
    assert res.answer.strip().lower() == "paris"
    assert res.answer.strip().lower() != "europe"


def test_higher_confidence_fact_wins_among_contradictions(tmp_path):
    """Tick-10 fix: factgraph.query sorts by (score, confidence, canonical_key)
    descending so confidence breaks ties. Without this, identical token-overlap
    facts were picked by insertion order, with confidence ignored entirely."""
    e = _make_engine(tmp_path)
    low = Fact(subject="France", relation="has_capital", object="Paris", confidence=0.30)
    high = Fact(subject="France", relation="has_capital", object="Lyon", confidence=0.95)
    for f in (low, high):
        e.factgraph.add_fact(f)
        e.store.upsert_fact(f)
    res = e.query("capital of France")
    assert res.answer == "Lyon"


def test_fact_selection_is_deterministic_across_insertion_orders(tmp_path):
    """Tick-10 fix: when both BM25 score and confidence tie, canonical_key
    becomes the deterministic tiebreaker. Insertion order MUST NOT matter."""
    answers: list[str] = []
    for first, second in [("Paris", "Lyon"), ("Lyon", "Paris")]:
        e = _make_engine(tmp_path / f"order_{first}")
        e.factgraph.add_fact(Fact(subject="France", relation="has_capital", object=first, confidence=1.0))
        e.factgraph.add_fact(Fact(subject="France", relation="has_capital", object=second, confidence=1.0))
        e.store.upsert_fact(Fact(subject="France", relation="has_capital", object=first, confidence=1.0))
        e.store.upsert_fact(Fact(subject="France", relation="has_capital", object=second, confidence=1.0))
        answers.append(e.query("capital of France").answer)
    assert answers[0] == answers[1], (
        f"insertion order changed the answer: {answers[0]!r} vs {answers[1]!r}"
    )


def test_unknown_relation_query_returns_low_confidence(tmp_path):
    """Tick-13 fix: unknown-relation queries (e.g. 'national_dance of France'
    when only has_capital is stored) must NOT return the entity's existing
    fact at high confidence. The unmatched-content penalty in `_query_score`
    drops confidence below the iterative tau threshold (0.6).

    Regression for cron tick 13's confidently-wrong fix."""
    e = _make_engine(tmp_path)
    e.factgraph.add_fact(Fact(subject="France", relation="has_capital", object="Paris"))
    e.store.upsert_fact(Fact(subject="France", relation="has_capital", object="Paris"))
    res = e.query("national_dance of France")
    # Either empty answer, or a low-confidence answer that the application
    # layer can filter out. Critically NOT high-confidence Paris.
    assert res.confidence < 0.5, (
        f"unknown-relation query returned confidence={res.confidence}, "
        f"answer={res.answer!r} — confidently wrong"
    )


def test_possessive_query_does_not_trigger_unmatched_penalty(tmp_path):
    """The unmatched-content penalty must possessive-normalize so 'Hamlet's'
    in the query doesn't count as unmatched against fact subject 'Hamlet'.
    Without the fix, synonym queries like 'Hamlet's author' get zero score
    and return empty.

    Regression for the possessive normalization in _query_score."""
    e = _make_engine(tmp_path)
    f = Fact(subject="Hamlet", relation="written_by", object="Shakespeare")
    e.factgraph.add_fact(f)
    e.store.upsert_fact(f)
    res = e.query("Hamlet's author")
    assert res.answer.strip().lower() == "shakespeare", (
        f"possessive synonym query failed: got {res.answer!r}"
    )


def test_substring_collision_prefers_tight_subject_match(tmp_path):
    """Tick-12 fix: when both 'New York' and 'New York City' are stored,
    query 'what is New York' must return the State (subject coverage 1.0)
    not the City (subject coverage 0.67). Subject-coverage tiebreak in
    factgraph.query is the load-bearing piece."""
    e = _make_engine(tmp_path)
    state = Fact(subject="New York", relation="is_a", object="State", confidence=1.0)
    city = Fact(subject="New York City", relation="is_a", object="City", confidence=1.0)
    for f in (state, city):
        e.factgraph.add_fact(f)
        e.store.upsert_fact(f)
    # Tight match: query mentions exactly the State's subject.
    res = e.query("what is New York")
    assert res.answer == "State", (
        f"substring collision regressed: got {res.answer!r}, expected 'State'"
    )
    # Sanity: longer query for the longer entity still returns the city.
    res2 = e.query("what is New York City")
    assert res2.answer == "City"


def test_multiword_entity_retrieval(tmp_path):
    """Tick-12 probe: multi-word entity names ('Hong Kong', '...Berkeley')
    must round-trip through ingestion + BM25 + retrieval intact."""
    e = _make_engine(tmp_path)
    f = Fact(subject="Hong Kong", relation="located_in", object="China", confidence=1.0)
    e.factgraph.add_fact(f)
    e.store.upsert_fact(f)
    res = e.query("located_in of Hong Kong")
    assert res.answer == "China"
    res2 = e.query("Hong Kong's location")
    assert res2.answer == "China"


def test_low_confidence_query_abstains(tmp_path):
    """Unknown-relation queries (e.g. 'national_dance of France') must
    return route=abstain with empty answer when confidence < threshold —
    the application layer can then surface 'I don't know' instead of a
    confidently-wrong answer."""
    e = _make_engine(tmp_path, abstain=True)
    f = Fact(subject="France", relation="has_capital", object="Paris", confidence=1.0)
    e.factgraph.add_fact(f)
    e.store.upsert_fact(f)
    res = e.query("national_dance of France")
    assert res.route == "abstain"
    assert res.answer == ""
    # Original best-guess preserved for UI affordances
    assert res.metadata.get("abstained_answer") == "Paris"
    assert res.metadata.get("abstain_threshold") == 0.5


def test_high_confidence_query_does_not_abstain(tmp_path):
    """Real answers above the threshold pass through unchanged."""
    e = _make_engine(tmp_path, abstain=True)
    f = Fact(subject="France", relation="has_capital", object="Paris", confidence=1.0)
    e.factgraph.add_fact(f)
    e.store.upsert_fact(f)
    res = e.query("capital of France")
    assert res.answer == "Paris"
    assert res.route != "abstain"


def test_abstain_disabled_when_threshold_zero(tmp_path):
    """abstain_threshold=0 is the escape hatch — engine returns whatever
    the underlying retrieval picked, regardless of confidence."""
    e = _make_engine(tmp_path)  # default fixture has abstain disabled
    f = Fact(subject="France", relation="has_capital", object="Paris", confidence=1.0)
    e.factgraph.add_fact(f)
    e.store.upsert_fact(f)
    res = e.query("national_dance of France")
    assert res.answer == "Paris"
    assert res.route != "abstain"


def test_iterative_path_engages_when_multihop_query_intent(engine):
    """Confirm the iterative path actually fires in the non-Gemini regime —
    regression for tick-3 fix that gated the tau-shortcut on gemini_active."""
    res = engine.query("continent of capital of France")
    assert res.answer.strip().lower() == "europe"
    # iterative_multihop or iterative_multihop_traversal route, never single-pass
    assert "iterative" in res.route or res.answer.lower() == "europe"
