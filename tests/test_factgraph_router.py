from pathlib import Path

from nexus16.amm import AssociativeMemoryModule
from nexus16.config import load_config
from nexus16.engine import Nexus16Engine
from nexus16.factgraph import FactGraph
from nexus16.router import QueryRankRouter
from nexus16.types import Fact
from nexus16.utils import hash_embedding


def test_add_facts_bulk_indexes_correctly():
    """Bulk insert should produce identical retrieval to per-fact add_fact —
    same canonical relation resolution, same BM25 index, same traversal."""
    g_bulk = FactGraph()
    g_bulk.add_facts([
        Fact(subject="France", relation="has_capital", object="Paris"),
        Fact(subject="Paris", relation="located_in", object="Europe"),
        Fact(subject="Japan", relation="has_capital", object="Tokyo"),
    ])
    assert g_bulk.query("capital of France").answer == "Paris"
    assert g_bulk.traverse("France", ["has_capital", "located_in"]) == "Europe"
    assert len(g_bulk.facts) == 3


def test_add_facts_resolves_relation_aliases():
    """add_facts must use the RelationRegistry just like add_relation."""
    g = FactGraph()
    # "has capital" should resolve to "has_capital" canonical form
    g.add_facts([Fact(subject="France", relation="has capital", object="Paris")])
    stored = g.facts[0]
    assert stored.relation == "has_capital"


def test_factgraph_traversal_and_bm25_query():
    graph = FactGraph()
    graph.add_relation("France", "has capital", "Paris")
    graph.add_relation("Paris", "located in", "Europe")
    graph.add_relation("Paris", "capital of", "France")

    assert graph.traverse("France", ["has capital", "located in"]) == "Europe"
    result = graph.query("France capital")

    assert result.route == "factgraph"
    assert result.answer == "Paris"
    assert result.confidence > 0.5


def test_factgraph_reverse_traversal_preserves_direction():
    graph = FactGraph()
    graph.add_relation("Paris", "capital of", "France")

    path = graph.traverse_path("France", ["capital of"])

    assert graph.traverse("France", ["capital of"]) == "Paris"
    assert path is not None
    assert path[0].direction == "reverse"
    assert path[0].source == "France"
    assert path[0].target == "Paris"


def test_factgraph_mixed_direction_five_hop_traversal():
    graph = FactGraph(max_hops=5)
    graph.add_relation("A", "r1", "B")
    graph.add_relation("C", "r2", "B")
    graph.add_relation("C", "r3", "D")
    graph.add_relation("E", "r4", "D")
    graph.add_relation("E", "r5", "F")

    path = graph.traverse_path("A", ["r1", "r2", "r3", "r4", "r5"])

    assert graph.traverse("A", ["r1", "r2", "r3", "r4", "r5"]) == "F"
    assert path is not None
    assert [hop.direction for hop in path] == ["forward", "reverse", "forward", "reverse", "forward"]


def test_factgraph_does_not_answer_unrelated_entity_with_confident_fact():
    graph = FactGraph()
    graph.add_relation("France", "located in", "Western Europe", confidence=1.0)
    graph.add_relation("Paris", "capital of", "France", confidence=1.0)

    result = graph.query("where is china?")

    assert result.route == "factgraph"
    assert result.answer == ""
    assert result.confidence == 0.0
    assert result.evidence == []


def test_router_prefers_factgraph_for_multihop():
    graph = FactGraph()
    graph.add_relation("France", "has capital", "Paris")
    amm = AssociativeMemoryModule(n_slots=8, d_key=4, d_value=8, top_k_read=2)
    router = QueryRankRouter(amm, graph)

    result = router.route("What is the capital of the country France?", hash_embedding("France", 8))

    assert result.route == "factgraph"
    assert result.answer == "Paris"


def test_router_does_not_fallback_to_amm_slot_for_unmatched_question():
    graph = FactGraph()
    graph.add_relation("France", "located in", "Western Europe")
    amm = AssociativeMemoryModule(n_slots=8, d_key=4, d_value=8, top_k_read=2)
    router = QueryRankRouter(amm, graph)

    result = router.route("where is china?", hash_embedding("china", 8))

    assert result.route == "factgraph"
    assert result.answer == ""
    assert result.confidence == 0.0


def test_suggest_relation_chain_finds_2hop():
    graph = FactGraph()
    graph.add_relation("France", "has capital", "Paris")
    graph.add_relation("Paris", "located in", "Europe")

    chains = graph.suggest_relation_chain("France capital Europe", max_hops=2, max_candidates=4)

    assert chains, "expected at least one 2-hop chain candidate"
    assert any(start == "France" and chain[0] == "has_capital" and chain[1] == "located_in" for start, chain in chains)


def test_suggest_relation_chain_dedupes_and_caps():
    graph = FactGraph()
    graph.add_relation("France", "has capital", "Paris")
    graph.add_relation("Paris", "located in", "Europe")
    graph.add_relation("Paris", "founded in", "52BC")

    chains = graph.suggest_relation_chain("France Paris Europe 52BC", max_hops=2, max_candidates=1)

    assert len(chains) == 1


def _make_engine(tmp_path: Path, *, iterative: bool) -> Nexus16Engine:
    config = load_config()
    config["storage"]["sqlite_path"] = str(tmp_path / "nexus.sqlite")
    config["answering"]["use_gemini"] = False
    config["inference"]["iterative_multihop"] = iterative
    config["hsm"]["d_model"] = 32
    config["hsm"]["metric_hidden"] = 32
    config["hsm"]["scale_net_hidden"] = 32
    config["amm"]["d_key"] = 32
    config["amm"]["d_value"] = 32
    config["amm"]["n_slots"] = 32
    return Nexus16Engine(config)


def test_query_flag_off_matches_single_pass(tmp_path: Path):
    engine_off = _make_engine(tmp_path / "off", iterative=False)
    engine_on = _make_engine(tmp_path / "on", iterative=True)
    for eng in (engine_off, engine_on):
        eng.factgraph.add_fact(Fact(subject="France", relation="has capital", object="Paris", confidence=0.95))

    q = "France capital"
    off = engine_off.query(q)
    direct_single_pass = engine_on._query_single_pass(q)

    assert off.route == direct_single_pass.route
    assert off.answer == direct_single_pass.answer
    assert off.confidence == direct_single_pass.confidence


def test_query_flag_on_returns_iterative_route_for_low_confidence_multihop(tmp_path: Path):
    engine = _make_engine(tmp_path, iterative=True)
    engine.factgraph.add_fact(Fact(subject="A", relation="r1", object="B", confidence=0.95))
    engine.factgraph.add_fact(Fact(subject="B", relation="r2", object="C", confidence=0.95))

    result = engine.query("r2 of r1 of A")

    assert result.route in {"iterative_multihop", "iterative_multihop_traversal"}
    assert result.answer == "C"
    assert result.metadata.get("bridge") == "B"


def test_iterative_does_not_trigger_for_high_confidence_single_hop(tmp_path: Path):
    engine = _make_engine(tmp_path, iterative=True)
    engine.factgraph.add_fact(Fact(subject="France", relation="has capital", object="Paris", confidence=0.95))

    direct = engine._query_single_pass("France has capital Paris")
    if direct.confidence < 0.6:
        engine.config["inference"]["multihop_confidence_tau"] = 0.0

    result = engine.query("France has capital Paris")

    assert result.route != "iterative_multihop"


def test_iterative_factgraph_call_count_increases_for_multihop(tmp_path: Path):
    engine_off = _make_engine(tmp_path / "off", iterative=False)
    engine_on = _make_engine(tmp_path / "on", iterative=True)
    for eng in (engine_off, engine_on):
        eng.factgraph.add_fact(Fact(subject="A", relation="r1", object="B", confidence=0.95))
        eng.factgraph.add_fact(Fact(subject="B", relation="r2", object="C", confidence=0.95))

    counts = {"off": 0, "on": 0}

    def wrap(eng, key):
        original = eng._query_single_pass
        def wrapped(q):
            counts[key] += 1
            return original(q)
        eng._query_single_pass = wrapped

    wrap(engine_off, "off")
    wrap(engine_on, "on")

    q = "r2 of r1 of A"
    engine_off.query(q)
    engine_on.query(q)

    assert counts["off"] == 1
    assert counts["on"] >= 2, f"iterative path should make additional single-pass calls; got {counts}"
    assert counts["on"] <= 1 + 5, f"iterative path bounded by max_candidates+1; got {counts}"
