from nexus16.amm import AssociativeMemoryModule
from nexus16.factgraph import FactGraph
from nexus16.router import QueryRankRouter
from nexus16.utils import hash_embedding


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
