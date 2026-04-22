from nexus16.answering import EvidenceAnswer, result_from_evidence_answer
from nexus16.config import load_config
from nexus16.engine import Nexus16Engine
from nexus16.types import Fact


class FakeAnswerer:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def generate_evidence_answer(self, query, evidence):
        self.calls.append((query, evidence))
        return self.answer


def test_evidence_answer_result_abstains_without_supported_answer():
    fact = Fact(subject="France", relation="located_in", object="Western Europe")

    result = result_from_evidence_answer(
        "where is china?",
        EvidenceAnswer(abstain=True, confidence=0.0, evidence_indices=[]),
        [fact],
    )

    assert result.answer == ""
    assert result.confidence == 0.0
    assert result.route == "gemini_evidence"


def test_engine_uses_answerer_over_retrieved_evidence(tmp_path):
    config = load_config()
    config["storage"]["sqlite_path"] = str(tmp_path / "nexus.sqlite")
    config["ingestion"]["google_api_key"] = "config-key"
    engine = Nexus16Engine(config)
    engine.factgraph.add_relation("Paris", "capital of", "France")
    engine.factgraph.add_relation("Seine", "flows through", "Paris")
    engine.answerer = FakeAnswerer(
        EvidenceAnswer(answer="France", confidence=0.84, evidence_indices=[0], rationale="capital relation")
    )

    result = engine.query("where is paris?")

    assert result.answer == "France"
    assert result.confidence == 0.84
    assert result.route == "gemini_evidence"
    assert engine.answerer.calls[0][0] == "where is paris?"
