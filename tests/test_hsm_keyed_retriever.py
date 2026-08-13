"""TDD for HSM-keyed multi-hop retrieval.

Defines the contract:
- `HSMKeyedRetriever` takes a query string and a list of candidate entity
  strings. It encodes the query through HSM + AMM, decodes the value vector
  via cosine similarity to the candidates' hash embeddings, returns the
  argmax candidate as the answer with the cosine score as confidence.
- After 10 cycles of chain-format replay on (Country -> City -> Continent)
  chains, the retriever should answer "continent of capital of CountryXX"
  with the correct continent at confidence > 0.5 — this is what would make
  Step 4's chain replay actually pay off.
- An untrained (cycle 0) HSM should perform near 1 / |continents| (random).

If the trained-vs-random gap is large, integration is justified. If small,
the AMM write+read mechanism doesn't capture chain knowledge in a queryable
form, regardless of how we wire it into the engine.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nexus16.amm import AMMConfig, AssociativeMemoryModule
from nexus16.factgraph import FactGraph
from nexus16.hsm import HolonomicSequenceModel, HSMConfig
from nexus16.hsm_inference import HSMKeyedRetriever
from nexus16.sleep import SleepEngine
from nexus16.types import Fact, FormattedFact


CONTINENTS = ["Europe", "Asia", "Africa", "Oceania", "Americas"]


def _make_sleep(d_model: int = 32) -> SleepEngine:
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


def _build_chains(n: int):
    facts = []
    for i in range(n):
        country = f"Country{i:02d}"
        city = f"City{i:02d}"
        continent = CONTINENTS[i % len(CONTINENTS)]
        facts.append(Fact(subject=country, relation="has_capital", object=city, confidence=1.0))
        facts.append(Fact(subject=city, relation="located_in", object=continent, confidence=1.0))
    return facts


def test_hsm_keyed_retriever_returns_string_answer_from_candidate_set():
    """Minimum API contract: takes query + candidates, returns one of the
    candidates as the answer."""
    sleep = _make_sleep()
    retriever = HSMKeyedRetriever(sleep.hsm, sleep.amm)
    candidates = ["Europe", "Asia", "Africa"]
    res = retriever.retrieve("anything goes here", candidates=candidates)
    assert res.answer in candidates
    assert 0.0 <= res.confidence <= 1.0
    assert res.route == "hsm_keyed"


def test_hsm_keyed_retriever_untrained_is_near_random():
    """Untrained HSM/AMM has no chain knowledge; EM should be near 1/|continents|."""
    torch.manual_seed(0)
    sleep = _make_sleep()
    retriever = HSMKeyedRetriever(sleep.hsm, sleep.amm)
    n_correct = 0
    n_probes = 20
    for i in range(n_probes):
        country = f"Country{i:02d}"
        expected = CONTINENTS[i % len(CONTINENTS)]
        res = retriever.retrieve(
            f"continent of capital of {country}", candidates=CONTINENTS
        )
        if res.answer == expected:
            n_correct += 1
    em = n_correct / n_probes
    # Random baseline = 1 / len(CONTINENTS) = 0.20. Allow some seed variance.
    assert em <= 0.5, f"untrained retriever should be near random ({1/len(CONTINENTS):.2f}), got {em:.2f}"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Measured 0.20 EM (= random baseline) after 10 cycles of chain "
        "replay. The AMM stores `write_value_proj(pooled_chain_text)` in a "
        "learned projection space — it is content-addressable memory of "
        "training pooled outputs, not entity-keyed retrieval. The training "
        "objective (next-token MSE) does not optimize for query->answer "
        "lookup, so the trained model has no queryable chain knowledge in a "
        "form the simple retriever can decode. To flip this test to passing "
        "would require redesigning the AMM write path to store (query -> "
        "answer-entity-embedding) pairs trained against a retrieval "
        "objective. Until then, INTEGRATION IS REJECTED — see "
        "scripts/probe_hsm_inference.py for the side-by-side measurement."
    ),
)
def test_hsm_keyed_retriever_after_chain_training_beats_random():
    """The actual benefit test. After 10 cycles of chain-format replay, the
    retriever should answer 'continent of capital of CountryXX' meaningfully
    better than the random baseline (1/|continents| = 0.20).

    This is what would justify integrating HSM-keyed inference into the
    engine. Currently fails — see xfail reason above.
    """
    torch.manual_seed(0)
    sleep = _make_sleep()
    facts = _build_chains(20)
    formatted = [FormattedFact(fact=f, text=f.as_sentence(), domain="geo") for f in facts]
    for f in facts:
        sleep.factgraph.add_fact(f)
    sleep.run_acquisition(formatted)
    for _ in range(10):
        sleep.run_consolidation()

    retriever = HSMKeyedRetriever(sleep.hsm, sleep.amm)
    n_correct = 0
    n_probes = 20
    for i in range(n_probes):
        country = f"Country{i:02d}"
        expected = CONTINENTS[i % len(CONTINENTS)]
        res = retriever.retrieve(
            f"continent of capital of {country}", candidates=CONTINENTS
        )
        if res.answer == expected:
            n_correct += 1
    em = n_correct / n_probes
    # Pass bar: substantially above 0.20 random baseline. 0.40 = 2× random,
    # which would justify integration as a defense-in-depth path. <0.40
    # means the chain replay isn't producing useful queryable signal.
    assert em > 0.40, (
        f"chain-trained HSM-keyed retriever EM={em:.2f}, expected >0.40 "
        f"(random baseline 0.20). Step 4 chain replay does not transfer "
        f"to queryable parametric memory at this scale."
    )
