"""Step 4 end-to-end validation: does the chain_log self-teaching loop
actually improve direct retrieval over consolidation cycles?

Setup:
- Real Nexus16Engine with non-mock HSM/AMM (small test sizes so it runs in
  CPU seconds, but with actual gradients)
- 20 multi-hop chains: (Country_i, has_capital, City_i) and
  (City_i, located_in, Continent_i), shared continents
- 5 fixed multi-hop probe queries
- 10 cycles of: query → log iterative successes → consolidate

Per-cycle metrics:
- chains_logged_total — cumulative chain_log row count
- chains_consumed   — rows marked consumed this cycle
- iterative_route   — how many of the 5 probes used route="iterative_*"
- mean_confidence   — averaged across the 5 probe queries
- consolidation_loss — last training loss reported by sleep.run_consolidation

Pass criteria:
- chains_logged_total grows monotonically (logging works)
- chains_consumed ≈ chains_logged_in_prior_cycle (pickup works)
- mean_confidence trends UP, OR iterative_route trends DOWN over cycles
  (self-teaching: parametric memory strengthens such that direct retrieval
  starts handling what previously needed traversal)

Bypasses ingest_text (which needs Gemini) by populating the sleep buffer
directly via run_acquisition(formatted_facts_list).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "src")

from nexus16.config import load_config  # noqa: E402
from nexus16.engine import Nexus16Engine  # noqa: E402
from nexus16.types import Fact, FormattedFact  # noqa: E402


CONTINENTS = ["Europe", "Asia", "Africa", "Oceania", "Americas"]
N_CHAINS = 20
N_PROBES = 5
N_CYCLES = 10


def make_engine(tmp: Path) -> Nexus16Engine:
    cfg = load_config()
    cfg["storage"]["sqlite_path"] = str(tmp / "n.sqlite")
    cfg["answering"]["use_gemini"] = False
    cfg["inference"]["iterative_multihop"] = True
    cfg["inference"]["abstain_threshold"] = 0.0  # don't abstain in this probe
    # Small but functional sizes — enough for actual training, fast on CPU
    for k, v in [("d_model", 32), ("metric_hidden", 32), ("scale_net_hidden", 32)]:
        cfg["hsm"][k] = v
    for k, v in [("d_key", 32), ("d_value", 32), ("n_slots", 64)]:
        cfg["amm"][k] = v
    cfg["sleep"]["consolidation"]["buffer_base_size"] = 32
    return Nexus16Engine(cfg)


def build_chains():
    """Return (facts, formatted, probe_queries, expected_answers)."""
    facts: list[Fact] = []
    formatted: list[FormattedFact] = []
    for i in range(N_CHAINS):
        country = f"Country{i:02d}"
        city = f"City{i:02d}"
        continent = CONTINENTS[i % len(CONTINENTS)]
        f1 = Fact(subject=country, relation="has_capital", object=city, confidence=1.0)
        f2 = Fact(subject=city, relation="located_in", object=continent, confidence=1.0)
        for f in (f1, f2):
            facts.append(f)
            formatted.append(FormattedFact(fact=f, text=f.as_sentence(), domain="geo"))
    # Probes spaced across the 20 chains
    probe_idxs = [0, 4, 8, 12, 16]
    queries = [f"continent of capital of Country{i:02d}" for i in probe_idxs]
    expected = [CONTINENTS[i % len(CONTINENTS)] for i in probe_idxs]
    return facts, formatted, queries, expected


def manual_run_cycle(engine: Nexus16Engine):
    """Like engine.run_cycle but skips ingest_text (no Gemini needed)."""
    engine.cycle += 1
    unconsumed = engine.store.unconsumed_chains()
    extras = [sample for _, sample in unconsumed]
    cons = engine.sleep.run_consolidation(extra_chains=extras)
    if unconsumed:
        engine.store.mark_chains_consumed(
            [cid for cid, _ in unconsumed], engine.cycle
        )
        cons["chain_log_consumed"] = len(unconsumed)
    return cons, len(unconsumed)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="probe_self_teach_"))
    engine = make_engine(tmp)
    facts, formatted, queries, expected = build_chains()

    # Seed the graph + store + sleep buffer
    engine.factgraph.add_facts(facts)
    for f in facts:
        engine.store.upsert_fact(f)
    engine.sleep.run_acquisition(formatted)

    print(f"Step 4 self-teaching probe -- {N_CHAINS} chains, {N_PROBES} probes, {N_CYCLES} cycles\n")
    header = (
        f"{'cycle':>5} {'logged':>7} {'consumed':>9} "
        f"{'wrap_em':>8} {'wrap_conf':>10} "
        f"{'sp_em':>6} {'sp_conf':>8} {'loss':>8}"
    )
    print(header)
    print("-" * len(header))

    history = []
    for cycle in range(N_CYCLES):
        prior_log_count = engine.store.conn.execute(
            "SELECT COUNT(*) FROM chain_log"
        ).fetchone()[0]
        # Wrapped (iterative) queries: what the user actually sees
        wrap_em = 0
        wrap_confs = []
        # Single-pass (direct) queries: tests whether parametric memory
        # learned to handle these without iteration
        sp_em = 0
        sp_confs = []
        for q, exp in zip(queries, expected):
            wrap_res = engine.query(q)
            wrap_confs.append(wrap_res.confidence)
            if wrap_res.answer == exp:
                wrap_em += 1
            sp_res = engine._query_single_pass(q)
            sp_confs.append(sp_res.confidence)
            if sp_res.answer == exp:
                sp_em += 1
        chains_logged_total = engine.store.conn.execute(
            "SELECT COUNT(*) FROM chain_log"
        ).fetchone()[0]
        cons, consumed = manual_run_cycle(engine)
        loss = cons.get("loss", 0.0)
        wrap_conf = sum(wrap_confs) / len(wrap_confs)
        sp_conf = sum(sp_confs) / len(sp_confs)
        history.append({
            "cycle": cycle + 1,
            "logged_total": chains_logged_total,
            "consumed": consumed,
            "wrap_em": wrap_em,
            "wrap_conf": wrap_conf,
            "sp_em": sp_em,
            "sp_conf": sp_conf,
            "loss": loss,
        })
        print(
            f"{cycle+1:>5} {chains_logged_total:>7} {consumed:>9} "
            f"{wrap_em:>8} {wrap_conf:>10.3f} "
            f"{sp_em:>6} {sp_conf:>8.3f} {loss:>8.4f}"
        )

    print()
    logged_monotonic = all(
        history[i]["logged_total"] >= history[i-1]["logged_total"]
        for i in range(1, len(history))
    )
    pickup_happened = sum(h["consumed"] for h in history) > 0
    sp_conf_trend = history[-1]["sp_conf"] - history[0]["sp_conf"]
    sp_em_trend = history[-1]["sp_em"] - history[0]["sp_em"]
    print("Pass criteria:")
    print(f"  chains_logged_total monotonic:    {logged_monotonic}")
    print(f"  pickup happened (any consumption): {pickup_happened}")
    print(
        f"  single-pass confidence (cycle 1 -> N): {history[0]['sp_conf']:.3f} -> "
        f"{history[-1]['sp_conf']:.3f} (delta={sp_conf_trend:+.3f})"
    )
    print(
        f"  single-pass EM        (cycle 1 -> N): {history[0]['sp_em']} -> "
        f"{history[-1]['sp_em']} (delta={sp_em_trend:+d})"
    )
    self_teach = sp_conf_trend > 0.0 or sp_em_trend > 0
    print(f"  self-teaching signal (sp_conf up OR sp_em up): {self_teach}")


if __name__ == "__main__":
    main()
