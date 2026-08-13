# NEXUS-16 — Status

Production-readiness consolidation snapshot. See `README.md` for the user-facing
runbook (capabilities, configuration, validation workflow). This file tracks
what shipped per plan, what's owed, and the honest caveats per probe.

## Shipped

### Engine + retrieval (paraphrase-robust, defaults-on)

| Step | Status | Notes |
|---|---|---|
| 1   | ✅ | Chain mining + `ChainSample` + gradient training in `SleepEngine`. 5 tests. |
| 1b  | ✅ | Dual-format chain emission (sentence + query) per D-3007; `SqrtAdaptiveBuffer` strategy dispatch with `random_shuffle` default per D-3004. 4 tests. |
| 1.5 | ✅ | vast.ai H100 training harness (`scripts/train_remote.py` + aggregator). Not exercised in production. |
| 2   | ✅ | `_validate_chain_replay_2hop_em` + closed-set EM evaluator. 3 tests. |
| 3   | ✅ | `FactGraph.suggest_relation_chain` + `Nexus16Engine.answer_iterative`. **`inference.iterative_multihop` default is `true`.** End-to-end paraphrase-robust at 113 / 114 probe queries (`probe_end_to_end_paraphrase.py`). |
| 4   | ⚠️ | `chain_log` SQLite table + log/pickup/mark-consumed + per-hop confidence anti-poisoning gate. Wiring works (logging monotonic, pickup matches, training loss decreases). **Self-teaching signal is null at the engine layer** — `factgraph.query` doesn't read HSM weights, so chain training never reaches `engine.query()`. See `probe_chain_log_self_teaching.py`. Step 4 is currently **diagnostic infrastructure**. |
| 6   | ⚠️ | Bottom-up predictive coding loss in `run_training_step`; `_pc_anchor` deepcopy refreshed per cycle. **Anti-forgetting effect is marginal at our scale**: PC reduces drift by only 14.6pp (203.77% → 189.17%); retention 0.33 → 0.35, NOT the lab's claimed ≥0.95. Per-cycle anchor refresh allows cumulative drift. See `probe_pc_retention_gate.py`. Step 6 is shipped as wiring; longer-anchor scheme would be needed for the lab's anti-forgetting claim. |

### Engine UX (production-ready)

- **Confidence-floor abstain.** `inference.abstain_threshold: 0.5` default.
  Below threshold, `engine.query()` returns `answer=""` with `route="abstain"`
  and `metadata["abstained_answer"]` preserves the best guess. Web UI renders
  this as "Not confident enough to answer" with the muted best-guess shown.
  3 unit tests.
- **Web UI** (`web_static/app.js`, `app.css`) handles abstain gracefully.

### Configuration deltas applied during loop

- `inference.iterative_multihop: false → true`
- `inference.abstain_threshold: 0.5` (new)
- `sleep.consolidation.chain_ratio: 0.50 → 0.20` (D-3017)
- `sleep.consolidation.chain_ratio_min: 0.25 → 0.10` (D-3017)
- `sleep.consolidation.dual_format_chains: true` (D-3007)
- `sleep.consolidation.sampling_strategy: random_shuffle` (D-3004)
- `sleep.consolidation.pc_loss_enabled: true`
- `sleep.consolidation.pc_loss_weight: 0.5`

### Real-world surface-form coverage (deterministic non-Gemini)

| Probe | Pass |
|---|---|
| `probe_end_to_end_paraphrase.py` (paraphrase, hop-1+hop-2) | 50 / 50 |
| `probe_case_punctuation.py` (case + punct, hop-1) | 40 / 40 |
| `probe_relation_synonymy.py` (novel relations) | 15 / 15 |
| `probe_multiword_entities.py` (multi-word + collisions) | 8 / 9 (homograph ambiguity) |
| `probe_unknown_queries.py` (graceful failure) | 0 confidently-wrong, 0 crashes |
| `probe_contradictions.py` | confidence-priority deterministic ordering |
| `probe_scale.py` (10 → 1000 facts) | EM=1.00, query ~1ms, ingest 33% faster with `add_facts` bulk API |

**Test suite: 73 tests passing** (`python -m pytest -q`).

## Next

In order of impact:

1. **HSM-keyed multi-hop inference: REJECTED via TDD**. `tests/test_hsm_keyed_retriever.py`
   defined the contract (chain-trained HSM should answer multi-hop better
   than random); `src/nexus16/hsm_inference.py` shipped the minimum
   `HSMKeyedRetriever`; `scripts/probe_hsm_inference.py` measured the
   side-by-side. Result: **trained HSM-keyed = 0.20 EM = random baseline**;
   FactGraph engine path = 1.00 EM. Chain replay produces zero queryable
   parametric memory at our scale. Root cause: AMM stores
   `write_value_proj(pooled_chain_text)` in projection space — content-
   addressable memory of training pooled outputs, not entity-keyed
   retrieval. Training objective is next-token MSE, not query→answer
   lookup. The benefit test is permanently `xfail` documenting the limit.
   Module is opt-in research code; not wired into the engine. Reviving
   would require redesigning the AMM write path to store
   (query → answer-entity-embedding) pairs trained against a retrieval
   objective — a separate research project.

2. **Step 7 (residual)** — `dW2_cross_domain_cosine` telemetry on
   `CycleMetrics.metadata` and the alignment-gate measurement (5×5
   `random_shuffle` vs `block` at fixed seed). Strategy dispatch already shipped.

3. **PC anchor scheme upgrade** (Step 6 followup) — replace per-cycle
   refresh with either task-boundary detection or exponentially-weighted
   anchor; re-run `probe_pc_retention_gate.py` until retention ≥ 0.95.

4. **Step 5** — H100 sweep. **No longer meaningful** unless #1 above is
   re-architected — the HSM training has no path to influence engine
   answers, so chain-replay sweep results don't translate to user-visible
   improvement. Recommend deprioritizing Step 5 until the AMM rewrite or
   an alternative HSM-bridging path is in scope.

## Real-world robustness watchlist

The lab's synthetic-token regime does not survive paraphrase. Confirmed by
`probe_key_subtraction.py` (D-3037 collapse 0.956 → 0.41 under paraphrase).
The plan's iterative-inference design (Step 3, FactGraph traversal + BM25
router) survives paraphrase; key-subtraction does not. Future findings should
be probed under the same lens before adoption: **does the mechanism rely on
token identity between query and stored representation? If yes, it likely
fails in production.**

## Loop state

Recurring agent (`/loop 30m`) currently **stopped**. The cron job ran 20+
ticks during the post-loop hardening session, surfaced and fixed multiple
real bugs (paraphrase robustness, possessive tokenization, apostrophe quotes,
confidence-priority sort, substring collisions, confidently-wrong on unknown
relations, ingestion O(n²)), validated 113/114 probe coverage, and produced
the honest Step 4 / Step 6 measurements documented above. Restart with `/loop`
when there's reason to expect new lab findings worth tracking.

## Key research references

- **D-2961** — iterative inference; justifies Step 3.
- **D-2964** — chain-format is the minimal training fix.
- **D-2974 / D-2996** — PC loss for anti-forgetting; mechanism is hidden-state
  stability. Drives Step 6 wiring (anti-forgetting effect not reproduced
  locally — see Step 6 caveat above).
- **D-3004** — `random_shuffle` > `round_robin` > `block` for gradient
  alignment.
- **D-3007** — dual-format replay. Shipped in Step 1b.
- **D-3017** — 20% chain fraction is the joint composition+retention optimum.
- **D-3020 / D-3042 / D-3085 / D-3086** — PC+IS combined loss caveats; IS
  is composition-type-specific and doesn't generalize to transformers.
  Step 6.5 (auxiliary IS head) **deprioritized**.
- **D-3037 / D-3056 / D-3098** — key subtraction breakthrough; rejected for
  our system because (a) entity-overlap BM25 absorbs the same problem cheaper,
  (b) random Gaussian embeddings replicate canonical EM but fail on NL
  wrappers (`probe_key_subtraction_embedding_modes.py`), (c) integration
  would replicate FactGraph capability rather than add new capability.
- **D-3050 / D-3064 / D-3082** — sentence-transformer canonicalization;
  rejected for our system because relation synonymy probes show 15/15 EM via
  entity-overlap (`probe_relation_synonymy.py`).
- **D-3068** — closes the W_hop hop-router hypothesis; weight-level routing
  doesn't work, validates our orchestration-level Step 3 design.
- **D-3087** — sequential 2-hop lookup via two inference passes → 0.900
  recall closes the lab's composition arc; matches what our Step 3
  FactGraph traversal does at the orchestration level.
