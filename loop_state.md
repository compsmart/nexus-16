# NEXUS-16 Loop State

This file is the resumption record for the recurring background agent.
Update it at the END of every invocation.

## Last invocation

- **Timestamp**: 2026-04-30 (post-loop hardening, plan `sequential-seeking-cook.md`)
- **Highest finding ID seen in lab**: D-3104
- **Test suite**: 70 tests green
- **What shipped**:
  1. **`iterative_multihop` default flipped `false` → `true`** in `configs/default.yaml` and `src/nexus16/config.py`. All probes still 113/114; tests still green.
  2. **Confidence-floor abstain** at `Nexus16Engine.query` boundary. New config `inference.abstain_threshold` (default 0.5). Below threshold, `result.answer` is blanked, `route` becomes `"abstain"`, original answer preserved in `metadata["abstained_answer"]`. 3 new abstain tests. `_make_engine` test fixture defaults `abstain=False` so retrieval-correctness tests aren't masked. Production-meaningful improvement: probe_unknown_queries now correctly abstains on long-noise queries that previously returned "Paris" at 0.6.
  3. **Step 4 self-teaching probe** — `scripts/probe_chain_log_self_teaching.py` measured 10 cycles of real consolidation. **Honest result: wiring works (logging monotonic, pickup matches, loss decreases 0.039→0.01), but self-teaching signal is null at the engine layer. Single-pass EM stays 0/5, confidence stays 0.900.** Reason: `factgraph.query` doesn't read HSM weights, so chain training improvements never reach `engine.query()` on multi-hop queries. Step 4 is **diagnostic infrastructure**, not active learning, until an HSM-keyed multi-hop inference path is wired. Documented in STATUS.md.

## Real next step

**Wire HSM-keyed multi-hop inference into the engine** (now Step 8 in spirit). Without it, every cron tick of optimization to chain replay / PC loss / sampling strategy produces no user-visible benefit. Two shapes documented in STATUS.md "Next" section.

## Post-loop hardening — additional measurements

- **`scripts/probe_pc_retention_gate.py`** (Step 6 retention gate measurement). Result: PC loss reduces drift by only 14.6pp (203.77% → 189.17%) at our scale; retention 0.33 → 0.35, NOT the lab's 0% forgetting / ≥0.95 retention claim. Per-cycle anchor refresh accumulates drift. Documented in STATUS.md as known limitation. Step 6 is **load-bearing as wiring, not as anti-forgetting**.
- **Web UI abstain rendering**: `app.js` + `app.css` updated to render `route="abstain"` as "Not confident enough to answer" with the abstained best-guess and threshold shown in muted text.
- **Test suite**: 73 tests green (incl. 3 web tests).
- **This tick**: triage-only. D-3100/D-3101/D-3102 add three real-world robustness wins to the GATED-RECONSIDER key-subtraction case (structured interference, cross-domain, HotpotQA 80% expressibility ceiling). D-3099 (HRR multi-hop formula) and D-3103/D-3104 (IB ≈ Entropy 5-seed validations refuting D-3079, confirming D-3047) are out-of-scope or false-positive cleanups. Updated the rejected-list entry with the full evidence chain. No code changes — adoption still pending user approval.
- **This tick**:
  - **D-3098** (★5) **strengthens GATED-RECONSIDER for key subtraction**: perfect 1.0 EM with frozen GPT-2 token embeddings (~150MB, just lookup table). Significantly lower integration barrier than ST embeddings (~500MB + encoder forward pass). Updated rejected-list entry with the new evidence.
  - **D-3094 / D-3097** — explicit canonicalization + HRR pipeline for NEXUS-LM-1 / structural hop2 asymmetry. Reinforces rejection of D-3050/D-3064 ST-canonicalization for our system.
  - **D-3095 / D-3096** — different track (HRR), out of scope.
  - No code changes shipped this tick — pure plan annotation, since D-3098 still requires structural work and user approval.
- **This tick**: triage-heavy.
  - **D-3086 + D-3085**: **deprioritize queued Step 6.5** (PC+IS auxiliary head). D-3086 shows replay alone at r40 (0.9889) surpasses PC+IS combined (0.9333) — replay is load-bearing, PC is stability scaffold, IS is incremental. D-3085 shows IS+replay forgetting prevention does NOT generalize to transformers (90% forgetting at n_replay=2). Our HSM is transformer-style. Plan note updated to recommend "more chain replay first" before pursuing Step 6.5.
  - **D-3087** (★5): sequential 2-hop lookup via two inference passes → 0.900 recall, closes composition arc. **Validates our shipped Step 3 design** (which does exactly that via FactGraph traversal — orchestration-level rather than HSM-internal).
  - **D-3093** (★5): D-3060's 4× IB efficiency claim refuted at 5 seeds (IB ≈ Entropy). False-positive correction; confirms our earlier triage was right not to pursue IB gating.
  - **D-3083 / D-3084** (IS scaling, IS structure-specificity), **D-3088 / D-3089** (loss gate, output-dominated forgetting), **D-3090 / D-3091 / D-3092** (sma track meta-controller) — note in queue, no immediate action.
- **This tick**:
  - **D-3081/D-3082 triaged**: HRR synonymy negative result (out of scope) and a production-blocker for the lab's K=4 ridge regression on hop-2 (reinforces our existing rejection of D-3050/D-3064 ST-canonicalization).
  - **Shipped `FactGraph.add_facts` bulk API** — last tick's queued optimization. Defers a single BM25 rebuild to the end of insertion vs per-fact rebuilds. `probe_scale.py` extended to compare: 1000-fact ingest **2.83s → 1.88s (33% faster)** with EM held at 1.00. Two regression tests added (`test_add_facts_bulk_indexes_correctly`, `test_add_facts_resolves_relation_aliases`).
- **This tick**:
  - **D-3078 (★5)**: end-to-end NL deployment gate — 95% EM via ST parser + key subtraction. Strengthens GATED-RECONSIDER case for key subtraction but our FactGraph orchestration is already at 1.00 EM on tested paraphrase queries (cheaper, no ST dep). Noted, no code change.
  - **D-3077 (★5)**: key subtraction CI-compatible at 10-task horizon (98.89% beam EM). Continues the GATED-RECONSIDER chain.
  - **D-3079/D-3080** (IB scaling) and **D-3075** (HRR methodology bug) — out of scope.
  - **Regression coverage** for tick-13's unmatched-content penalty fix added: `test_unknown_relation_query_returns_low_confidence` and `test_possessive_query_does_not_trigger_unmatched_penalty` in `tests/test_engine_paraphrase.py`. Both green.
- **This tick**: D-3074 not actionable (continues lab's HSM-with-chain-replay paradigm; our FactGraph orchestration absorbs paraphrase at a different layer). Used the slot for a new scale probe `scripts/probe_scale.py` covering 10/100/500/1000-fact graphs. Findings: **EM stays at 1.00 across all scales**, query time is flat at ~1ms, ingestion is O(n²) due to `bm25.rebuild` being called per `add_fact`. Real-deployment fact counts are fine; queued a `bulk_add_facts` API as a future optimization (a non-urgent code-change, not pursued unilaterally).
- **This tick**:
  - **D-3068 closes the W_hop hop-router hypothesis** — linear weight-level hop-router plateaus at 5-7%. Validates our orchestration-level Step 3 traversal as the correct call. Plan note updated.
  - **Other findings triaged**: D-3065 (IS+1-replay, future Step 6.5), D-3066/D-3067 (IS limits, gate scaling — out of plan scope), D-3069 (4-primitive package — TinyCI architecture, not our HSM), D-3070-3072 (sma track), D-3073 (statistical correction).
  - **`scripts/probe_unknown_queries.py`** — new probe for graceful failure modes (unknown entities, unknown relations, malformed input). Surfaced one **confidently-wrong** bug: "national_dance of France" returned "Paris" at 0.60 confidence because the engine ignored that the requested relation has no fact match.
  - **Fix in `_query_score`**: added unmatched-content penalty — content tokens in the query absent from both fact entities and relation lower the score. Possessive-normalized so "Hamlet's" doesn't flag against fact subject "Hamlet". Capped at one token's worth so synonym-heavy queries ("how many people in Tokyo") aren't zeroed out.
  - **After fix**: 0 confidently-wrong, all probes still pass, 61 tests green.

### Cumulative real-world surface-form coverage (across 5 probes)

| Probe | Pass |
|---|---|
| `probe_end_to_end_paraphrase.py` (paraphrase hop-1+hop-2) | 50/50 |
| `probe_case_punctuation.py` (case + punct, hop-1) | 40/40 |
| `probe_relation_synonymy.py` (novel relations) | 15/15 |
| `probe_multiword_entities.py` (multi-word + collisions) | 8/9 |
| `probe_unknown_queries.py` (graceful failure) | 0 confidently-wrong, 0 crashes |
| **TOTAL EM** | **113/114 = 0.991** + clean failure handling |
- **This tick**:
  - **D-3062 / D-3063**: HRR revision refresh tradeoff (no plan impact); NMI methodology issue (out of scope).
  - **D-3064** (★5): K=4 ridge regression canonicalization fully restores synonym-noise EM. Inherits D-3050's verdict — our entity-overlap BM25 absorbs synonymy at a different layer; not actionable.
  - **`scripts/probe_multiword_entities.py`** — new probe covering multi-word entities, substring collisions, homographs, disambiguator parens. Initial run: 7/9. Surfaced a real edge case: query "what is New York" returned "City" (matched "New York City") not "State" (matched "New York"), because both facts tied on entity_overlap and canonical_key descending tiebroke wrong.
  - **Fix in `factgraph.query`**: added subject-coverage as a sort field — `(score, subject_coverage, confidence, canonical_key) DESC`. Subject coverage = `|query ∩ subject_tokens| / |subject_tokens|`, prefers tight matches. After fix: 8/9. Only remaining miss is the homograph (Apple Company vs Apple Fruit), which is fundamental ambiguity — the engine has no disambiguation context.

### Cumulative real-world surface-form coverage (across 4 probes)

| Probe | Pass |
|---|---|
| `probe_end_to_end_paraphrase.py` (paraphrase, hop-1+hop-2) | 50/50 |
| `probe_case_punctuation.py` (case + punct, hop-1) | 40/40 |
| `probe_relation_synonymy.py` (novel relations) | 15/15 |
| `probe_multiword_entities.py` (multi-word + collisions) | 8/9 |
| **TOTAL** | **113/114 = 0.991** |
- **This tick** — three things:
  1. **D-3056 unblocks the key-subtraction reconsideration**: lab achieves 97.3% EM on real ST embeddings, mitigating the paraphrase failure mode our local probe found with hash embeddings. Path moved from REJECTED to GATED-RECONSIDER (structural work + ~500MB dep — needs user approval before adoption).
  2. **D-3053–D-3055, D-3057–D-3061 triaged**: out-of-scope or extensions of already-tracked findings. None require code changes.
  3. **Regression test for tick-10 confidence-priority fix**: added `test_higher_confidence_fact_wins_among_contradictions` and `test_fact_selection_is_deterministic_across_insertion_orders` in `tests/test_engine_paraphrase.py`. Both green.
- **This tick**:
  - **D-3051**: triple-format generalizes to 3-hop with novel EM=0.9275. Future polish, not actionable now.
  - **D-3052**: refines D-3034 — at 400-step total budget, simultaneous dual-format both reach ≥0.906 (gradient competition resolves with budget). Sequential injection is *worse*. Updated D-3034 caveat in `_mine_chains_from_replay` to reflect "BUDGET, not CONCURRENCY" framing.
  - **`scripts/probe_contradictions.py`** — new probe testing how engine handles conflicting facts. Surfaced TWO real bugs:
    1. Confidence completely ignored when picking among facts with identical token overlap (lower-conf Paris beat higher-conf Lyon).
    2. Insertion order dictated tie-breaks, non-deterministic across reloads.
  - **Fix in `factgraph.query`**: sort key changed from `score` to `(score, fact.confidence, canonical_key)` descending. Confidence now breaks token-overlap ties; canonical_key makes the ordering fully deterministic. Probe now correctly prefers higher-confidence answers; insertion-order dependence eliminated. Paraphrase probe still 50/50; tests still green.
- **This tick**: triaged 4 new findings; only D-3050 (sentence-transformer relation synonymy clustering) was potentially actionable. Wrote `scripts/probe_relation_synonymy.py` to test whether our system actually has a synonymy gap. Result: 15/15 = 1.000 EM on relations completely absent from RelationRegistry — entity-overlap BM25 absorbs synonymy at a different layer than the lab's clustering metric. D-3050 added to rejected list. D-3047 (IB gating, different track), D-3048 (3-hop hierarchical, recurring no-consol pattern), D-3049 (HRR clustering fails — negative result, validates our paraphrase robustness concern) — none actionable for this plan.
- **This tick**: lab unreachable, did queued local work. Added 2 tests in `tests/test_chain_log.py` covering the revision flow:
  1. `test_revision_flow_via_store_delete_and_rebuild` — basic data-layer revision path: `store.delete_fact` + `upsert_fact` + `factgraph.rebuild_from_facts` correctly replaces the answer.
  2. `test_chain_log_does_not_block_revision` — with a stale chain in the log, the post-revision iterative query (a) returns the corrected answer and (b) writes a NEW chain referencing the corrected facts. Both stale and fresh chains coexist in the log until consolidation consumes them. **This is D-3005's "always-write-first" self-correcting mechanism in action — the system catches up to revisions without an explicit purge step.** Surfaced organically while writing the test.

## Previous tick (tick 7)
- **This tick**: triaged 5 new lab findings; applied caveat-only changes to plan:
  - **D-3042** — PC+IS is composition-type-specific (best for entity-entity, WORST for rule-application −16.7pp). Caveat added to Step 6.5 queued plan; PC alone remains universal.
  - **D-3043** — delta-H self-supervised gate primitive (99.6% recall). Different gate semantics than our AMM write_gate; queued as future architecture work.
  - **D-3044** — composition wall is architectural connectivity. Our Step 3 already provides this at the orchestration level (validated paraphrase-robust). Lab's `W_hop` is the weight-level alternative. Logged as complementary future architecture line.
  - **D-3045 / D-3046** — IL vs RL meta-controller (sma track). Out of scope.
- None of the new findings rely on token-identity between query and stored memory — no paraphrase probe needed.

### Cumulative real-world surface-form coverage

| Surface variation class | EM |
|---|---|
| Hop-1 paraphrase (5 variants × 5 chains) | 25/25 |
| Hop-2 paraphrase (5 variants × 5 chains) | 25/25 |
| Hop-1 case/punctuation (8 variants × 5 chains) | 40/40 |

That is **90 / 90** end-to-end engine queries answering correctly under realistic surface-form noise, using only deterministic non-Gemini scoring.
- **Steps complete**: 1, 1b, 2, 3 (paraphrase-robust end-to-end), 4 (chain_log impl), 6 (PC loss impl)
- **Steps owed**: Step 4 D-3005 revision test, Step 7 residual telemetry/measurement, Step 6 retention gate measurement, Step 5 H100 sweep, unit-test regression coverage for the engine multi-hop fix and possessive normalization
- **Cron job ID**: eccc168d (every :07/:37 — `7,37 * * * *`)

### This tick's deliverable: possessive-form paraphrase fix

Identified that `tokenize("France's")` keeps the possessive token (`"france's"`) which never overlaps the bare `"france"` indexed for the stored fact. BM25 retrieval failed; `_query_score` entity_overlap was 0; `factgraph.query` returned empty.

Shipped:
- New `nexus16.utils.tokenize_for_search` — emits both bare and possessive forms; isolated from the global `tokenize` (which backs `hash_embedding` and HSM training and must stay token-stable).
- `BM25Prefilter.rebuild` and `BM25Prefilter.search` switched to `tokenize_for_search`.
- `FactGraph._content_tokens` and `_answer_for_query` switched to `tokenize_for_search`.

### Cumulative probe progression (last 2 ticks)

| | Hop-1 EM | Hop-2 EM |
|---|---|---|
| Pre-fixes (tick 3 start) | 4/5 | **0/5** |
| After tau-shortcut + heuristic (tick 3 end) | 4/5 | 4/5 (one variant 0.2) |
| **After possessive fix (tick 4 end)** | **5/5** | **5/5** |

50/50 query variants × chains correct end-to-end with paraphrased natural language. Sharp contrast with D-3037 key subtraction (0.41 EM under same regime). The combination of (a) BM25 over rebuilt fact sentences, (b) possessive-aware tokenization, (c) canonical-graph traversal once an entity is seeded, (d) iterative re-routing when the heuristic detects multi-hop intent — is the real-world-viable design.

## Notes from initial pass

- **D-3032** (negative result, HRR clustering fails relation synonymy): independent confirmation from a different lab track that token-identity-dependent mechanisms fail under paraphrase. Supports our paraphrase-robustness watchlist.
- **D-3035** (IS enables 1-shot OOD generalization): supports the queued Step 6.5 PC+IS combined-loss work after Step 6 retention gate measures.

## Real-world failure modes already validated

- **D-3037 key subtraction collapses under paraphrase** — `scripts/probe_key_subtraction.py` shows 0.956 → 0.41 EM when query relations are paraphrased vs stored canonical relations. Mechanism not adopted.
- **Step 3 (FactGraph + BM25 + traversal) survives paraphrase** — `scripts/probe_iterative_paraphrase.py` shows traversal EM = 1.00 across canonical, registry-alias, paraphrase, and NL-wrapper variants on a 5-chain corpus. Confirms the design assumption that graph-traversal-based iterative inference is the right call, not key subtraction.

## Each-invocation checklist

1. Read this file and `STATUS.md`.
2. Query the lab for findings newer than the recorded "Highest finding ID seen". Use `mcp__claude_ai_ai-research-lab__list_findings` sorted by date.
3. For each new finding, ask:
   - Is the experiment in a synthetic atomic-token regime, or has it been tested with paraphrased / NL queries?
   - Does the proposed mechanism rely on token identity between query and stored memory? (If yes — flag with high suspicion; build a probe before adopting.)
   - Does it conflict with any plan delta we've already shipped? (e.g., D-3017 chain_ratio).
4. Apply only high-leverage, low-risk changes (config tweaks, comments). Anything algorithmic (new memory class, new loss term, etc.) requires a probe script first.
5. Run `python -m pytest -q --ignore=tests/test_web.py` and confirm green before finalizing.
6. If a probe is warranted, write it to `scripts/probe_<topic>.py`, run it, capture the result here.
7. Update this file: bump "Highest finding ID seen", record what changed and what didn't, list rejected ideas with reasons.
8. End-of-turn message to user: one paragraph — what changed, what was rejected and why, what's queued.

## Rejected adoption candidates (don't re-pursue without new evidence)

- **Structured-AMM with key subtraction (D-3037/D-3038/D-3039)** — fails on paraphrased queries (probe_key_subtraction.py: 0.41 EM with hash-based unnormalized embeddings).
  
  **STATUS: REJECTED — defense-in-depth only, not new capability** (revised after `probe_key_subtraction_embedding_modes.py`, post-loop).
  
  Lab evidence chain (positive): D-3056 (97.3% with ST), D-3057 (beam B=3 → 100% at depth 4), D-3058 (CI-compatible 5-task), D-3077 (10-task 98.89%), D-3078 (95% e2e with NL parser), D-3098 (1.0 with frozen GPT-2 tokens), D-3100 (robust to structured interference), D-3101 (cross-domain 90.7%), D-3102 (HotpotQA 80% expressibility ceiling).
  
  **Local probe finding** (`probe_key_subtraction_embedding_modes.py`): random Gaussian per-token embeddings — no pretraining at all — give canonical=1.00 / paraphrase=0.78 / NL-wrapper=0.30. Hash embeddings give 0.96 / 0.51 / 0.42. Gaussian beats hash everywhere but **NL wrappers break both** because filler tokens add equal-magnitude noise to the residual.
  
  **Why this matters**: the lab's NL results require pretrained semantic clustering (filler tokens have low/distinctive magnitude). Without pretraining, key subtraction handles canonical and simple paraphrase but fails on NL queries.
  
  **Why our system doesn't need it**: FactGraph + BM25 + canonical traversal already gets 1.00 EM on NL paraphrase queries (all 90+ probe variants), via a fundamentally different mechanism (token overlap dilutes filler influence rather than amplifying it). Key subtraction with Qwen 2.5 0.5B token table (~115MB, ~half-day work) would match what FactGraph already does — defense-in-depth, not new capability.
  
  **One real takeaway worth keeping**: if we ever revive this, replace `hash_embedding` with a per-token Gaussian table (no pretraining, ~zero cost) — Gaussian beats hash at every condition. Sparse signed-hash collisions create cross-token interference; dense Gaussian doesn't.
- **Sentence-transformer relation canonicalization (D-3050)** — `scripts/probe_relation_synonymy.py` shows 15/15 EM on relations absent from `RelationRegistry`, because our entity-overlap-dominant BM25 absorbs synonymy at a different layer than the lab's clustering objective. ~500MB sentence-transformers dependency for no measurable gain. Reconsider only if a future probe surfaces a relation-synonymy regression that BM25 entity matching can't recover.

## Conversation testing

The user wants real-world conversation testing. Approach options:
- **Manual**: ask the user to drive a session via the CLI/web UI, log queries.
- **Agent-driven**: spawn a `general-purpose` agent that converses with another instance and reports failures. Best for paraphrase-robustness regression.
- **Replay-driven**: use `D:/ai/agents/nexus-16/scripts/probe_*.py` style scripts to enumerate paraphrase variants of canonical queries and measure EM.

For initial loop iterations, prefer **replay-driven probes** (deterministic, fast, captureable) over agent conversation (expensive, non-reproducible). Escalate to agent-conversation only for testing query-router behavior end-to-end.

## Plan deltas pending

None at top of this loop. Step 4 chain_log shipped; awaiting D-3005 revision test before Step 7/Step 5.
