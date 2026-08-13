# NEXUS-16 — Symbolic Knowledge Graph + BM25

**The approach in one sentence:** facts live as edges in a typed multigraph, retrieval is graph traversal ranked by BM25 lexical match, and a Gemini reader turns the retrieved evidence into an answer.

NEXUS-16 is the first of five independent AI memory architectures (NEXUS-16 through NEXUS-20). Each takes a different bet on how to store, retrieve, and reason over facts. This one takes the *symbolic* bet: nothing is learned at retrieval time, everything is inspectable, and the whole system runs without a single embedding model.

## How the five differ

| | **Nexus-16** | [Nexus-17](https://github.com/compsmart/nexus-17) | [Nexus-18](https://github.com/compsmart/nexus-18) | [Nexus-19](https://github.com/compsmart/nexus-19) | [Nexus-20](https://github.com/compsmart/nexus-20) |
|---|---|---|---|---|---|
| **Core idea** | **Knowledge graph + BM25** | Sparse Distributed Memory composite | Additive-key triple store | HRR FactGraph | Entity-structured HRR + tree walker |
| **A fact is** | **an edge in a typed multigraph** | a distributed vector in hash-indexed cells | `k = e(s) + e(p)`, `v = e(o)` | `bind(s ⊛ r ⊛ o)` summed into one vector | the same, but keyed by opaque entity ID |
| **Retrieval** | **edge traversal + BM25** | content-addressable hash recall | cosine-NN over additive keys | sequential algebraic unbind | iterative tree walk + set-valued probe |
| **Multi-hop** | **iterative graph walk** | mixed replay across FactGraph | beam search via key subtraction | one-shot unbind chain | sequential hop-at-a-time walk |
| **Persistence** | **durable (SQLite)** | volatile | durable (JSON) | in-memory | in-memory + JSON snapshot |
| **Needs an embedding model** | **no** | yes | yes | yes | yes |
| **Idle memory** | **~600 MB** | ~2 GB | ~2.4 GB | ~4.5 GB | ~4.5 GB |

In one line each:

- **Nexus-16** — *symbolic*. Cheap, transparent, durable. BM25 doesn't follow chains, so multi-hop leans on the reader.
- **Nexus-17** — *neural-composite*. SDM stores, an HSM gate decides what to consolidate, a FactGraph routes. Strongest multi-hop when paired with a reader.
- **Nexus-18** — *algebraic*. One additive sum per fact. The most accurate single-stage retriever of the five.
- **Nexus-19** — *holographic*. All facts superposed into one vector, retrieved by unbinding. Best scalability: 100% EM at 1000 facts.
- **Nexus-20** — *entity-structured*. Opaque IDs separate surface strings from identities; the only one to do genuine 3-hop and 4-hop standalone.

## Why this one is the cheapest to host

NEXUS-16 needs **no embedding model of any kind**. Retrieval is BM25 over fact sentences plus typed graph traversal, and the AMM write path uses deterministic hashed token embeddings (`utils.hash_embedding`) rather than a learned encoder. There is nothing to download and nothing to keep resident.

Gemini is used only for the two roles that genuinely need a language model:

| Role | Module | Model |
|---|---|---|
| Triple extraction from prose | `ingestion.py` | `gemini-2.5-flash-lite` |
| Evidence → answer synthesis | `answering.py` | `gemini-2.5-flash-lite` |

Both are optional. Ingest triples directly and set `answering.use_gemini: false` and the system runs fully offline and fully deterministic.

## Quick start

```powershell
pip install -e ".[dev]"

copy .env.example .env      # then put your Gemini key in it
python scripts/seed_demo.py # load the committed demo corpus

nexus16 query "What is the capital of France?"
nexus16 web                 # browser UI at http://127.0.0.1:8000
```

`.env` holds the key — it is gitignored:

```
GOOGLE_API_KEY=your-key-here
```

`GEMINI_API_KEY` is accepted as an alias. Real environment variables take precedence over the file, so container-injected secrets are never overridden.

## The demo corpus

`data/demo_facts.json` ships with the repo: 33 facts across three domains (geography, companies, science) plus a question set spanning 1-hop, 2-hop, paraphrase, case/punctuation noise, and one unanswerable question.

The SQLite store itself is gitignored — build it in one command:

```powershell
python scripts/seed_demo.py --reset --check
```

```
[seed] 10 facts from ['geography'] -> artifacts\nexus16.sqlite

[OK  ] (1-hop) capital of France                         -> 'Paris'    route=factgraph
[OK  ] (1-hop) What is France's capital city?            -> 'Paris'    route=factgraph
[OK  ] (1-hop) CAPITAL OF BRAZIL.                        -> 'Brasilia' route=factgraph
[OK  ] (2-hop) continent of capital of France            -> 'Europe'   route=iterative_multihop
[OK  ] (2-hop) located_in of has_capital of Egypt        -> 'Africa'   route=iterative_multihop
[OK  ] (unknown) Who is the king of Atlantis?            -> ''         route=factgraph

[seed] 10/10 exact match (no LLM in the loop).
```

That run has **no model in the loop at all** — pure graph traversal and BM25. Turn the reader on to get the natural-language phrasings and the wider corpus:

```powershell
python scripts/seed_demo.py --reset --domains all --gemini --check
# [seed] 13/13 exact match (Gemini evidence answerer).
```

That contrast is the honest summary of this architecture: the graph reliably *finds* the facts; a reader is what turns "continent of capital of France" and "What continent is the capital of France in?" into the same answer.

## Architecture

```
Ingest:  text --> Gemini 2-pass extractor --> Fact(subject, relation, object)
                                                 |
                              +------------------+------------------+
                              |                  |                  |
                         FactGraph            AMM/HSM           SQLiteStore
                    typed multigraph      hashed-token        durable snapshot
                    + BM25 prefilter      associative memory  (rehydrates the
                                                               graph on startup)

Query:   question --> BM25 prefilter --> QueryRankRouter
                                              |
                          +-------------------+-------------------+
                          |                                       |
                  single-pass traversal                  iterative multi-hop
                  (1-hop questions)                      (chained questions)
                          |                                       |
                          +-------------------+-------------------+
                                              |
                                   abstain gate (confidence < 0.5)
                                              |
                                   Gemini evidence answerer (optional)
```

| Component | File | Role |
|---|---|---|
| FactGraph | `factgraph.py` | typed multigraph, predicate edges, BM25 prefilter, relation registry |
| QueryRankRouter | `router.py` | picks single-pass vs iterative traversal per query |
| AMM + HSM | `amm.py`, `hsm.py` | associative memory over hashed token embeddings; sleep-time consolidation |
| SleepEngine | `sleep.py` | acquisition + consolidation replay, chain-ratio scheduling |
| SQLiteStore | `storage/sqlite.py` | durable facts; the FactGraph is rebuilt from it at startup |
| IngestionLayer | `ingestion.py` | Gemini two-pass extraction + format diversification |
| Answerer | `answering.py` | Gemini evidence synthesis with an abstain path |

### Configuration that matters

Defaults in `configs/default.yaml`:

- `inference.iterative_multihop: true` — multi-hop questions go through the paraphrase-robust traversal path. **Don't turn this off** unless you always use a reader: single-pass on a multi-hop question returns the *bridge* fact (e.g. "Paris" when asked the continent of France), which is confidently wrong.
- `inference.abstain_threshold: 0.5` — below this, the engine returns `answer=""` with `route="abstain"` and keeps the best guess in `metadata["abstained_answer"]`. Set to `0.0` to disable.
- `sleep.consolidation.chain_ratio: 0.20` — joint composition + retention optimum (D-3017). Higher values erode 1-hop retention.
- `sleep.consolidation.sampling_strategy: random_shuffle` — highest gradient alignment (D-3004); `round_robin` is the documented fallback.

## Validation

73 unit tests plus a probe suite that measures end-to-end EM across surface-form dimensions:

```powershell
python -m pytest -q
python scripts/probe_end_to_end_paraphrase.py   # paraphrase robustness
python scripts/probe_case_punctuation.py        # UPPERCASE, trailing punctuation, quotes
python scripts/probe_relation_synonymy.py       # relations absent from the registry
python scripts/probe_multiword_entities.py      # multi-word entities, substring collisions
python scripts/probe_unknown_queries.py         # graceful failure
python scripts/probe_contradictions.py          # contradictory facts
python scripts/probe_scale.py                   # 10 -> 1000 facts
```

`probe_scale.py` reports EM=1.00 at query ~1 ms up to 1000 facts. `probe_end_to_end_paraphrase.py` currently scores 5/5 on all hop-1 surface forms and 3/5 on hop-2 — the two failing hop-2 variants are natural-language phrasings ("What continent is the capital of France in?"), which the Gemini answerer resolves.

## Known limitations

Stated plainly, because they're what distinguish this architecture from its siblings:

- **BM25 does not follow chains.** Multi-hop works via explicit iterative traversal, and natural-language multi-hop phrasings need the reader. This is the core trade of the symbolic approach.
- **Retrieval degrades as the corpus broadens.** The probes score near-perfect on a focused 10-fact chain set; across all three demo domains (33 facts) the deterministic traversal picks up cross-domain distractors and the iterative path can return the wrong branch. `seed_demo.py` defaults to the `geography` domain for this reason. The Gemini answerer restores 13/13.
- **No entity disambiguation.** "Apple" the company vs "Apple" the fruit resolves to whichever has higher confidence, with `canonical_key` as the deterministic tiebreak. Nexus-20 is the sibling that solves this properly.
- **No conversation memory.** Every query is stateless. "What's the capital of France?" then "What continent is it in?" — the second query has no idea what "it" means.
- **HSM training is dormant from the user's perspective.** The consolidation pipeline trains the HSM successfully (loss decreases, chain logging works), but `engine.query()` answers via FactGraph + BM25 and never reads HSM weights. A TDD attempt to wire HSM-keyed retrieval measured 0.20 EM — random baseline — against 1.00 for the FactGraph path. Root cause: the AMM stores `write_value_proj(pooled_chain_text)`, not entity-keyed information, so the training objective never optimises for query→answer lookup. Reviving it needs an AMM rewrite against a retrieval objective.
- **PC anti-forgetting is marginal at this scale.** D-2974 claims `pc_w=0.5` reaches 0% forgetting; `probe_pc_retention_gate.py` measures a +14.6pp drift reduction (203.77% → 189.17%) at 20 chains × 5 cycles. The per-cycle anchor refresh permits cumulative cross-cycle drift. The code path ships as wiring; matching the lab claim needs a longer-anchor scheme.
- **Prose ingestion requires Gemini.** Raw-paragraph → triples is Gemini-only. Everything downstream of extraction works offline.

## Project files

- `nexus16-technical-spec.md` — full architecture spec
- `STATUS.md` — plan state across development iterations
- `loop_state.md` — recurring-agent resumption record
- `data/demo_facts.json` — the committed demo corpus
