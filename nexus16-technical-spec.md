# NEXUS-16: Technical Design Document

**Version**: 2.0  
**Date**: 20 April 2026  
**Author**: Brad Foster / Claude (Architecture Design)  
**Status**: Demo Implementation Spec  
**Classification**: Internal — Developer Reference  
**Supersedes**: NEXUS-13 Redesigned v1.0

---

## 1. Executive Summary

This document specifies the NEXUS-16 Continual Intelligence Engine (CIE), a clean-sheet architecture informed by 3,400+ validated experimental findings from the AI Research Lab. The architecture is a streamlined four-layer design built around: a Holonomic Sequence Model (HSM) backbone replacing the transformer, a two-pass LLM extraction pipeline for comprehensive knowledge capture, a query-rank router replacing the external TrustScore confidence gate, and a highly compressed sleep protocol with validated adaptive buffers.

The system's core capability is **continual knowledge acquisition and multi-hop reasoning** — learning new facts and relationships indefinitely without catastrophic forgetting, composing multi-hop reasoning chains with depth-invariant accuracy, and doing so at bounded compute cost on modest hardware.

### Target Demo Scope

The demo should demonstrate:

- Ingestion of real-world knowledge (e.g., Wikipedia entity facts) across multiple domains
- Two-pass extraction capturing explicit, missed, implied, and derived facts
- Continual learning over 10+ CI cycles with disjoint-domain forgetting within the <=10% target and near-zero partial-overlap forgetting
- 2-hop and 3-hop compositional question answering
- Constant inference cost regardless of cycle count
- Query routing between AMM (direct retrieval) and FactGraph (graph traversal)

### Hardware Target

- Single GPU (RTX 3090/4090 or equivalent, 24GB VRAM)
- Gemini 2.5 Flash Lite as the extraction LLM (API-called, two passes per document)
- All custom components (HSM, AMM, FactGraph, sleep engine) fit in ~2GB VRAM

---

## 2. Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                          NEXUS-16                                     │
│                                                                      │
│  ┌───────────┐    ┌───────────────────────────────────────────────┐  │
│  │  Layer 1   │    │  INGESTION                                    │  │
│  │            │───▶│  Two-pass Gemini 2.5 Flash Lite extraction     │  │
│  │            │    │  Pass 1: Count + extract explicit facts        │  │
│  │            │    │  Pass 2: Missed, implied + derived facts       │  │
│  │            │    │  Format diversification                        │  │
│  │            │    │  Write-through to AMM + FactGraph              │  │
│  └───────────┘    └───────────────────────────────────────────────┘  │
│        │                                                             │
│        ▼                                                             │
│  ┌───────────┐    ┌───────────────────────────────────────────────┐  │
│  │  Layer 2   │    │  STORAGE                                      │  │
│  │            │    │  ┌─────────────────┐  ┌───────────────┐      │  │
│  │            │    │  │ HSM Backbone    │  │  FactGraph    │      │  │
│  │            │    │  │ + AMM Memory    │  │  (Relations)  │      │  │
│  │            │    │  │ (Facts/Recall)  │  │  (Composition)│      │  │
│  │            │    │  └─────────────────┘  └───────────────┘      │  │
│  └───────────┘    └───────────────────────────────────────────────┘  │
│        │                                                             │
│        ▼                                                             │
│  ┌───────────┐    ┌───────────────────────────────────────────────┐  │
│  │  Layer 3   │    │  RETRIEVAL                                    │  │
│  │            │    │  Query-Rank Router (empirical signal)          │  │
│  │            │    │  Low rank ──▶ AMM direct retrieval             │  │
│  │            │    │  High rank ──▶ BM25 + FactGraph traversal     │  │
│  └───────────┘    └───────────────────────────────────────────────┘  │
│        │                                                             │
│        ▼                                                             │
│  ┌───────────┐    ┌───────────────────────────────────────────────┐  │
│  │  Layer 4   │    │  SLEEP                                        │  │
│  │            │    │  Acquisition: Muon + UDCS early stopping      │  │
│  │            │    │  Consolidation: 1-3ep, mixed replay (50%)     │  │
│  │            │    │  Sqrt-scaled adaptive buffer (validated)       │  │
│  └───────────┘    └───────────────────────────────────────────────┘  │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 3. Component Specifications

### 3.1 Holonomic Sequence Model (HSM) — The Backbone

#### Purpose

The HSM replaces the transformer as the sequence-processing backbone. Its defining property is **O(1) inference state** — unlike a transformer's KV cache that grows with sequence length, the HSM maintains a fixed-size state (position + orthogonal frame on a learned Riemannian manifold) regardless of how many tokens or CI cycles have passed. This makes it inherently suited for a system that never stops learning.

#### How It Works

Instead of computing attention over all previous tokens, the HSM processes sequences by transporting a frame (think: an orientation in high-dimensional space) along a curved surface. Each token applies a rotation to the frame via a learned connection. The model's "memory" is encoded in the accumulated geometry of the path it has travelled.

Key components:

- **Metric Network**: A small MLP with spectral normalisation that learns the curvature of the manifold. This determines how the space is shaped — which directions are "close" and which are "far."
- **Cayley Transform**: Converts the metric network's output into exact orthogonal rotations. This is essential (D-2654: removing it drops accuracy by 43.1pp). The Cayley transform guarantees that the frame stays on the orthogonal group — no numerical drift, no renormalisation needed.
- **Input-Conditioned Scale Net**: An MLP that determines connection strength based on the current input. This is the single most critical component (D-2654: removing it drops accuracy by 64.5pp). It controls how much each token rotates the frame, effectively governing how strongly new information is integrated.
- **Blelloch Associative Scan**: Enables O(N log N) parallel training by decomposing the sequential transport into an associative operation that can be scan-computed on GPU.

Components explicitly **excluded** (validated as unnecessary):

- **Gain gate / Proprioceptive gate**: Contributes only 0.3pp (D-2654). Remove it.
- **Spherical normalisation (S^{d-1})**: Actively harmful — reduces accuracy by 47.2pp at d=256 (D-2654). The unnormalised manifold geometry is essential.

#### Implementation Spec

```python
class HolonomicSequenceModel(nn.Module):
    """
    Holonomic Sequence Model — transport-only backbone.
    
    Config:
        d_model: 256 minimum (corrected n=5 phase transition at d=128→256, D-2740)
        n_layers: 2 (sufficient for demo; scale as needed)
        scale_net_hidden: 128 (input-conditioned connection strength)
        scale_net_depth: 2 (MLP layers)
        use_cayley: True (MANDATORY — D-2654)
        use_norm: False (MANDATORY — D-2654)
        use_gain_gate: False (dispensable — D-2654)
    
    State:
        position: (batch, d_model) — current manifold position
        frame: (batch, d_model, d_model) — orthogonal frame (O(d²) fixed)
    
    Forward pass:
        For each token x_t:
            1. scale = scale_net(x_t)  # Input-conditioned connection strength
            2. A_t = metric_net(x_t) * scale  # Skew-symmetric generator
            3. R_t = cayley(A_t)  # Exact orthogonal rotation
            4. frame = frame @ R_t  # Transport frame
            5. position = position + frame @ x_t  # Update position
        Return: position (used for downstream read/classification)
    
    Training:
        Use Blelloch scan for parallel computation across sequence.
        Optimizer: Muon (D-2702 — maintains 100% at 2000 entities).
"""
```

**Metric Network detail:**

```python
class MetricNetwork(nn.Module):
    """
    Learns manifold curvature. Output is a skew-symmetric matrix
    (generator of rotations).
    
    Architecture:
        Linear(d_model, hidden) → SiLU → Linear(hidden, d_model²)
        → reshape to (d, d) → skew-symmetrise: A = (M - M^T) / 2
        Spectral normalisation on both linear layers.
    """
```

**Scale Net detail:**

```python
class ScaleNet(nn.Module):
    """
    Input-conditioned connection strength. THE critical component.
    
    Architecture:
        Linear(d_model, hidden) → SiLU → Linear(hidden, 1) → Softplus
    
    Output range: (0, ∞). The softplus ensures positive scaling.
    
    NOTE: If N>8 performance degrades, increase hidden dim or add
    layers. D-2655 showed N=16 failure at 0.32 matches fixed_scale
    ablation exactly — scale_net capacity is the bottleneck.
    When integrated with AMM (see 3.2), this limitation is bypassed
    entirely (D-2710).
    """
```

**Cayley Transform:**

```python
def cayley_transform(A: torch.Tensor) -> torch.Tensor:
    """
    Convert skew-symmetric matrix to orthogonal rotation.
    R = (I + A)(I - A)^{-1}
    
    This is exact — no approximation, no numerical drift.
    Numerically stable for |A| < 1 (guaranteed by spectral norm).
    """
    I = torch.eye(A.shape[-1], device=A.device)
    return torch.linalg.solve(I - A, I + A)
```

#### Key Constraints

| Constraint | Source | Detail |
|---|---|---|
| d_model ≥ 256 | D-2740 | Corrected n=5 replication confirms d=256 reaches 0.925±0.049 on N=8 AR; below 256 stalls around 0.398 |
| No spherical norm | D-2654 | Enabling S^{d-1} norm drops accuracy 47.2pp |
| Cayley mandatory | D-2654 | Identity rotation drops accuracy 43.1pp |
| Scale net is critical | D-2654 | Fixed connection strength drops accuracy 64.5pp |
| Train on target difficulty | L-905 | Don't use curriculum staging; train directly on N=8 |
| Muon optimizer | D-2702 | Maintains 100% at 2000 entities vs AdamW's 86% |
| CI forgetting within target on disjoint domains | D-2741 | Matched-config n=5: disjoint forgetting 5.47%±3.78% (within <=10% target); partial overlap near-zero at 0.90%±0.83% |

---

### 3.2 Associative Memory Module (AMM) — External Memory

#### Purpose

The AMM provides **unbounded associative storage** that compensates for the HSM's native capacity limits. While the HSM maintains O(1) state for sequence processing, the AMM stores explicit key-value associations that can be written to and read from. The combination of HSM + AMM eliminates the N=16 ceiling (D-2710: perfect 1.000 accuracy with learned write gate).

The AMM participates in the **catalysis effect** (D-2637): when the full model is jointly pre-trained on diverse domains, new-domain acquisition improves dramatically. D-2743 closes the causal battery: catalysis cannot be localized to read-key directions, low-rank structure, or an encoder transplant. It is a whole-model training-phase effect, structurally similar to meta-learning. Use full joint diverse pre-training; do not expect shortcuts via transplanted components.

#### How It Works

The AMM is a differentiable key-value memory bank:

- **Slots**: Fixed number of memory slots, each containing a key vector and a value vector.
- **Write path**: New knowledge is written by computing a key from the input, finding the best matching slot (or least-used slot), and updating it. A **learned write gate** (D-2710) determines whether to write — the HSM's geometric context provides the gating signal.
- **Read path**: A query is projected into key space via `read_key_proj`, cosine similarity selects the top-K slots, and values are combined via attention-weighted sum.

**Catalysis**: Diverse pre-training produces a strong transfer effect with smooth logistic scaling across N=0-10 domains (D-2742). N=5 remains a useful minimum setting, but 6-8 diverse domains are preferred when demo budget allows. Low-rank compression of `read_key_proj` remains a useful empirical correlate for routing (D-2699), but D-2743 shows no single weight component is causally sufficient. Write-freeze after pre-training is universally safe (D-2691).

#### Implementation Spec

```python
class AssociativeMemoryModule(nn.Module):
    """
    External key-value memory with learned write gating.
    
    Config:
        n_slots: 256 (demo), 1024+ (production)
        d_key: 128
        d_value: 256 (match d_model of HSM)
        top_k_read: 5
        write_gate: 'learned' (NOT oracle — D-2710 shows equal performance)
    
    Memory state:
        keys: (n_slots, d_key) — initialised random normal, L2 normalised
        values: (n_slots, d_value)
        usage: (n_slots,) — usage counter for LRU eviction
    
    Projections:
        write_key_proj: Linear(d_model, d_key)  # FROZEN after pre-training (D-2691)
        write_value_proj: Linear(d_model, d_value)
        read_key_proj: Linear(d_model, d_key)  # Catalysis correlate lives here
        write_gate_net: Linear(d_model, 1) → Sigmoid  # Learned gate from HSM context
    """
```

**Write operation:**

```python
def write(self, hsm_output: torch.Tensor, input_embedding: torch.Tensor):
    """
    1. Compute write gate from HSM geometric context
    2. If gate > 0.5, compute key and value from input
    3. Find slot: highest cosine similarity OR lowest usage
    4. Write key and value to slot
    5. Increment usage counter
    
    CRITICAL: write_key_proj is FROZEN after diverse pre-training.
    Write-freeze is universally safe (D-2691: delta ≤ 0.005 across
    AMM, GRU, and Transformer architectures).
    """
    gate = self.write_gate_net(hsm_output).sigmoid()
    if gate > 0.5:
        key = F.normalize(self.write_key_proj(input_embedding), dim=-1)
        value = self.write_value_proj(input_embedding)
        # Find best slot (cosine similarity or LRU)
        similarities = torch.matmul(key, self.keys.T)
        slot_idx = similarities.argmax()
        self.keys[slot_idx] = key
        self.values[slot_idx] = value
        self.usage[slot_idx] += 1
```

**Read operation:**

```python
def read(self, query_embedding: torch.Tensor) -> torch.Tensor:
    """
    1. Project query into key space via read_key_proj
    2. Compute cosine similarity with all keys
    3. Top-K selection (K=5)
    4. Softmax-weighted value combination
    5. Return retrieved value
    
    Monitor effective rank of read_key_proj for query-rank routing
    (see Section 3.4).
    """
    query_key = F.normalize(self.read_key_proj(query_embedding), dim=-1)
    similarities = torch.matmul(query_key, self.keys.T)
    top_k_sim, top_k_idx = similarities.topk(self.top_k_read)
    weights = F.softmax(top_k_sim, dim=-1)
    retrieved = (weights.unsqueeze(-1) * self.values[top_k_idx]).sum(dim=-2)
    return retrieved
```

**Catalysis pre-training protocol:**

```python
"""
To activate catalysis (D-2742/D-2743):

1. Prepare at least 5 diverse synthetic domains; prefer 6-8 if demo budget allows:
   - Unique entity vocabulary plus partial-overlap evaluation splits
   - 100+ facts per domain
   - Structured recall format (Q: "What is [entity]'s [relation]?" A: "[value]")
   - Can use real entity names — catalysis is vocabulary-agnostic (D-2704)

2. Train sequentially on all N domains with:
   - Replay ratio 1.0 (D-2692)
   - AdamW sleepopt consolidation between domains (lr=0.01; 1-3 epochs by regime)
   - Mixed replay at 50% chain ratio (D-2696)

3. After pre-training: FREEZE write_key_proj and write_value_proj (D-2691)

4. Verify catalysis activation:
   - Transfer accuracy on held-out domain should follow smooth logistic scaling
   - Effective rank of read_key_proj may decrease (D-2699 correlation),
     but this is a correlate, not a causally sufficient mechanism (D-2743)
"""
```

#### Key Constraints

| Constraint | Source | Detail |
|---|---|---|
| N≥5 diverse pre-training domains | D-2742 | Smooth logistic scaling; N=5 minimum, 6-8 preferred when feasible |
| Write-freeze after pre-training | D-2691 | Safe across all architectures, delta ≤ 0.005 |
| Evaluate disjoint and partial-overlap domains | D-2741/D-2745 | Disjoint stays within target; partial overlap shows near-zero forgetting / positive transfer |
| Learned write gate, not oracle | D-2710 | Equal performance, no supervision needed |
| Structured recall task format | D-2700/D-2704 | Catalysis transfers to recall, not classification |
| Architecture hierarchy: AMM >> TF+Mem >> LSTM | D-2720 | 5-seed bootstrap CIs, all gaps non-overlapping |

---

### 3.3 FactGraph — Composition Engine

#### Purpose

FactGraph handles **multi-hop compositional reasoning** — queries that require traversing chains of relationships between entities. It is depth-invariant through 5 hops (D-2752: 91.27% EM at 5-hop on real-world HotpotQA, N=1000; 91%+ EM across 2-5 hops). The backbone + AMM can do basic composition via mixed replay (D-2696), and mixed replay generalises to 3-hop (D-2725: EM=0.80), but FactGraph still vastly outperforms for deep chains and doesn't suffer the stability-plasticity tradeoff.

In this design, FactGraph's role is **dedicated composition engine**. It stores **relationships between entities**, not raw facts. Raw fact retrieval is handled by AMM.

#### How It Works

FactGraph is a typed-edge knowledge graph with dictionary-based traversal:

- **Nodes**: Entities (people, places, concepts). Each node has an ID and an embedding.
- **Edges**: Typed relationships (capital_of, born_in, member_of). Each edge connects a source node to a target node with a relationship type.
- **Traversal**: Given a multi-hop query, FactGraph decomposes it into single-hop steps and traverses the graph edge by edge. Each hop is a dictionary lookup, not a neural computation — this is why it's depth-invariant. NEXUS-16 supports bidirectional traversal: a hop can follow either an outgoing edge or an incoming edge while preserving direction in the returned path.

#### Implementation Spec

```python
class FactGraph:
    """
    Typed-edge knowledge graph with BM25 prefiltering.
    
    Storage:
        nodes: Dict[str, NodeData]  # entity_id → {embedding, metadata}
        edges: Dict[str, List[Edge]]  # source_id → [(relation, target_id, confidence, timestamp)]
        relation_registry: RelationRegistry  # Lightweight Python registry (not SKOS/RDF/OWL)
    
    Design decisions:
        - Python RelationRegistry over SKOS/RDF/OWL (validated simpler, LLM fallback for novel relations)
        - MonotonicLET timestamps over GlobalClock (total ordering without coordination)
        - Write-through semantics from ingestion layer
        - BM25-top20 prefilter for query-relevant subgraph selection (D-2609)
    """
    
    def add_entity(self, entity_id: str, embedding: torch.Tensor, metadata: dict):
        """Add or update an entity node."""
        self.nodes[entity_id] = NodeData(embedding=embedding, metadata=metadata)
    
    def add_relation(self, source_id: str, relation: str, target_id: str, 
                     confidence: float, timestamp: int):
        """
        Add a typed edge. Uses MonotonicLET timestamp for ordering.
        If edge already exists with same (source, relation, target),
        update only if new timestamp > existing timestamp.
        """
        edge = Edge(relation=relation, target_id=target_id, 
                    confidence=confidence, timestamp=timestamp)
        self.edges.setdefault(source_id, []).append(edge)
    
    def traverse(self, start_entity: str, relation_chain: List[str]) -> Optional[str]:
        """
        Multi-hop traversal. Follow a chain of relations from start entity.
        
        Example:
            traverse("Paris", ["capital_of", "continent_of"])
            → "Paris" --capital_of-→ "France" --continent_of-→ "Europe"
            → returns "Europe"
        
        Returns None if any hop fails (no matching edge).
        Depth-invariant: each hop is O(1) dictionary lookup.
        """
        current = start_entity
        for relation in relation_chain:
            edges = self.edges.get(current, [])
            matching = [e for e in edges if e.relation == relation]
            if not matching:
                return None
            # Take highest-confidence edge if multiple matches
            best = max(matching, key=lambda e: e.confidence)
            current = best.target_id
        return current
```

**BM25 Prefilter:**

```python
class BM25Prefilter:
    """
    Retrieves top-K relevant entities/relations before graph traversal.
    Used when the query doesn't specify exact entity names.
    
    Config:
        top_k: 20 (D-2609: BM25-top20 + K=5 FactGraph maintains +7.6pp advantage)
    
    Implementation:
        Use rank_bm25 library. Index all entity metadata and relation labels.
        On query: retrieve top-20 candidate entities, then traverse from those.
    """
```

**Relation Registry:**

```python
class RelationRegistry:
    """
    Lightweight typed-relation store. NOT SKOS/RDF/OWL — validated as
    unnecessarily complex. Python dict with LLM fallback for novel relations.
    
    Core relations (bootstrapped):
        capital_of, born_in, located_in, member_of, created_by,
        part_of, instance_of, has_property, preceded_by, succeeded_by
    
    Extension mechanism:
        When ingestion encounters an unknown relation, query the extraction
        LLM: "Is '[new_relation]' equivalent to any of [known_relations]?
        If not, provide a canonical name."
        Add to registry if novel.
    """
    
    def __init__(self):
        self.relations: Dict[str, RelationType] = {}
        self.aliases: Dict[str, str] = {}  # Maps aliases to canonical names
    
    def resolve(self, relation_text: str) -> str:
        """Resolve a relation string to its canonical form."""
        if relation_text in self.aliases:
            return self.aliases[relation_text]
        if relation_text in self.relations:
            return relation_text
        # LLM fallback for novel relations
        return self._llm_resolve(relation_text)
```

#### Key Constraints

| Constraint | Source | Detail |
|---|---|---|
| BM25-top20 prefilter | D-2609 | +7.6pp advantage over raw FactGraph |
| Hybrid retrieval for comparison questions | D-2618 | FactGraph K=5 degrades on comparison Qs by -6.67pp; use BM25-top20 raw for those |
| N=1000 entity ceiling for 95%+ accuracy | D-2650 | N=1000×300c hits 94.87%, just below 95% threshold |
| Depth-invariant to 5-hop | D-2752 | 2-hop: 91.66%, 3-hop: 91.93%, 4-hop: 91.57%, 5-hop: 91.27% |

---

### 3.4 Query-Rank Router — Intelligent Query Routing

#### Purpose

Replaces the TrustScore confidence gate from the original CIE design. The router uses the **effective rank of the AMM's read_key_proj** as an empirical routing signal to determine whether a query should be answered by AMM (direct retrieval) or FactGraph (graph traversal).

#### How It Works

D-2699 established a strong correlation between effective rank of `read_key_proj` and catalysis level (Pearson = -0.913). A well-catalysed domain produces low-rank query projections; an uncatalysed or novel domain produces high-rank projections. The router exploits this empirical relationship.

**Important caveat**: D-2711 showed that low-rank structure is correlational, not causally confirmed — rank intervention experiments did not reproduce catalysis, and D-2714 retracted the entropy sharpening story on 5-seed replication. The query-rank signal is treated as a **reliable empirical correlate** for routing purposes, not as a mechanistically grounded signal. If the correlation weakens in production, the fallback is dual-query (query both AMM and FactGraph, take higher-confidence answer).

Additionally, queries that explicitly require multi-hop reasoning (detected by the ingestion parser) are always routed to FactGraph regardless of rank.

#### Implementation Spec

```python
class QueryRankRouter:
    """
    Routes queries to AMM or FactGraph based on query projection rank.
    
    Config:
        rank_threshold: float  # Calibrated during pre-training (see below)
        always_factgraph_patterns: List[str]  # Multi-hop indicators
        fallback_mode: 'dual_query'  # If rank signal unreliable, query both
    
    Calibration:
        After catalysis pre-training, compute effective rank of read_key_proj
        at each N (0..7). The threshold is set at the midpoint of the
        sigmoid transition (typically around N=3-4, D-2637).
    
    CAVEAT: The rank signal is an empirical correlate (D-2699), not a
    causally confirmed mechanism (D-2711, D-2714). Monitor routing
    accuracy and fall back to dual-query if precision drops below 80%.
    """
    
    def __init__(self, amm: AssociativeMemoryModule, factgraph: FactGraph,
                 rank_threshold: float = None, fallback_mode: str = 'dual_query'):
        self.amm = amm
        self.factgraph = factgraph
        self.rank_threshold = rank_threshold
        self.fallback_mode = fallback_mode
        self.bm25 = BM25Prefilter(factgraph)
        self._query_buffer = []
    
    def compute_query_rank(self, query_embedding: torch.Tensor) -> float:
        """
        Compute effective rank of the query in read_key_proj space.
        
        Method:
            1. Project query through read_key_proj
            2. Compute SVD of the projected query matrix (batched over recent queries)
            3. Effective rank = exp(entropy of normalised singular values)
        
        Lower rank = more catalysed = AMM is confident.
        Higher rank = less catalysed = AMM is uncertain.
        """
        projected = self.amm.read_key_proj(query_embedding)
        # Use a sliding window of recent queries for stable rank estimation
        self._query_buffer.append(projected.detach())
        if len(self._query_buffer) > 32:
            self._query_buffer.pop(0)
        
        Q = torch.stack(list(self._query_buffer))
        _, S, _ = torch.linalg.svd(Q, full_matrices=False)
        S_norm = S / S.sum()
        entropy = -(S_norm * S_norm.log()).sum()
        eff_rank = entropy.exp().item()
        return eff_rank
    
    def route(self, query: str, query_embedding: torch.Tensor) -> RetrievalResult:
        """
        Main routing logic.
        
        Priority order:
            1. Multi-hop pattern detected → FactGraph (always)
            2. Comparison question detected → BM25-top20 raw (D-2618)
            3. Low query rank → AMM direct retrieval
            4. High query rank → BM25 + FactGraph traversal
            5. If rank_threshold not calibrated → dual-query fallback
        """
        # Check for explicit multi-hop indicators
        if self._is_multihop(query):
            candidates = self.bm25.retrieve(query, top_k=20)
            return self.factgraph.answer_multihop(query, candidates)
        
        # Check for comparison questions (FactGraph degrades on these)
        if self._is_comparison(query):
            return self.bm25.retrieve_and_answer(query, top_k=20)
        
        # If threshold not calibrated, use dual-query
        if self.rank_threshold is None:
            return self._dual_query(query, query_embedding)
        
        # Query-rank routing
        rank = self.compute_query_rank(query_embedding)
        
        if rank < self.rank_threshold:
            # Low rank: AMM is confident, use direct retrieval
            result = self.amm.read(query_embedding)
            return RetrievalResult(source='amm', answer=result, confidence=rank)
        else:
            # High rank: route to FactGraph
            candidates = self.bm25.retrieve(query, top_k=20)
            return self.factgraph.answer(query, candidates)
    
    def _dual_query(self, query: str, query_embedding: torch.Tensor) -> RetrievalResult:
        """
        Fallback: query both AMM and FactGraph, return higher confidence.
        Used when rank threshold is uncalibrated or unreliable.
        """
        amm_result = self.amm.read(query_embedding)
        fg_candidates = self.bm25.retrieve(query, top_k=20)
        fg_result = self.factgraph.answer(query, fg_candidates)
        # Return whichever has higher confidence
        if amm_result.confidence > fg_result.confidence:
            return amm_result
        return fg_result
    
    def _is_multihop(self, query: str) -> bool:
        """Detect multi-hop queries. Examples:
        - 'What continent is the capital of France in?'
        - 'Who founded the company that employs X?'
        Heuristic: presence of nested entity references or relation chains.
        For demo: keyword matching. For production: LLM classification.
        """
        multihop_indicators = [
            "'s", "of the", "that", "which", "where the", "who the"
        ]
        return any(ind in query.lower() for ind in multihop_indicators)
    
    def _is_comparison(self, query: str) -> bool:
        """Detect comparison questions where FactGraph K=5 degrades (D-2618)."""
        comparison_indicators = [
            "compare", "difference between", "vs", "versus",
            "more than", "less than", "better", "worse"
        ]
        return any(ind in query.lower() for ind in comparison_indicators)
```

---

### 3.5 Ingestion Layer (Layer 1) — Two-Pass Extraction

#### Purpose

Extracts structured knowledge from raw text using a **two-pass LLM extraction pipeline** powered by Gemini 2.5 Flash Lite. The two-pass approach maximises fact capture by first extracting explicit facts, then finding missed, implied, and derived facts in a second pass. All facts are format-diversified before being written to both AMM and FactGraph.

#### Why Two Passes

A single extraction pass inevitably misses facts, particularly:

- **Implied facts**: "Marie Curie won the Nobel Prize in Physics in 1903" implies she was a physicist, she was alive in 1903, and the Nobel Prize in Physics existed by 1903.
- **Derived facts**: If Pass 1 extracts "Paris is the capital of France" and "France is in Europe", Pass 2 can derive "Paris is in Europe" — creating the compositional chains that feed the sleep engine's mixed replay.
- **Missed explicit facts**: LLMs often skip facts on first pass due to context window saturation or attention distribution. A second pass with the first pass's output as context catches these.

The derived facts are particularly valuable because they pre-compute the compositional chains that would otherwise only emerge during sleep consolidation, giving the system a head start on multi-hop reasoning.

#### Implementation Spec

```python
class IngestionLayer:
    """
    Two-pass Gemini 2.5 Flash Lite extraction with format diversification
    and write-through to both storage backends.
    
    Config:
        extraction_model: 'gemini-2.5-flash-lite' (API endpoint)
        format_variants: 4 (Q&A, declarative, fill-blank, reversed)
        write_through: True (simultaneous AMM + FactGraph writes)
        passes: 2
    """
    
    def ingest(self, raw_text: str) -> List[ExtractedFact]:
        """
        Full two-pass extraction pipeline:
        
        1. Pass 1: Extract and count explicit facts
        2. Pass 2: Find missed, implied, and derived facts
        3. Deduplicate combined fact set
        4. Format-diversify all facts
        5. Write entities and relations to FactGraph
        6. Write fact embeddings to AMM
        7. Return all facts for sleep buffer
        """
        # Pass 1: Explicit extraction with counting
        pass1_facts, fact_count = self._pass1_extract(raw_text)
        
        # Pass 2: Missed + implied + derived facts
        pass2_facts = self._pass2_enrich(raw_text, pass1_facts, fact_count)
        
        # Combine and deduplicate
        all_facts = self._deduplicate(pass1_facts + pass2_facts)
        
        # Format diversification (combats D-2695)
        diversified = []
        for fact in all_facts:
            variants = self._diversify_format(fact)
            diversified.extend(variants)
        
        # Write to FactGraph (relations)
        for fact in all_facts:
            self.factgraph.add_entity(fact.subject, fact.subject_embedding, {})
            self.factgraph.add_entity(fact.object, fact.object_embedding, {})
            self.factgraph.add_relation(
                source_id=fact.subject,
                relation=self.relation_registry.resolve(fact.predicate),
                target_id=fact.object,
                confidence=fact.extraction_confidence,
                timestamp=self.clock.next()
            )
        
        # Write to AMM (fact embeddings via HSM)
        for fact in all_facts:
            fact_embedding = self.hsm.encode(fact.to_text())
            self.amm.write(self.hsm.state, fact_embedding)
        
        return diversified  # Returned for sleep buffer inclusion
    
    def _pass1_extract(self, text: str) -> Tuple[List[Fact], int]:
        """
        PASS 1: Extract and count explicit facts.
        
        Uses Gemini 2.5 Flash Lite. The model is asked to:
        1. Read the entire text
        2. Count the total number of extractable facts
        3. Extract each fact as a structured triple
        
        The count serves as a completeness check — Pass 2 uses it to
        estimate how many facts were likely missed.
        
        Returns:
            (list_of_facts, estimated_total_fact_count)
        """
        response = self.llm.generate(
            model="gemini-2.5-flash-lite",
            messages=[{
                "role": "user",
                "content": PASS1_PROMPT.format(text=text)
            }]
        )
        result = parse_pass1_response(response)
        return result.facts, result.estimated_count
    
    def _pass2_enrich(self, raw_text: str, pass1_facts: List[Fact], 
                       fact_count: int) -> List[Fact]:
        """
        PASS 2: Find missed, implied, and derived facts.
        
        Uses Gemini 2.5 Flash Lite with Pass 1 output as context.
        The model is asked to:
        
        1. MISSED FACTS: Re-read the original text and identify any 
           explicit facts that Pass 1 failed to extract. Use the 
           estimated count from Pass 1 as a guide — if Pass 1 estimated
           20 facts but only extracted 15, look for the missing 5.
        
        2. IMPLIED FACTS: Identify facts that are strongly implied but
           not explicitly stated. Each implied fact must cite which 
           Pass 1 fact(s) it derives from.
           Examples:
             - "She won the Nobel Prize in 1903" → implied: was alive in 1903
             - "CEO of Acme Corp" → implied: works at Acme Corp
             - "Born in Paris" → implied: has French nationality (lower confidence)
        
        3. DERIVED FACTS: Combine two or more Pass 1 facts to create
           new composite facts. These are particularly valuable as they
           pre-compute compositional chains for the sleep engine.
           Examples:
             - "Paris is capital of France" + "France is in Europe"
               → derived: "Paris is in Europe" (2-hop chain)
             - "Alice works at Acme" + "Acme is in London"
               → derived: "Alice works in London" (2-hop chain)
        
        Each fact is tagged with its source type (missed/implied/derived)
        and a confidence score:
            - Missed: 0.9 (high — it was in the text)
            - Implied: 0.6-0.8 (depends on strength of implication)
            - Derived: 0.7-0.9 (depends on confidence of source facts)
        """
        pass1_json = json.dumps([f.to_dict() for f in pass1_facts], indent=2)
        
        response = self.llm.generate(
            model="gemini-2.5-flash-lite",
            messages=[{
                "role": "user",
                "content": PASS2_PROMPT.format(
                    text=raw_text,
                    pass1_facts=pass1_json,
                    pass1_count=len(pass1_facts),
                    estimated_total=fact_count
                )
            }]
        )
        return parse_pass2_response(response)
    
    def _deduplicate(self, facts: List[Fact]) -> List[Fact]:
        """
        Remove duplicate facts from combined pass1 + pass2 output.
        
        Deduplication strategy:
            - Exact match on (subject, predicate, object) → keep higher confidence
            - Fuzzy match on subject/object synonyms via RelationRegistry aliases
            - Derived facts that duplicate explicit facts are dropped
              (the explicit version is more reliable)
        """
        seen = {}
        deduplicated = []
        for fact in facts:
            key = (fact.subject.lower(), fact.predicate.lower(), fact.object.lower())
            if key not in seen or fact.extraction_confidence > seen[key].extraction_confidence:
                seen[key] = fact
        return list(seen.values())
    
    def _diversify_format(self, fact: Fact) -> List[FormattedFact]:
        """
        Generate multiple format variants for each fact.
        Combats format specificity (D-2695: robustness gap 0.911).
        
        Example for fact (Paris, capital_of, France):
            QA:         "Q: What is the capital of France? A: Paris"
            Declarative: "Paris is the capital of France."
            Fill-blank:  "The capital of France is ___. Answer: Paris"
            Reversed:    "Q: Paris is the capital of which country? A: France"
        
        NOTE: Format diversification is UNTESTED in the lab. D-2695 
        identified the problem; this is the proposed solution but has
        not been experimentally validated. Monitor robustness gap during
        demo evaluation.
        """
        return [
            FormattedFact(fact, format='qa', 
                text=f"Q: What is the {fact.predicate} of {fact.subject}? A: {fact.object}"),
            FormattedFact(fact, format='declarative',
                text=f"{fact.object} is the {fact.predicate} of {fact.subject}."),
            FormattedFact(fact, format='fill_blank',
                text=f"The {fact.predicate} of {fact.subject} is ___. Answer: {fact.object}"),
            FormattedFact(fact, format='reversed',
                text=f"Q: {fact.object} is the {fact.predicate} of which entity? A: {fact.subject}"),
        ]
```

**Prompt Templates:**

```python
PASS1_PROMPT = """You are a knowledge extraction system. Read the following text carefully and extract ALL factual claims.

TEXT:
{text}

INSTRUCTIONS:
1. First, estimate the total number of discrete facts in this text.
2. Then extract every fact as a structured triple.

For each fact provide:
- subject: the entity the fact is about
- predicate: the relationship or property
- object: the value, target entity, or attribute
- confidence: 0.0 to 1.0 (how certain you are this fact is stated in the text)

Return your response as JSON in this exact format:
{{
    "estimated_fact_count": <integer>,
    "facts": [
        {{
            "subject": "...",
            "predicate": "...",
            "object": "...",
            "confidence": 0.95
        }}
    ]
}}

Be exhaustive. Extract every fact you can find, including dates, quantities, locations, relationships, properties, and memberships. Do not summarise — extract individual atomic facts."""


PASS2_PROMPT = """You are a knowledge enrichment system. You have already extracted {pass1_count} facts from a text (estimated total: {estimated_total}).

ORIGINAL TEXT:
{text}

PREVIOUSLY EXTRACTED FACTS (Pass 1):
{pass1_facts}

YOUR TASK — find three types of additional facts:

## 1. MISSED FACTS
Re-read the original text. Identify any explicit facts that Pass 1 failed to extract.
{{"type": "missed", "subject": "...", "predicate": "...", "object": "...", "confidence": 0.9, "source": "explicit in text"}}

## 2. IMPLIED FACTS  
Identify facts strongly implied but not explicitly stated. Each must cite which Pass 1 fact(s) it derives from.
{{"type": "implied", "subject": "...", "predicate": "...", "object": "...", "confidence": 0.6-0.8, "source": "implied by fact #N"}}

## 3. DERIVED FACTS
Combine two or more Pass 1 facts to create composite facts. These represent multi-hop reasoning chains.
{{"type": "derived", "subject": "...", "predicate": "...", "object": "...", "confidence": 0.7-0.9, "source": "derived from facts #N and #M", "chain": ["fact_N_predicate", "fact_M_predicate"]}}

Return as JSON array. Be thorough but avoid speculation — implied facts should be strongly supported, derived facts must follow logically from the source facts.

{{"enriched_facts": [...]}}"""
```

#### Two-Pass Extraction Metrics

Track the following to evaluate extraction quality:

| Metric | Target | Purpose |
|---|---|---|
| Pass 1 recall | ≥80% of estimated count | Are we extracting most explicit facts? |
| Pass 2 missed recovery | ≥50% of Pass 1 misses | Is Pass 2 finding what Pass 1 missed? |
| Pass 2 implied precision | ≥70% valid on manual check | Are implied facts actually implied? |
| Pass 2 derived validity | ≥90% logically correct | Are derived chains sound? |
| Deduplication rate | <15% duplicates | Is dedup working without losing unique facts? |
| Total enrichment factor | 1.5-2.5× Pass 1 count | Overall fact yield improvement from two passes |

---

### 3.6 Sleep Engine (Layer 4)

#### Purpose

The sleep engine consolidates knowledge acquired during CI cycles, preventing catastrophic forgetting and enabling compositional reasoning. It operates in two distinct phases — acquisition and consolidation — with different protocols validated for each.

#### How It Works

**Acquisition Phase**: When new facts are being learned for the first time. Uses Muon optimizer with UDCS (Uncertainty-Driven Convergence Stopping) for early stopping. Replay ratio of 1.0 (equal parts new material and old material).

**Consolidation Phase**: Periodic sleep cycles that strengthen existing knowledge and build compositional connections. Fixed frequency of 1 per CI cycle. AdamW sleepopt is the safe default consolidation optimizer: D-2738 validates AdamW+1ep at n_dom=8 with 2.907× compression, 100% accuracy, and zero forgetting; D-2739 validates AdamW+3ep at n_dom=3 and shows Muon+3ep fails in that regime. L-920 makes AdamW sleep LR=0.01 mandatory. Mixed replay at 50% chain fraction breaks the composition wall (D-2696/L-909) and generalises to 3-hop depth (D-2725: EM=0.80). Sqrt-scaled adaptive buffers are now validated to eliminate retention drift entirely (D-2724: perfect retention AND composition over 20 CI cycles).

#### Sleep Budget Rules (Regime-Dependent)

The sleep floor varies by domain count — this is a key finding from the efficiency-scaling track:

| Domains | Sleep Floor (ep/event) | Replay Min | Source |
|---|---|---|---|
| ≤3 | 3 | 4 | D-2739, L-920 |
| 4-7 | 1-3 | 4 | D-2726, D-2717 |
| ≥8 | 1 | 64 | D-2738, D-2717, L-920 |

The pattern: **more domains → less sleep needed per event, but more replay needed**. Replay and sleep are substitutable (D-2726). The phase transition at exactly n_domains=8 is structural, not conflict-driven (D-2722: holds across all conflict rates 10-30%).

#### Implementation Spec

```python
class SleepEngine:
    """
    Two-phase sleep with adaptive buffers and mixed replay.
    
    Config:
        acquisition_optimizer: 'muon'  # D-2702
        acquisition_replay_ratio: 1.0  # D-2692 — flat scaling law
        acquisition_early_stop: 'udcs'  # Validated for acquisition ONLY (L-913)
        consolidation_frequency: 1  # Every CI cycle (D-2701)
        consolidation_optimizer: 'adamw_sleepopt'  # D-2738/D-2739 safe default
        consolidation_adamw_lr: 0.01  # Mandatory for AdamW sleep (L-920)
        consolidation_epochs: 1-3  # D-2738/D-2739: regime-dependent floor
        chain_ratio: 0.50  # D-2696: phase transition at 0.25, optimal at 0.50
        buffer_strategy: 'sqrt_adaptive'  # D-2724: validated, eliminates drift
    """
    
    def __init__(self, hsm, amm, factgraph):
        self.hsm = hsm
        self.amm = amm
        self.factgraph = factgraph
        self.fact_buffer = SqrtAdaptiveBuffer()  # All acquired facts
        self.chain_buffer = SqrtAdaptiveBuffer()  # Compositional chains
    
    def run_acquisition(self, new_facts: List[FormattedFact]):
        """
        Phase 1: Learn new facts with replay protection.
        
        Protocol:
            1. Add new facts to training batch
            2. Sample replay facts from buffer at ratio 1.0 (D-2692)
            3. Train HSM + AMM with Muon optimizer
            4. UDCS early stopping: monitor convergence, stop when
               accuracy plateaus (validated for acquisition only, L-913)
            5. Add new facts to fact buffer
        
        WARNING: Do NOT apply UDCS to consolidation phase (L-913:
        patience criterion adds epochs instead of saving them when
        buffer is large).
        """
        replay_facts = self.fact_buffer.sample(n=len(new_facts))  # 1:1 ratio
        training_batch = new_facts + replay_facts
        
        optimizer = Muon(self.hsm.parameters(), lr=3e-4)
        udcs = UDCSMonitor(patience=5, threshold=0.95)
        
        for epoch in range(max_epochs):
            loss = self._train_step(training_batch)
            if udcs.should_stop(loss):
                break
        
        self.fact_buffer.add(new_facts)
        self._generate_chains(new_facts)  # Build compositional chains for consolidation
    
    def run_consolidation(self):
        """
        Phase 2: Periodic sleep consolidation with mixed replay.
        
        Protocol:
            1. Sample facts from sqrt-adaptive buffer
            2. Sample compositional chains at 50% ratio (D-2696)
            3. Train for 1-3 epochs (regime-dependent, D-2721/D-2726)
            4. Do NOT use UDCS (L-913)
        
        The 50% chain ratio is critical:
            - Below 25%: composition wall (D-2696)
            - 25-50%: composition works, retention preserved
            - Above 75%: retention cliff (L-912)
        
        Mixed replay generalises to 3-hop (D-2725: EM=0.80 vs 0.013 baseline).
        
        Mixed replay dominates catalysis for composition (D-2715):
            - Catalysis adds zero value when mixed replay is active
            - Mixed replay completely arrests catalytic decay
        """
        n_domains = self.fact_buffer.n_domains()
        sleep_epochs = self._compute_sleep_epochs(n_domains)
        
        n_samples = self.fact_buffer.adaptive_size()
        fact_samples = self.fact_buffer.sample(n=n_samples // 2)
        chain_samples = self.chain_buffer.sample(n=n_samples // 2)  # 50% chain ratio
        
        consolidation_batch = fact_samples + chain_samples
        
        optimizer = AdamW(self.hsm.parameters(), lr=0.01)  # L-920: required AdamW sleep LR
        
        for epoch in range(sleep_epochs):  # Regime-dependent, no early stopping
            self._train_step(consolidation_batch)
    
    def _compute_sleep_epochs(self, n_domains: int) -> int:
        """
        Regime-dependent sleep budget (D-2738, D-2739).
        
        ≤3 domains: 3 epochs/event with AdamW sleepopt (D-2739)
        4-7 domains: 2 epochs/event (interpolation)
        ≥8 domains: 1 epoch/event with AdamW sleepopt and replay_min=64 (D-2738)
        """
        if n_domains <= 3:
            return 3
        elif n_domains <= 7:
            return 2
        else:
            return 1
    
    def _generate_chains(self, new_facts: List[FormattedFact]):
        """
        Generate compositional chain examples for mixed replay.
        
        For each new fact (A, R1, B), find existing facts (B, R2, C)
        in FactGraph and create 2-hop and 3-hop chains.
        
        2-hop: "A --R1--> B --R2--> C"
        3-hop: "A --R1--> B --R2--> C --R3--> D" (if available)
        
        Format as training examples:
            2-hop: "Q: What is the [R2] of the [R1] of [A]? A: [C]"
            3-hop: "Q: What is the [R3] of the [R2] of the [R1] of [A]? A: [D]"
        
        These chains are what break the composition wall (L-909).
        3-hop chains validated by D-2725 (EM=0.80 vs 0.013 baseline).
        """
        for fact in new_facts:
            # 2-hop chains
            outgoing = self.factgraph.edges.get(fact.object, [])
            for edge in outgoing:
                chain_2hop = ChainExample(
                    start=fact.subject,
                    hops=[(fact.predicate, fact.object), (edge.relation, edge.target_id)],
                    answer=edge.target_id,
                    depth=2
                )
                self.chain_buffer.add(chain_2hop)
                
                # 3-hop chains (extend from 2-hop endpoint)
                outgoing_3 = self.factgraph.edges.get(edge.target_id, [])
                for edge_3 in outgoing_3:
                    chain_3hop = ChainExample(
                        start=fact.subject,
                        hops=[
                            (fact.predicate, fact.object),
                            (edge.relation, edge.target_id),
                            (edge_3.relation, edge_3.target_id)
                        ],
                        answer=edge_3.target_id,
                        depth=3
                    )
                    self.chain_buffer.add(chain_3hop)


class SqrtAdaptiveBuffer:
    """
    Sqrt-scaled adaptive buffer — VALIDATED by D-2724.
    
    D-2724 tested three strategies over 20 CI cycles (3 seeds, 400 entities):
        - Fixed buffer: retention drifts to 0.792 (L-915)
        - Linear scaling: works but wasteful
        - Sqrt scaling: perfect retention AND composition, most efficient
    
    Strategy:
        - Maintain ALL facts ever seen (cumulative — D-2616: mandatory)
        - Sampling returns proportional coverage across domains
        - Buffer size for consolidation: base_size * sqrt(n_domains)
        - Replay minimum: 4 for ≤7 domains, 64 for ≥8 domains (D-2717)
    """
    
    def __init__(self, base_size: int = 64):
        self.items = []
        self.domain_index = defaultdict(list)
        self.base_size = base_size
    
    def n_domains(self) -> int:
        return len(self.domain_index)
    
    def adaptive_size(self) -> int:
        n = self.n_domains()
        base = int(self.base_size * max(1, n ** 0.5))
        # Enforce minimum replay per D-2717 phase transition
        min_replay = 64 if n >= 8 else 4
        return max(base, min_replay)
    
    def add(self, items, domain: str = 'default'):
        """Add items to buffer, indexed by domain."""
        if not isinstance(items, list):
            items = [items]
        self.items.extend(items)
        self.domain_index[domain].extend(items)
    
    def sample(self, n: int) -> list:
        """Stratified sampling: equal representation per domain."""
        if not self.items:
            return []
        domains = list(self.domain_index.keys())
        per_domain = max(1, n // len(domains))
        samples = []
        for domain in domains:
            domain_items = self.domain_index[domain]
            k = min(per_domain, len(domain_items))
            samples.extend(random.sample(domain_items, k))
        return samples[:n]
```

#### Key Constraints

| Constraint | Source | Detail |
|---|---|---|
| Replay ratio 1.0 during acquisition | D-2692 | Below 0.75 is inconsistent |
| UDCS for acquisition ONLY | L-913 | Adds epochs on consolidation |
| AdamW sleepopt default | D-2738, D-2739, L-920 | Use lr=0.01; 1ep validated at ≥8 domains, 3ep validated at ≤3 domains |
| 1-3 epochs for consolidation (regime-dependent) | D-2738, D-2739 | Floor is 3ep at ≤3 domains, 1ep at ≥8 domains |
| 50% chain ratio in mixed replay | D-2696 | Below 25% = composition wall, above 75% = retention cliff |
| Mixed replay dominates catalysis for composition | D-2715 | Catalysis adds zero value when mixed replay is active |
| Cumulative buffer, never discard | D-2616 | Fixed-N random replay catastrophically fails |
| Sqrt-adaptive buffer sizing | D-2724 | Validated: perfect retention + composition over 20 cycles |
| Replay phase transition at n_dom=8 | D-2717 | Structural, not conflict-driven (D-2722); min_replay jumps to 64 |
| Muon acquisition optimizer | D-2702 | 100% accuracy at 2000 entities vs AdamW's 86%; consolidation Muon is opt-in experimental |
| Answer-only supervision | L-896 | Full-sequence loss causes EM=0 despite decreasing loss |
| Human-readable entity names | L-897 | Sequential numeric names cause digit-echo failure |
| Use apply_chat_template for instruct models | L-901 | Plain-text Q:A format fails despite loss=0 |
| Full-stack efficiency: 1.63× compute reduction | D-2718 | Scale-invariant at N=200-500 entities |

---

## 4. Integration Architecture

### 4.1 CI Cycle Flow

A single CI cycle (learning one batch of new knowledge) proceeds as follows:

```
1. RAW TEXT arrives (e.g., Wikipedia article, news feed, user input)
        │
        ▼
2. INGESTION (Layer 1)
   ├── Pass 1: Gemini 2.5 Flash Lite counts + extracts explicit facts
   ├── Pass 2: Gemini 2.5 Flash Lite finds missed, implied + derived facts
   ├── Deduplication across both passes
   ├── Format diversification: each fact → 4 format variants
   ├── Write to FactGraph: entities + typed relations
   └── Write to AMM: fact embeddings via HSM encode
        │
        ▼
3. ACQUISITION SLEEP (Layer 4, Phase 1)
   ├── New facts + replay buffer (1:1 ratio)
   ├── Muon optimizer + UDCS early stopping
   └── Update fact buffer + generate 2-hop and 3-hop chains
        │
        ▼
4. CONSOLIDATION SLEEP (Layer 4, Phase 2)
   ├── 50% facts + 50% chains from sqrt-adaptive buffer
   ├── 1-3 epochs (regime-dependent), no early stopping
   └── Compositional reasoning capability refreshed
        │
        ▼
5. READY FOR QUERIES
   ├── Query arrives → embed via HSM
   ├── Router checks: multi-hop? comparison? query rank?
   ├── Route to AMM (direct) or BM25+FactGraph (traversal)
   └── Return answer + source attribution
        │
        ▼
6. REPEAT from step 1 with next batch
```

### 4.2 Data Flow Diagram

```
                    ┌──────────────┐
                    │   Raw Text   │
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │  PASS 1      │ ◄── Gemini 2.5 Flash Lite
                    │  Count +     │     (extract explicit facts)
                    │  Extract     │
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │  PASS 2      │ ◄── Gemini 2.5 Flash Lite
                    │  Missed +    │     (with Pass 1 context)
                    │  Implied +   │
                    │  Derived     │
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │  Dedup +     │
                    │  Format      │ → 4 variants per fact
                    │  Diversify   │
                    └──────┬───────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
       ┌──────▼──────┐ ┌──▼───┐ ┌──────▼──────┐
       │  FactGraph  │ │ HSM  │ │    AMM      │
       │  (edges)    │ │(enc) │ │  (k-v slots)│
       └─────────────┘ └──┬───┘ └─────────────┘
                          │
                   ┌──────▼───────┐
                   │ Sleep Engine │
                   │ (acq + cons) │
                   └──────┬───────┘
                          │
                   ┌──────▼───────┐
                   │    Query     │ ◄── User/System query
                   │    Router    │
                   └──────┬───────┘
                          │
              ┌───────────┼───────────┐
              │                       │
       ┌──────▼──────┐        ┌──────▼──────┐
       │ AMM Direct  │        │ BM25 + FG   │
       │ Retrieval   │        │ Traversal   │
       └──────┬──────┘        └──────┬──────┘
              │                       │
              └───────────┬───────────┘
                          │
                   ┌──────▼───────┐
                   │    Answer    │
                   └──────────────┘
```

### 4.3 Module Dependencies

```python
hsm = HolonomicSequenceModel(d_model=256, n_layers=2)
amm = AssociativeMemoryModule(n_slots=256, d_key=128, d_value=256)
factgraph = FactGraph()
router = QueryRankRouter(amm=amm, factgraph=factgraph, fallback_mode='dual_query')
sleep = SleepEngine(hsm=hsm, amm=amm, factgraph=factgraph)
ingestion = IngestionLayer(hsm=hsm, amm=amm, factgraph=factgraph,
                           model="gemini-2.5-flash-lite")

# Initialisation order:
# 1. HSM (standalone, no dependencies)
# 2. AMM (needs HSM d_value to match d_model)
# 3. FactGraph (standalone)
# 4. Router (needs AMM + FactGraph)
# 5. Sleep (needs HSM + AMM + FactGraph)
# 6. Ingestion (needs all components + Gemini API key)
```

---

## 5. Demo Implementation Plan

### 5.1 Phase 1: Core Components (Week 1-2)

Build and unit-test each component independently:

1. **HSM**: Implement holonomic backbone at d=256. Validate on synthetic associative recall (N=8). Target: mean around 0.925 with acceptable lower bound ≥0.88 (matching corrected n=5 D-2740).

2. **AMM**: Implement key-value memory with learned write gate. Integrate with HSM. Validate N=16 recall. Target: 100% accuracy (matching D-2710).

3. **FactGraph**: Implement typed-edge graph with BM25 prefilter. Validate 2-hop and 3-hop traversal on synthetic KB. Target: ≥90% EM.

4. **Sleep Engine**: Implement two-phase sleep with mixed replay and sqrt-adaptive buffer. Default consolidation to AdamW sleepopt with lr=0.01. Validate disjoint-domain forgetting within ≤10% over 5 CI cycles and near-zero forgetting under partial overlap (D-2741).

### 5.2 Phase 2: Integration (Week 3)

1. **Ingestion Pipeline**: Connect Gemini 2.5 Flash Lite two-pass extraction to FactGraph + AMM writes. Implement format diversification. Measure extraction enrichment factor (target: 1.5-2.5×).

2. **Query Router**: Implement rank-based routing with dual-query fallback. Calibrate threshold on held-out queries after catalysis pre-training.

3. **End-to-End CI Loop**: Wire all components into a single CI cycle. Run 10 cycles on Wikipedia country facts (start with 20 countries, 5 facts each = 100 explicit facts, target ~200 total after two-pass enrichment).

### 5.3 Phase 3: Validation (Week 4)

1. **Forgetting test**: Verify forgetting stays within the ≤10% disjoint-domain target across all 10 cycles, and separately measure partial-overlap transfer.

2. **Composition test**: Generate 2-hop and 3-hop questions. Measure EM accuracy. Target: ≥85% for 2-hop, ≥80% for 3-hop (matching D-2725).

3. **Extraction quality test**: Manual review of Pass 2 implied/derived facts. Measure precision and enrichment factor.

4. **Scaling test**: Increase to 50 countries (250+ facts). Verify sleep protocol scales.

5. **Format robustness test**: Query in formats not seen during training. Measure robustness gap. Baseline from D-2695 is 0.911 — target: < 0.3.

---

## 6. Known Risks and Untested Assumptions

| Risk | Severity | Detail | Mitigation |
|---|---|---|---|
| Format diversification untested | HIGH | D-2695 identified the problem; format-diverse training is proposed but not lab-validated | Monitor robustness gap during demo; if still >0.5, need lab experiments |
| Two-pass extraction quality | HIGH | Gemini 2.5 Flash Lite's ability to find implied/derived facts is untested; may hallucinate | Manual review of Pass 2 output; confidence thresholds; precision monitoring |
| Replay scaling at >8 domains | HIGH | D-2717 showed sharp phase transition at exactly n_dom=8; behaviour at 20+ unknown | Start with 10 domains max in demo; add scaling experiments |
| Query-rank routing reliability | MEDIUM | Rank signal is correlational not causal (D-2711, D-2714); may not generalise | Dual-query fallback implemented; monitor routing precision |
| HSM + AMM training stability | MEDIUM | D-2710 validated at inference; joint training dynamics unexplored at scale | Monitor loss curves carefully; revert to separate pre-training if unstable |
| Catalysis mechanism holistic | MEDIUM | D-2743 shows catalysis cannot be localized to any single weight component | Run full joint diverse pre-training; do not use weight-transplant shortcuts |
| Muon optimizer availability | LOW | May need custom implementation; not in standard PyTorch | Use Muon for acquisition/large-scale training; use AdamW sleepopt for consolidation defaults |
| FactGraph comparison question degradation | LOW | D-2618: -6.67pp on comparison Qs | Router explicitly detects comparison Qs and routes to BM25-raw |

---

## 7. Configuration Reference

### 7.1 Model Hyperparameters

```yaml
hsm:
  d_model: 256
  n_layers: 2
  scale_net_hidden: 128
  scale_net_depth: 2
  use_cayley: true
  use_norm: false
  use_gain_gate: false
  dropout: 0.1

amm:
  n_slots: 256
  d_key: 128
  d_value: 256  # Must match hsm.d_model
  top_k_read: 5
  write_gate: learned

factgraph:
  bm25_top_k: 20
  max_hops: 5
  min_confidence: 0.5

router:
  rank_threshold: null  # Auto-calibrated after pre-training
  query_buffer_size: 32
  multihop_detection: heuristic  # 'heuristic' for demo, 'llm' for production
  fallback_mode: dual_query  # Used when rank threshold uncalibrated

sleep:
  acquisition:
    optimizer: muon
    lr: 3e-4
    replay_ratio: 1.0
    early_stopping: udcs
    udcs_patience: 5
    udcs_threshold: 0.95
  consolidation:
    optimizer: adamw_sleepopt
    adamw_lr: 0.01  # Mandatory for AdamW sleep (L-920)
    muon_lr: 3e-4  # Opt-in experimental consolidation branch
    epochs: regime_dependent  # 3 at ≤3 domains, 2 at 4-7, 1 at ≥8
    chain_ratio: 0.50
    buffer_strategy: sqrt_adaptive  # Validated by D-2724
    buffer_base_size: 64
    replay_min_doms_lte7: 4  # D-2717
    replay_min_doms_gte8: 64  # D-2717

ingestion:
  extraction_model: gemini-2.5-flash-lite
  extraction_passes: 2
  format_variants: 4
  google_api_key: null  # Optional private local override; prefer env var
  google_api_key_env: GOOGLE_API_KEY
  write_through: true
  pass2_confidence_thresholds:
    missed: 0.9
    implied_min: 0.6
    implied_max: 0.8
    derived_min: 0.7
    derived_max: 0.9

catalysis_pretraining:
  n_diverse_domains: 5  # Minimum useful setting; prefer 6-8 if budget allows (D-2742)
  entities_per_domain: 100
  facts_per_domain: 200
  domain_key_separation: mixed_eval  # Evaluate disjoint and partial-overlap regimes (D-2741/D-2745)
  freeze_write_proj_after: true  # D-2691
```

### 7.2 Validated Parameter Boundaries

These values have been experimentally validated. Do not change without re-running the relevant experiments.

```yaml
# HARD CONSTRAINTS — changing these will break the system
hsm.d_model: ">= 256"           # D-2740: corrected n=5 phase transition
hsm.use_norm: "false"            # D-2654: 47.2pp drop if true
hsm.use_cayley: "true"           # D-2654: 43.1pp drop if false
sleep.chain_ratio: "0.25 - 0.75" # D-2696/L-912: outside range = wall or cliff
sleep.acquisition.replay_ratio: ">= 0.75"  # D-2692: below = inconsistent
catalysis.n_domains: ">= 5"     # D-2742: smooth logistic scaling; 5 minimum, 6-8 preferred
domain_keys: "evaluate disjoint + partial overlap"  # D-2741/D-2745

# SOFT CONSTRAINTS — can be tuned but defaults are validated optimal
sleep.consolidation.optimizer: "adamw_sleepopt"  # D-2738/D-2739/L-920
sleep.consolidation.adamw_lr: "0.01"  # L-920: required for AdamW sleep convergence
sleep.consolidation.epochs: "1-3"  # D-2738/D-2739: regime-dependent floor
amm.top_k_read: 5               # D-2609: validated in hybrid retrieval
factgraph.bm25_top_k: 20        # D-2609: +7.6pp advantage
sleep.replay_min.doms_lte7: 4   # D-2717: sufficient for ≤7 domains
sleep.replay_min.doms_gte8: 64  # D-2717: phase transition, structural (D-2722)
```

---

## 8. Lab Finding Cross-Reference Index

Every design decision in this document is traceable to a specific lab finding. This index maps components to their evidence base.

### HSM Backbone
- D-2740: Corrected n=5 phase transition at d=128→256 (d=256 mean 0.925±0.049)
- D-2654: Component ablation (Cayley critical, scale_net critical, gain gate dispensable)
- D-2655: N=16 ceiling (solved by AMM integration)
- D-2660: Forgetting is domain-structural, not architectural
- D-2741: Matched-config n=5 CI forgetting validation (disjoint 5.47%±3.78%, partial 0.90%±0.83%)
- D-2744: Transformer comparison confirms HSM accuracy gap but strong parameter/memory efficiency trade-off
- D-2745: n=5 overlap sweep confirms HSM-specific monotonic positive transfer with key overlap
- L-904: Ablations only valid above task-solving threshold
- L-905: Direct training beats curriculum at sufficient capacity
- L-917: Task config must match between replication experiments

### AMM Memory
- D-2742: Dense N sweep confirms smooth logistic catalysis scaling across N=0-10
- D-2743: Catalysis is whole-model joint-pretraining dynamics; no single component transplant is sufficient
- D-2637: Original catalysis scaling law
- D-2691: Write-freeze universally safe (delta ≤ 0.005)
- D-2699: Low-rank query structure correlates with catalysis (Pearson = -0.913) — NOTE: correlational, not causal (D-2711)
- D-2700: Catalysis fails on classification (boundary: structured recall only)
- D-2704: Catalysis is vocabulary-agnostic
- D-2708: Catalysis advantage degrades at vocab=300 (capacity ceiling, not catalysis failure)
- D-2710: HSM+AMM eliminates N=16 ceiling (1.000, 3 seeds)
- D-2711: Rank intervention does NOT confirm low-rank causality — mechanism still open
- D-2714: Entropy sharpening story retracted on 5-seed replication
- D-2716: N*=5 sparse-grid effect replicated with real entity names (superseded in interpretation by D-2742 smooth logistic scaling)
- D-2720: Architecture hierarchy AMM >> TF+Mem >> LSTM (5-seed, non-overlapping CIs)

### FactGraph
- D-2651: 3-hop certified on HotpotQA (91.95% EM, N=1000)
- D-2653: 4-hop certified, depth-invariant (91.58% EM)
- D-2752: 5-hop certified on HotpotQA (91.27% EM); 2-5 hop depth-profile complete
- D-2650: Soft boundary at N=1000×300c (94.87%)
- D-2609: BM25-top20 hybrid +7.6pp advantage
- D-2618: K=5 degrades on comparison questions (-6.67pp)

### Sleep Engine
- D-2692: Replay ratio 1.0 flat scaling law
- D-2696: Mixed replay phase transition at 25% chain fraction
- D-2701: Sleep optimisation baseline (superseded by D-2721/D-2726 for epoch count)
- D-2703: Mixed replay sustains composition over 20 cycles (0.995) — but with retention drift
- D-2702: Muon preserves 100% at 2000 entities
- D-2608: Linear sleep scaling validated at 4 domains
- D-2616: Cumulative buffer mandatory
- D-2715: Mixed replay dominates catalysis for composition; arrests catalytic decay
- D-2717: Replay phase transition at exactly n_dom=8 (min_replay jumps 4→64)
- D-2718: Full-stack efficiency 1.63× compute reduction, scale-invariant
- D-2721: Sleep floor at n_dom=3 is 3ep/event (5× compression)
- D-2722: n_dom=8 phase transition is structural, not conflict-driven
- D-2724: Sqrt-scaled adaptive buffer eliminates retention drift (validated 20 cycles)
- D-2725: Mixed replay generalises to 3-hop (EM=0.80 vs 0.013 baseline)
- D-2726: Sleep floor at n_dom=8 is 1ep/event; replay-sleep substitution (2.86× compression)
- D-2738: 10-seed validation: AdamW+1ep at n_dom=8 gives 2.907×, 100% accuracy, zero forgetting
- D-2739: AdamW+3ep validated at n_dom=3; Muon+3ep fails in that regime
- L-920: AdamW sleep consolidation must use lr=0.01
- L-909: Composition wall is a sleep replay content problem
- L-912: Optimal chain ratio window: 25-50%
- L-913: UDCS must not be applied to consolidation
- L-915: Fixed buffers cause retention drift (solved by D-2724)

### Query Router
- D-2699: Low-rank query structure as routing signal (correlational — D-2711)
- D-2690: Attention entropy is correlational, not causal (don't use)
- D-2711: Rank intervention does not confirm causality — router uses empirical signal
- D-2714: Entropy sharpening retracted — don't use entropy as routing signal
- D-2618: Comparison questions need BM25-raw routing

### Ingestion
- D-2695: Format specificity problem (robustness gap 0.911)
- L-896: Answer-only supervision required
- L-897: Human-readable entity names required
- L-901: apply_chat_template mandatory for instruct models
- L-902: HuggingFace Trainer incompatible with PEFT generation (use manual AdamW/Muon)

### Training
- D-2607: Random replay achieves zero forgetting at 8 samples
- D-2709: Replay budget non-linear scaling (threshold at 8 domains)
- D-2706: N=64 replay required under hard conditions (8 domains, 30% conflict)
- D-2611: UDCS predicts grokking phase transitions
- D-2614: IS does not transfer to NLP compositional generalisation

---

## 9. Glossary

| Term | Definition |
|---|---|
| AMM | Associative Memory Module — differentiable key-value memory bank |
| Catalysis | Phenomenon where full joint diverse pre-training improves transfer to new domains, with smooth logistic scaling across domain count. No single weight component is causally sufficient (D-2743) |
| CI Cycle | One iteration of: ingest → acquire → consolidate → ready |
| Composition Wall | Observation (D-2604) that CI models achieve zero 2-hop reasoning despite perfect 1-hop retention; broken by mixed replay (D-2696) |
| Derived Facts | Facts created by combining two or more extracted facts (e.g., A→B + B→C = A→C). Pre-computes compositional chains |
| FactGraph | Typed-edge knowledge graph for multi-hop compositional reasoning |
| Format Specificity | Model only answers correctly in exact trained format (D-2695); robustness gap measures severity |
| HSM | Holonomic Sequence Model — transport-only backbone with O(1) state |
| Implied Facts | Facts not explicitly stated in text but strongly implied by extracted facts |
| Mixed Replay | Sleep replay containing both facts and compositional chains at specified ratio (optimal: 50%) |
| MonotonicLET | Monotonic Lamport-style Event Timestamps — total ordering without coordination |
| Muon | Optimizer that maintains accuracy at large entity scales where AdamW degrades |
| Pass 1 | First extraction pass: counts facts and extracts all explicit factual claims |
| Pass 2 | Second extraction pass: finds missed, implied, and derived facts using Pass 1 output as context |
| Query Rank | Effective rank of AMM's read_key_proj applied to a query; empirical routing signal (low = AMM, high = FactGraph) |
| Replay-Sleep Substitution | Finding (D-2726) that larger replay buffers reduce required sleep epochs; the two mechanisms are substitutable |
| Sleep | Offline training phase for knowledge consolidation; acquisition (new facts) and consolidation (mixed replay) |
| Sqrt-Adaptive Buffer | Buffer sizing strategy using base_size × √n_domains; validated to eliminate retention drift (D-2724) |
| UDCS | Uncertainty-Driven Convergence Stopping — early stopping for acquisition phase only |
| Write-Freeze | Freezing AMM write projections after pre-training; universally safe across architectures |
