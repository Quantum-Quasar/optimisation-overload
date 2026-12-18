# `long-horizon-agent-memory-gc`: Episodic vs. Semantic vs. Working Memory Garbage-Collection & Retrieval-Decay Bounds for 1,000-Turn Autonomous Agents

## Problem Statement

Prior agentic serving labs (`agentic-cache-speculation/`, `e2e-agentic-rag-stack-sim/`) optimized 10–30 turn agentic RAG. At **$T = 1{,}000$ turns**, autonomous software engineering and research agents accumulate over 1.2M tokens of tool outputs, superseded hypotheses, and mutable system state, exposing a four-way optimization wall:

1. **Quadratic Cost & OOM ($O(T^2)$):** Naive append-only transcripts blow past 200K context windows by Turn 121–179 and accumulate `557M–796M` raw tokens (`15.82×` higher dollar cost).
2. **Catastrophic Forgetting & KV Thrashing:** Rolling FIFO windows evict Turn-1 invariants (`0.00%` recall) and shift prefix byte offsets on every turn (`2.78%–4.00%` KV-prefix hit rate, `4.90×` higher cost than Epoch-GC at identical window size).
3. **Semantic Interference from Superseded Facts:** Unversioned dense vector RAG retrieves obsolete versions of updated entities whose embeddings closely match current queries (`92.51%–95.14%` stale-fact error rate).
4. **Prefix-Cache Destruction & Summarization Drift:** Per-turn aggressive compaction ($E = 1 < R^* = 5.19$) invalidates KV caches every turn (`17.55%–20.64%` hit rate) and erodes Turn-1 invariants to `1.05%–5.26%` recall via iterative summarization drift.

## Novel Algorithms

### 1. `EpochGC-TriTierMem` (`memory_models.py`)
Separates agent state into three strict prefix-ordered tiers:
- **Tier 0 (Immutable Pinned-Invariant Head, $[0, L_{\text{pin}})$):** Hard user constraints and architecture invariants pinned append-only at the prompt head. Never evicted, never re-summarized, never invalidated during GC (`100.00%` early-constraint recall).
- **Tier 1 (Epoch-Amortized Append-Only Working Memory):** Strictly appends turns within an epoch of optimal length **$E^* = \sqrt{\frac{2 C_{\text{gc}}}{\alpha w}}$** (clamped to $E \ge \lceil R^* \rceil = 6$ from `agentic-cache-speculation`), preserving byte-identical KV prefixes for $E - 1$ out of $E$ turns (`84.08%` hit rate at $E^* = 16$).
- **Tier 2 (Tombstone-Versioned Episodic Suffix):** Placed **after** Tier 1 so dynamic per-turn retrievals never invalidate Working Memory's KV cache. Upserts atomically set `tombstoned = True` on all prior versions of the same key (`0.00%` stale-fact retrieval under canonical key lineage).

### 2. `Adaptive-Decay-HazardGC` (`memory_models.py`)
Extends `EpochGC-TriTierMem` for non-stationary bursty logs and noisy key-aliasing ($\eta > 0$):
- **$R^*$-Guarded Phase-Boundary GC + Token-Cap Trigger:** Detects sub-goal shifts via online cosine novelty and caps working memory at $W_{\max}$, while strictly enforcing `turns_in_epoch >= ceil(R*)` on phase triggers so KV-prefix amortization never breaks.
- **Similarity-Band-Gated Hazard Reranking:** Applies exponential recency decay **only within the semantic-equivalence band** ($\text{sim} \ge \max \text{sim} - \Delta_{\text{band}}$), eliminating alias-induced stale errors without letting unrelated recent chatter drown out valid older facts.

## Headline Quantitative Results (1,000-Turn Benchmarks)

### W1: Standard 1,000-Turn Autonomous Coding Agent ($\eta = 0.0$, $w \in [800, 1600]$)
| Policy | Raw Tok (M) | Cost ($) | KV Hit % | Peak Ctx | OOM@T | C-Rec % | Stale % | Fact Acc % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`EpochGC-TriTierMem` ($E^*=16$)** | **12.21** | **11.70** | **84.08%** | **23,752** | **None** | **100.00%** | **0.00%** | **100.00%** |
| **`Adaptive-Decay-HazardGC`** | 11.69 | 11.95 | 83.36% | 22,636 | None | 100.00% | 1.08% | 98.92% |
| `PeriodicSummary+RecencyRAG` (Baseline) | 11.96 | 11.35 | 84.60% | 23,502 | None | 44.21% | 38.92% | 61.08% |
| `Append-Only Raw` (Dead End 1) | 606.19 | 185.12 | 99.80% | 1,208,453 | **167** | 100.00% | 0.00% | 100.00% |
| `Rolling FIFO W=16` (Dead End 2) | 19.78 | 57.35 | 3.72% | 22,643 | None | **0.00%** | 82.70% | 17.30% |
| `Unversioned Vector RAG` (Dead End 3) | 11.42 | 8.31 | 84.17% | 22,952 | None | 21.05% | **95.14%** | 4.86% |
| `Per-Turn Compaction E=1` (Dead End 4) | 3.01 | 14.60 | **19.95%** | 3,399 | None | **1.05%** | 57.84% | 42.16% |

### W2 (High-Churn 8% Aliasing Noise) & W3 (Bursty 4K–8K Logs + 5% Aliasing)
- **W2 (`Adaptive-Decay-HazardGC` vs. static `EpochGC-TriTierMem`):** Cuts alias-induced stale-fact rate **`4.80×`** (`12.63% -> 2.63%`, fact accuracy `87.37% -> 97.37%`) at `100.00%` constraint recall and `83.55%` KV hit rate.
- **W3 (`Adaptive-Decay-HazardGC` vs. static `EpochGC-TriTierMem`):** Cuts peak context **`-46.05%`** (`50,305 -> 27,138`), cuts raw tokens **`-25.80%`** (`15.93M -> 11.82M`), lowers cost (`$13.92 -> $13.76`), and hits **`0.00%`** stale-fact rate (`100.00%` accuracy) with `80.10%` KV hit rate.

## Formal Verification (`PROOFS.md` & `proofs.lean`)

8 core theorems machine-checked in pure **Lean 4.36.0 core** (`Init` only, `0 sorry`, `0` custom axioms, `0 Mathlib`):
1. `append_only_quadratic_tokens` — exact triangular-sum quadratic identity
2. `epoch_gc_linear_tokens` & `quadratic_vs_linear_separation_1000t` — linear $O(T \cdot E)$ scaling & $>40\times$ separation at $T=1000$
3. `pinned_invariant_retention_after_gc` & `pinned_invariant_100pct_multi_epoch` — structural induction for `100%` Tier-0 retention
4. `fifo_eviction_drops_early_constraint` — formal counterexample proving rolling FIFO drops Turn-0 constraints
5. `tombstone_excludes_superseded_facts` — zero stale-fact retrieval after `upsertFact`
6. `epoch_gc_prefix_cache_amortization_bound` & `epoch_16_beats_80pct_hit_rate` — $>80\%$ hit rate at $E=16$ vs $<45\%$ at $E=1$
7. `eoq_epoch_optimality_am_gm` — AM-GM optimality of $E^* = \sqrt{2 C_{\text{gc}} / (\alpha w)}$
8. `per_turn_compaction_below_r_star_suboptimal` & `hazard_gate_preserves_r_star` — $R^*$ break-even guardrail

## Reproduction Commands

```bash
/usr/bin/lean long-horizon-agent-memory-gc/proofs.lean
python3 long-horizon-agent-memory-gc/verify.py
pytest -q long-horizon-agent-memory-gc/tests/
python3 long-horizon-agent-memory-gc/benchmark.py
```
