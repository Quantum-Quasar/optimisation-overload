# `formal-lean4-tactic-search-ttc` — Automated Lean 4 Theorem Proving TTC & Premise-Selection RAG

**Wave 23 (7-Loop Extension 6/7 — Formal Reasoning & Test-Time Compute)**

Automated formal theorem proving in Lean 4 introduces a unique **dual-bottleneck heterogeneous test-time compute (TTC)** problem absent in natural-language CoT math reasoning:
1. **GPU Tactic-Generation Latency ($T_{\text{gpu}}(B) = t_0 + \alpha B$)** on an 8B FP8 tactic LLM (1× H100-SXM5, $t_0 = 18.0\text{ ms}$, $\alpha = 0.45\text{ ms/tactic}$, batch ridge $B^* = 40$) vs. **CPU Lean-Kernel Verification Latency ($t_{\text{ver}} = 120.0\text{ ms}$ heavy-tailed)** across $W$ parallel Lean 4 REPL workers.
2. **Massive Premise Libraries ($120{,}000+$ Mathlib4 lemmas)** where missing a single rare lemma or type-signature match kills per-step tactic accuracy $p_{\text{step}}$.
3. **Exponential Proof DAGs** combining commutative rewrite diamonds ($2^r$ redundant paths without canonical state deduplication), deceptive high-prior dead-end trap subtrees, and deep multi-step chains ($d = 10\text{–}14$).

---

## Novel Algorithms & Strong Baselines

| Strategy | Pipeline | Transposition Dedup | Premise RAG | Subgoal Decomp | Portfolio Pass@Budget | Pass / GPU-sec | Competition ($d=14$) Pass | Competition GPU Util |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Alg 1+2: `AsyncProof-PUCT-RAG + Subgoal-Decomp`** | Async ($B=32, W=128$) | Yes | Hybrid RRF + TypeFilter | Yes (LogConcave) | **100.0%** | **2.665** (**11.91×**) | **100.0%** | **92.3%** |
| **Alg 1: `AsyncProof-PUCT-RAG` (Monolithic)** | Async ($B=32, W=128$) | Yes | Hybrid RRF + TypeFilter | No | **100.0%** | **2.494** (**11.15×**) | **100.0%** | **92.1%** |
| **Strong Baseline: `Sync-Batched-BestFirst-Dense`** | Sync Barrier ($B=32$) | Yes | Dense-BiEncoder | No | 35.0% | 0.224 (1.00×) | 0.0% | 7.1% |
| **Dead End 1: `Sync-1Tactic-PUCT`** | Sync Serial ($B=1$) | Yes | Hybrid RRF + TypeFilter | No | 35.0% | 0.258 | 0.0% | **13.3%** (`<15%`) |
| **Dead End 2: `Flat-BestOfN-WholeProof`** | Async Whole-Proof | N/A | Hybrid RRF + TypeFilter | No | 84.6% | 1.776 | **8.3%** (3.75% @128) | 100.0% |
| **Dead End 3: `AsyncPUCT-NoTransposition`** | Async ($B=32, W=128$) | **No** | Hybrid RRF + TypeFilter | No | 85.0% | 1.553 | **0.0%** (2.65× states) | 94.9% |
| **Dead End 4a: `Uncalibrated-PUCT-Greedy` ($c=0.01$)** | Async ($B=32, W=128$) | Yes | Hybrid RRF + TypeFilter | No | 35.0% | 0.286 | **0.0%** (trap lock-in) | 95.4% |
| **Dead End 4b: `Uncalibrated-PUCT-Uniform` ($c=50.0$)** | Async ($B=32, W=128$) | Yes | Hybrid RRF + TypeFilter | No | 85.0% | 1.500 | **0.0%** (BFS starve) | 95.7% |

### Headline Quantitative Results
- **Async CPU/GPU Pipeline Saturation:** Synchronous $B=1$ round-trip starves GPU utilization to **13.33%** (`<15%`), and even synchronous batched search stalls on heavy-tailed Lean kernel stragglers (`7.1%` GPU util). Double-buffered async pipelining with virtual-loss batching reaches **100% steady-state saturation** at exact worker threshold $W^*(32) = 119$ (`92.3%` realized Competition GPU util including cold-start fill).
- **Hybrid Premise-Selection RAG (120K-scale Mathlib4):** Combining Dense Bi-Encoder (`74.5%` Recall@16, MRR `0.586`) + Sparse BM25 (`77.0%` Recall@16, MRR `0.557`) via Reciprocal Rank Fusion + Lean AST Type-Head filtering reaches **100.0% Recall@16** (`MRR 0.988`, `3.5 ms`).
- **Exact Subgoal-LogConcave-Allocator:** Achieves **`0.00e+00` optimality gap** vs. brute-force integer enumeration (`[5, 8, 11]` vs. `[5, 8, 11]`), lifting heterogeneous 3-subgoal joint solve probability by **`+3.99 pp` (`+17.3%` relative)** over uniform `[8, 8, 8]`, cutting Medium wall time by **`2.08×`** (`0.247s` vs `0.512s`), and cutting Competition unique states by **`22.1%`** (`479.4` vs `615.3`).
- **Machine-Checked Pure Lean 4.36.0 Core Proofs:** `proofs.lean` contains **12 theorems/lemmas** across 6 pillars (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms).

---

## Reproduction Commands

```bash
# 1. Machine-check pure Lean 4.36.0 core proofs (0 sorry, 0 custom axioms)
/usr/bin/lean formal-lean4-tactic-search-ttc/proofs.lean

# 2. Run deterministic verification contract (exits 0 on PASS)
python3 formal-lean4-tactic-search-ttc/verify.py

# 3. Run unit, parity, and falsification test suite
pytest -q formal-lean4-tactic-search-ttc/tests/
```
