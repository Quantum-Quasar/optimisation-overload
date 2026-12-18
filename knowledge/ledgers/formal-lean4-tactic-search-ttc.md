# Ledger: Automated Lean 4 Theorem Proving TTC & Premise-Selection RAG
- **Directory:** `formal-lean4-tactic-search-ttc/`
- **Audit Section(s):** `Section 4.4.6` (Formal Reasoning & Test-Time Compute Allocation)
- **Verification Contract:** `python3 formal-lean4-tactic-search-ttc/verify.py && pytest -q formal-lean4-tactic-search-ttc/tests/ && /usr/bin/lean formal-lean4-tactic-search-ttc/proofs.lean` (`PASS`)
- **Last Updated:** Wave 23, Loop 6/7 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Novel Alg 1: `AsyncProof-PUCT-RAG`** (Async CPU/GPU Pipeline + Transposition Table + Hybrid RRF/TypeFilter RAG) | `[PROMISING]` | **100.0%** weighted Pass@Budget, **2.494 Pass/GPU-sec** (**11.15×** vs Strong Baseline `0.224`), **92.1%** Competition GPU util (`100%` steady-state at $W^*=119$), **100.0%** Premise Recall@16 (`+23–25.5 pp` over Sparse/Dense) | Exact Lean 4 kernel soundness + machine-checked Lean 4.36.0 bounds | Requires $W \ge \lceil B \cdot t_{\text{ver}} / T_{\text{gpu}}(B) \rceil$ CPU Lean workers ($W^*=119$ at $B=32$) and calibrated $c_{\text{puct}} \in [0.25, 2.5]$ |
| **Novel Alg 2: `Subgoal-LogConcave-Allocator`** (Conjunctive AND-Tree Subgoal Split + Exact Marginal-Gain Allocator) | `[PROMISING]` | **`0.00e+00`** optimality gap vs brute-force integer enumeration (`+3.99 pp` / `+17.3%` rel over uniform); composed with Alg 1 reaches **2.665 Pass/GPU-sec** (**11.91×** vs baseline), **2.08×** faster Medium (`0.247s` vs `0.512s`), **-22.1%** Competition states (`479.4` vs `615.3`) | **Exact** (`0.00e+00` discrete global optimality on concave log-survival curves) | Requires independent conjunctive subgoals (`have` / `constructor` / `induction`); overhead dominates only on trivial $d \le 3$ proofs |
| **Strong Baseline: `Sync-Batched-BestFirst-Dense`** | `[MIXED]` | **35.0%** portfolio Pass@Budget (`0.224` Pass/GPU-sec), **7.1%** GPU util due to heavy-tailed Lean-kernel batch barrier stalls; dense-only Recall@16 = `74.5%` | Exact Lean 4 kernel soundness | Straggler barrier (`345 ms` heavy tactics) stalls GPU whenever batch size $B \ge 8$; dense retrieval misses rare exact Mathlib4 identifiers |
| **Dead End 1: `Sync-1Tactic-PUCT`** (Synchronous $B=1$ GPU $\to$ Lean-CPU round-trip) | `[NOT PROMISING]` | Starves GPU utilization to **13.33%** (`<15%`); **0.0%** Pass on Medium/Hard/Competition (`35.0%` portfolio, `0.258` Pass/GPU-sec) | Exact analytical roofline | Breaks whenever $t_{\text{ver}} > 6 \cdot T_{\text{gpu}}(1)$ (here $120\text{ ms}$ vs $18.45\text{ ms}$) and $B=1 \ll B^*=40$ |
| **Dead End 2: `Flat-BestOfN-WholeProof`** (Open-loop whole-proof sampling) | `[NOT PROMISING]` | Exponential $p^d$ collapse: **8.33%** empirical Pass@Budget / **3.75%** analytical Pass@128 on Competition ($d=14$, $p^{14}=2.98\times 10^{-4}$); `53.99%` analytical Pass@128 on Hard ($d=10$) | Exact closed-form $1-(1-p^d)^N$ | Breaks exponentially on deep formal proofs $d \ge 8$ whenever $p_{\text{step}} < 0.70$ |
| **Dead End 3: `AsyncPUCT-NoTransposition`** (No canonical proof-state deduplication) | `[NOT PROMISING]` | **0.0%** Pass@Budget on Competition ($d=14, r=6$ diamonds) with **2.65×** state blowup (`1629.3` vs `615.3`; `3.40×` vs `479.4` subgoal) and **1.90×** slower Hard wall time (`0.735s` vs `0.386s`) | Exact DAG vs tree count | Breaks whenever commutative Lean rewrites induce $r \ge 3$ diamond layers ($2r + 1 < 2^r$ machine-checked) |
| **Dead End 4: `Uncalibrated-PUCT`** ($c_{\text{puct}} \to 0$ or $c_{\text{puct}} \to \infty$) | `[NOT PROMISING]` | Sharp U-shaped collapse on Competition: $c=0.01 \to$ **0.0%** (`1621` trap expansions, `35.0%` portfolio); $c=50.0 \to$ **0.0%** (`2.20×` slower Hard: `0.847s` vs `0.386s`) | Empirical + deterministic sweep | Breaks at $c_{\text{puct}} \le 0.05$ (deceptive trap lock-in) and $c_{\text{puct}} \ge 5.0$ (BFS width starvation at $d \ge 10$) |

## Reusable Verified Primitives (For Other Problems)
- **`AsyncPipelineWorkerThreshold`**: Exact minimum CPU verifier worker count $W^*(B) = \lceil B \cdot t_{\text{ver}} / (t_0 + \alpha B) \rceil$ for 100% GPU saturation (`proof_env.py:HardwareConfig.required_workers_for_saturation`, machine-checked in `proofs.lean:async_pipeline_saturates_gpu_when_balanced`). Directly reusable for any GPU-generator + CPU-verifier loop (code execution RLVR, SMT/Z3 synthesis, Lean/Coq/Isabelle proving).
- **`LogConcaveDiscreteAllocator`**: Exact discrete greedy marginal-gain allocator maximizing $\sum_i \ln(1 - e^{-\mu_i q b_i})$ subject to $\sum_i b_i \le B$ with `0.00e+00` optimality gap vs brute-force integer enumeration (`algorithms.py:allocate_subgoal_budget_greedy`, exchange invariant in `proofs.lean:greedy_marginal_gain_swap_invariant`). Reusable for any AND-tree multi-subtask compute allocation (agentic DAGs, multi-file code repair, formal lemma sketching).
- **`CanonicalProofStateTranspositionTable`**: Alpha-normalized canonical state hashing collapsing $2^r$ commutative rewrite diamond paths to $2r + 1$ unique states (`algorithms.py:run_puct_search`, proved in `proofs.lean:diamond_dag_exponential_blowup`).
- **`HybridRRFTypeFilterRAG`**: Reciprocal Rank Fusion over dense bi-encoder + sparse BM25 + AST type-head filtering (`proof_env.py:benchmark_premise_retrieval`), lifting Mathlib4-scale Recall@16 by `+23–25.5 pp` at `3.5 ms`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Synchronous 1-tactic-at-a-time GPU tactic generation followed by blocking Lean 4 CPU kernel verification (`dead_end_1_sync_1tactic`).
  - **`breaks_at`:** Whenever $t_{\text{ver}} > 6 \cdot T_{\text{gpu}}(1)$ (calibrated: $120.0\text{ ms}$ vs $18.45\text{ ms}$), forcing $U_{\text{gpu}} = 13.33\% < 15\%$ and $0.0\%$ Pass@Budget on Medium ($d=6$), Hard ($d=10$), and Competition ($d=14$) within `1.8s` GPU-budget.
  - **`salvage`:** Single-tactic Lean REPL verification semantics and exact kernel soundness remain valid; wrapping them in an async worker pool ($W \ge W^*$) with virtual-loss batching ($B=32$) recovers full GPU utilization.
  - **`closeness`:** Only viable on trivial $d \le 3$ proofs (`100%` Pass on Easy in `0.53s`) or if Lean kernel verification latency were reduced $>10\times$ below $10\text{ ms}$.
- **`kind`:** `known_barrier`
  - **`strategy`:** Flat open-loop Whole-Proof Best-of-N sampling (`dead_end_2_flat_best_of_n`) generating entire $d$-step Lean proofs without step-level kernel feedback.
  - **`breaks_at`:** Deep multi-step proofs $d \ge 8$ with $p_{\text{step}} < 0.70$: at $d=14, p=0.56$, single-sample probability collapses to $p^{14} = 2.98 \times 10^{-4}$, yielding `3.75%` analytical Pass@128 and `8.33%` empirical Pass@Budget (machine-checked $>130\times$ sample-complexity separation vs step-level search).
  - **`salvage`:** Whole-proof sampling achieves `100%` GPU utilization and fast `0.09s–0.10s` solves on shallow Easy/Medium proofs ($d \le 6$); useful as a fast front-end cascade before invoking tree search.
  - **`closeness`:** Revivable only on shallow subgoals ($d \le 5$) after subgoal decomposition reduces effective depth, or if per-step accuracy exceeds $p_{\text{step}} > 0.85$.
- **`kind`:** `false_step`
  - **`strategy`:** Async PUCT proof search without canonical proof-state transposition deduplication (`dead_end_3_no_transposition`).
  - **`breaks_at`:** Commutative rewrite proof DAGs with $r \ge 3$ diamond layers ($2r + 1 < 2^r$): at Competition tier ($d=14, r=6$), unique states explode `2.65×` (`1629.3` vs `615.3`) and Pass@Budget collapses to `0.0%`.
  - **`salvage`:** The async virtual-loss PUCT loop and hybrid RAG remain intact; adding O(1) alpha-normalized canonical state hashing eliminates all redundant diamond expansions.
  - **`closeness`:** Works only on strict tree-shaped proofs with $r \le 1$ commutative diamonds (`100%` Pass on Easy).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Uncalibrated PUCT exploration constants at either extreme: pure greedy exploitation ($c_{\text{puct}} = 0.01 \to 0$) or uniform BFS-like exploration ($c_{\text{puct}} = 50.0 \to \infty$).
  - **`breaks_at`:** $c_{\text{puct}} \le 0.05$ locks into high-prior deceptive trap subtrees (`0.0%` Pass on Medium/Hard/Competition, `1621` trap expansions); $c_{\text{puct}} \ge 5.0$ starves depth via BFS width explosion on $d \ge 10$ (`0.0%` Pass on Competition, `2.20×` slower on Hard).
  - **`salvage`:** PUCT selection formula and virtual-loss batching are sound once $c_{\text{puct}}$ is calibrated to $[0.25, 2.5]$ (optimal $c_{\text{puct}} = 1.5$ achieves `100.0%` across all tiers).
  - **`closeness`:** Greedy $c_{\text{puct}} \to 0$ works only on trap-free Easy proofs ($d=3$); high $c_{\text{puct}}$ works only on shallow $d \le 6$ proofs where full breadth fits inside the budget.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `AsyncProof-PUCT-RAG` to dynamic adaptive batch sizing $B(t)$ that shrinks $B$ during late-stage endgame verification to minimize wasted speculative tactics.
- [ ] Integrate learned subgoal-sketching failure probabilities $p_{\text{sketch}} < 1$ (handling invalid `have` lemmas via fallback to monolithic search).
- [ ] Evaluate cross-problem composition with `rabitq-seismic-retrieval` quantized HNSW+Seismic premise indexes for sub-millisecond `1M+` lemma retrieval.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.4.6:** `[Empirical Note — Promising]` **`AsyncProof-PUCT-RAG` + `Subgoal-LogConcave-Allocator`** (`formal-lean4-tactic-search-ttc/`) resolves the GPU-decode vs. Lean-4-CPU-kernel dual bottleneck via virtual-loss async pipelining ($W^* = 119$ workers for $B=32$, `92.3%` GPU util), canonical transposition deduplication, hybrid dense+sparse+type-head premise RAG (`100.0%` Recall@16), and exact concave AND-tree subgoal allocation (`0.00e+00` gap vs. brute force), delivering **100.0% portfolio Pass@Budget** and **11.91× Pass/GPU-sec** over synchronous batched dense search, with 12 pure Lean 4.36.0 core theorems verified in `proofs.lean`.
- **Section 4.4.6:** `[Empirical Note — Not Promising / Falsified]` Synchronous 1-tactic GPU $\to$ Lean-CPU round-trips (`13.33% < 15%` GPU util), flat whole-proof Best-of-N (`8.33%` Pass / `3.75%` Pass@128 on $d=14$), no-transposition tree search (`0.0%` Competition Pass, `2.65×` state blowup), and uncalibrated PUCT ($c \in \{0.01, 50.0\} \to 0.0\%$ Competition Pass) are all falsified in `formal-lean4-tactic-search-ttc/`.
