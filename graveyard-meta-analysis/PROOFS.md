# Mathematical Proofs & Failure-Law Derivations (`graveyard-meta-analysis`)

This document states and proves the **7 Universal Failure-Law Theorems** formalized in pure Lean 4.36.0 core (`proofs.lean`, `0 sorry`, `0 custom axioms`, zero `Mathlib`) and derives the **10 Universal Quantitative `breaks_at` Laws** observed across all **58 source labs** (`250` structured/legacy graveyard entries, `223` ledger `[NOT PROMISING]` pathway verdicts, `106` `claim.json` `NOT_PROMISING` records).

---

## 1. Machine-Checked Universal Failure-Law Theorems (`proofs.lean`)

### Theorem 1: Roofline / Overhead Inversion Failure (`roofline_crossover_failure`)
Let an optimization reduce compute time by $\Delta c \le t_{\text{base}}$ while introducing fixed or per-step overhead $o$ (dequantization, packing, host-device sync, FSM masking, or kernel launch). Then:
$$o > \Delta c \implies t_{\text{opt}} = t_{\text{base}} - \Delta c + o > t_{\text{base}}.$$
**Manifestation across the 58 labs:** Accounts for **64 / 250 (25.60%)** dead ends (`A1_ROOFLINE_BW_LATENCY`), including high-$N$ SpecDec at high batch (`e2e-inference-stack-sim`: $N=64$ at $B \ge 32$ regresses `TPOT p99` `13.0×`), per-operator DVFS switching (`dvfs-energy-pareto`: $\Delta t^*_{\text{switch}} = 1.012\,\mu\text{s} \ll 20\text{--}100\,\mu\text{s}$ PLL latency), and low-FLOP H20 rollout pools (`rlvr-rollout-scheduling`).

### Theorem 2: Amdahl Unaccelerated-Stage Ceiling (`amdahl_unaccelerated_stage_ceiling`)
Decompose step time into an unaccelerated serial stage $s > 0$ and an accelerated stage $p$ ($T = s + p$). For any non-negative accelerated stage $p' \ge 0$, $T' = s + p' \ge s$. Thus whenever $T \le M \cdot s$,
$$T \le M \cdot T' \implies \text{Speedup} = \frac{T}{T'} \le M.$$
**Concrete Corollary (`amdahl_fprop_only_24_cap`):** Forward-only 2:4 SR-STE leaves $5/6$ of 3-GEMM training FLOPs unaccelerated, strictly capping theoretical speedup at $6/5 = 1.200\times$ (`sparse-training-rigl-24`), before mask/repack overhead pushes realized net gain even lower. Similarly, a single 64K CoT straggler caps static pool resizing (`+50%` GPUs) to `1.02×` (`rlvr-rollout-scheduling`).

### Theorem 3: Discrete Capacity-Cliff Binary Feasibility (`capacity_cliff_binary_feasibility`)
If $n > 0$ concurrent workers (threads, warpgroups, or ranks) each require $r_{\text{req}}$ units of a hard hardware budget $B$ with $B < n \cdot r_{\text{req}}$, then **every** uniform feasible allocation $r_{\text{alloc}}$ satisfying $n \cdot r_{\text{alloc}} \le B$ must satisfy:
$$r_{\text{alloc}} < r_{\text{req}},$$
forcing strictly positive local-memory spilling, eviction, or OOM.
**Concrete Corollary (`hopper_168_reg_cliff`):** On Hopper (`65,536` registers/SM), `384` threads (`1` producer + `2` consumer warpgroups) with consumer demand `224` regs/thread satisfy $384 \times 224 = 86,016 > 65,536$. Uniform allocation caps at $\lfloor 65536 / 384 / 8 \rfloor \times 8 = 168 < 224$, forcing `56` regs/thread of consumer spills (`cuda-persistent-warp-spec`).

### Theorem 4: Multi-Stage Silent-Failure Compounding (`stage_survival_strict_decay`, `two_stage_union_bound`)
In an $m$-stage agentic/RAG pipeline with scaled probability denominator $P > 0$ and per-stage silent error $0 < e_i \le P$:
1. **Strict Survival Decay:** Multiplying positive prior survival $S > 0$ by $(P - e_i)/P$ strictly decreases joint survival: $S \cdot (P - e_i) < S \cdot P$.
2. **Exact Two-Stage Union Bound:**
$$P^2 - (P - e_1)(P - e_2) \le P(e_1 + e_2).$$
**Empirical Grounding (`e2e-agentic-rag-stack-sim`):** Stacking loose semantic cache ($\theta = 0.78$, `23.31%` FP), uncalibrated `c0=0` retrieval (`8.4%` miss), and uncalibrated OOD cascade (`17.32%`) across 4–6 turn DAGs compounds to **`66.0%–80.5%` silent failures** (`17.75%–34.00%` final accuracy).

### Theorem 5: Unstructured Sparsity Roofline Crossover (`unstructured_sparsity_crossover_failure`)
Let dense Tensor Core throughput be $D = G \cdot S$ where $S > 0$ is unstructured sparse throughput and $G$ is the dense-to-sparse gap ($G \approx 19$ on H100-SXM5). At density $d\%$ (sparsity $s = 100 - d\%$), sparse GEMM is strictly slower than dense GEMM whenever:
$$d \cdot G > 100 \iff s < 100 - \frac{100}{G}.$$
**Concrete Corollary (`h100_rigl_90pct_slower`):** For $G = 19$, $s^* = 1 - 1/19 \approx 94.74\%$ (empirically `94.83%` on H100-SXM5 and `95.42%` on B200-SXM in `sparse-training-rigl-24`). At $s = 90\%$ ($d = 10\%$), $10 \times 19 = 190 > 100$, explaining the measured `0.553×` slowdown.

### Theorem 6: Small-Message Quantized Collective Inversion (`quantized_collective_crossover_failure`)
In the $\alpha\text{--}\beta$ collective latency model, let quantization add fixed encode/decode latency $\Delta \alpha > 0$ while reducing per-byte transfer time by $\Delta \beta \le \beta_0$. For any payload $M$ satisfying $M \cdot \Delta \beta < \Delta \alpha$,
$$\alpha_0 + M \beta_0 < (\alpha_0 + \Delta \alpha) + M(\beta_0 - \Delta \beta).$$
**Empirical Grounding (`quantized-comm-collectives`):** Yields exact crossover $M^* = \Delta \alpha / \Delta \beta \in [3.42, 4.47]\text{ MB}$ on Hierarchical 2D NVLink+IB, with `0.73×–0.84×` net slowdown at `64 KB`.

### Theorem 7: Exact Partition Completeness (`partition_completeness_7_archetypes`, `repo_58_labs_250_partition`)
For any finite dead-end catalog `xs` and total classifier $f : \alpha \to \text{Fin } 7$, summing the counts across all 7 archetypes equals `xs.length` exactly (zero double-counting, zero uncategorized drops). Verified on the 58-lab catalog:
$$64 + 43 + 14 + 34 + 43 + 23 + 29 = 250.$$

---

## 2. Theoretical Foundation of `Graveyard-Guard` (Pre-Deployment Dead-End Risk Scorer)

Rather than discovering dead ends after burning multi-GPU training or serving hours, `Graveyard-Guard` (`score_graveyard_risk` in `analyze_graveyard.py`) evaluates 10 dimensionless operating-point invariants before launch:
1. Overhead-to-savings ratio $r_{\text{ov}} = o / \Delta c$ (critical at $r_{\text{ov}} \ge 1.0$).
2. Preconditioner / matrix condition number $\kappa$ under low-precision iterative solvers (critical at $\kappa \ge 10^4$).
3. Low-precision FP4/MXFP4 training without block-32 Hadamard + backward-only SR.
4. Hardware capacity ratio $u_{\text{cap}} = \text{demand} / B$ (critical at $u_{\text{cap}} > 1.0$).
5. Irreversible token/prefix compaction ratio $R$ (critical at $R \ge 5.2$).
6. Async RL policy staleness $\tau$ (critical at $\tau \ge 4$).
7. Quantized collective payload $M$ (critical at $M < 4.5\text{ MB}$).
8. Unstructured sparsity $s \in (0, 0.95)$.
9. Number of stacked competing cross-layer optimizations $k_{\text{stack}} \ge 3$.
10. Unaccelerated serial fraction $f_{\text{serial}} \ge 0.50$.

Each violated invariant contributes a calibrated severity weight capped at `100`, mapping proposals into four deterministic risk bands (`LOW_RISK_CLEAR`, `MODERATE_RISK_VERIFY_REGIME`, `HIGH_RISK_REVIEW_BEFORE_GPU`, `CRITICAL_DEAD_END_RISK`) along with the exact remediation primitive from the repository's verified ledgers.
