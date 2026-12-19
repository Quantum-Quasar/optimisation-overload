# Mathematical Proofs: Exact DP Activation Checkpointing Pareto Frontier

All Pareto-dominance, Bellman optimality, sub-operator dominance, FLOP/byte ordering, and dead-end counterexample theorems are machine-checked in Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Pareto Dominance & Exact Pruning Optimality
- **Transitivity** (`pareto_dominance_transitive`): Defining $(m_1, f_1) \preceq (m_2, f_2) \iff m_1 \le m_2 \land f_1 \le f_2$ is transitive over $\mathbb{N} \times \mathbb{N}$.
- **Lossless pruning** (`pareto_pruning_preserves_optimum`): If $s_1 \preceq s_2$ and $s_2$ is feasible under HBM budget $B$ ($s_2.1 \le B$), then $s_1$ is also feasible ($s_1.1 \le B$) with recompute FLOPs $s_1.2 \le s_2.2$. Hence pruning all dominated states at every DP layer is **exact** (verified with 0 mismatches against $2^{10}=1024$ brute-force subsets).

## 2. Sub-Operator Refinement Dominance & Exact FLOP/Byte Ordering
- **Sub-operator dominance** (`subop_refinement_dominates_block`): Splitting a block into $(M_1, F_1) + (M_2, F_2)$ expands the binary whole-block action set $\{(M_1+M_2, 0), (0, F_1+F_2)\}$ to include selective states $\{(M_1, F_2), (M_2, F_1)\}$, guaranteeing $\min_{\text{subop}} \le \min_{\text{block}}$ at every feasible budget $B$.
- **Exact FLOP/MB ordering** (`flop_per_byte_ordering_exact`): Cross-multiplying integer pairs proves $\rho_{\text{MoE}} = \frac{180}{480} < \rho_{\text{SwiGLU}} = \frac{160}{320} < \rho_{\text{Attn}} = \frac{420}{240} = \rho_{\text{SSM}} = \frac{140}{80}$. Thus `SubOp-Selective-Pareto-DP` checkpoints MoE-FFN and SwiGLU intermediates while keeping high-FLOP/MB Attention cores and compact SSM scan states resident in HBM.

## 3. Falsification Proofs for Dead Ends
- **Dead End D1 (`Uniform-Stride-Hetero-Checkpoint`):** On a 4-block Attn/SSM/MoE slice at $B = 960$ MB (`hetero_selective_beats_uniform_stride`), uniform stride-2 incurs `900 GFLOPs` while selective DP incurs `620 GFLOPs` (`31.1%` lower). Across 32 layers at $B = 5600$ MB, uniform stride wastes `+65.02%` excess recompute (`7360` vs `4460 GFLOPs`).
- **Dead End D2 (`Greedy-Largest-Activation-Only`):** Because `Attn+SwiGLU` (`560 MB, 580 GFLOPs`) and `SSM+MoE` (`560 MB, 320 GFLOPs`) share identical activation footprints (`greedy_largest_mem_suboptimal`), evicting by descending activation bytes wastes `260 GFLOPs` per evicted block (`7800` vs `4460 GFLOPs`, `+74.89%` excess).
