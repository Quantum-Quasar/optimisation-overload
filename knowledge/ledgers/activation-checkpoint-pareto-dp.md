# Ledger: Exact DP Activation Checkpointing Pareto Frontier for Heterogeneous Transformer/SSM Blocks
- **Directory:** `activation-checkpoint-pareto-dp/`
- **Audit Section(s):** Wave 32 — Heterogeneous Activation Checkpointing Pareto DP
- **Verification Contract:** `python3 activation-checkpoint-pareto-dp/verify.py` (`PASS`) + `/usr/bin/lean activation-checkpoint-pareto-dp/proofs.lean` (`PASS`, 9 theorems, 0 `sorry`) + `pytest -q activation-checkpoint-pareto-dp/` (`PASS`, 5 tests)
- **Last Updated:** Wave 32 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Exact-Block-Pareto-DP`** (Block-Level Pareto-Pruned Dynamic Programming) | `[PROMISING]` | Exact 99-point frontier; `6,720 GFLOPs` at `5,600 MB` (**-8.70%** vs Uniform-Stride `7,360`, **-13.85%** vs Greedy-Largest-Mem `7,800`). | Exact integer DP (0 mismatches vs brute force) + Lean 4 theorems 1, 2, 3, 7. | Whole-block granularity still couples expensive Attn/SSM with cheap SwiGLU/MoE inside each layer. |
| **`SubOp-Selective-Pareto-DP`** (Fine-Grained 64-Operator Pareto Frontier DP) | `[PROMISING]` | Exact 121-point frontier; **`4,460 GFLOPs`** at `5,600 MB` (**-33.63%** vs Exact-Block-DP, **-39.40%** vs Uniform-Stride, **-42.82%** vs Greedy-Largest-Mem). | Exact integer DP (0 mismatches vs $2^{10}=1024$ brute force) + Lean 4 theorems 4, 9. | Exploits $>4.6\times$ intra-block FLOP/MB variance (`MoE 0.375` vs `Attn/SSM 1.75 GFLOP/MB`). |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | 9 theorems verified with 0 `sorry`, 0 custom axioms, 0 warnings (`Init` only). | Machine-checked exact `Nat` arithmetic. | Covers Pareto transitivity, lossless pruning, Bellman optimality, sub-op dominance, and D1/D2 counterexamples. |
| **`Uniform-Stride-Hetero-Checkpoint`** (Dead End D1: Homogeneous Stride-$k$) | `[NOT PROMISING]` | Best feasible stride ($k=4$) incurs `7,360 GFLOPs` (**+65.02%** excess vs SubOp-DP) while wasting `1,120 MB` of unused HBM budget (`4,480 MB` used). | Exact enumeration + Lean 4 Theorem 5. | Breaks on heterogeneous hybrid stacks where stride ignores layer type and FLOP/MB ratio. |
| **`Greedy-Largest-Activation-Only`** (Dead End D2: Descending Bytes Ignoring FLOPs) | `[NOT PROMISING]` | Incurs `7,800 GFLOPs` (**+74.89%** excess vs SubOp-DP) at identical `5,600 MB` HBM footprint. | Exact knapsack counterexample + Lean 4 Theorem 6. | Breaks because equal-memory `Attn+SwiGLU` (`580 GFLOPs`) is evicted before `SSM+MoE` (`320 GFLOPs`). |

## Reusable Verified Primitives (For Other Problems)
- **`Exact Pareto-Dominance Pruner`** (`prune_pareto_frontier` & `compute_exact_pareto_dp` in `activation-checkpoint-pareto-dp/simulator.py`, verified by `pareto_pruning_preserves_optimum` in `proofs.lean`): Reusable lossless multi-objective `(Resource, Cost)` DP solver.
- **`Sub-Operator Refinement Dominance Theorem`** (`subop_refinement_dominates_block` in `proofs.lean`): Guarantees operator-level selective rematerialization never underperforms block-level checkpointing at any HBM budget.
- **`Exact Integer FLOP/Byte Ordering`** (`flop_per_byte_ordering_exact` in `proofs.lean`): Division-free cross-multiplied priority criterion $F_1 M_2 < F_2 M_1$ for rematerialization scheduling.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Uniform-Stride-Hetero-Checkpoint` — apply homogeneous stride-$k$ ($\sqrt{L}$) checkpointing across an interleaved Attention + SSM + MoE hybrid stack.
  - **`breaks_at`:** Interleaved hybrid stack with heterogeneous block sizes (`400–560 MB`) and recompute costs (`300–580 GFLOPs`) at `5,600 MB` budget: best stride $k=4$ under-utilizes HBM (`4,480 MB`) and incurs `7,360 GFLOPs` (**+65.02%** excess recompute vs `SubOp-Selective-Pareto-DP`'s `4,460 GFLOPs`).
  - **`salvage`:** Replacing uniform stride with exact Pareto DP (`SubOp-Selective-Pareto-DP`) packs the full `5,600 MB` budget with high-FLOP/MB Attn/SSM states and cuts recompute by `39.40%`.
  - **`closeness`:** Only optimal on strictly homogeneous Transformer stacks where all layers have identical `(act_mb, recomp_gflops)` and budget is an exact multiple of layer size.

- **`kind`:** `counterexample`
  - **`strategy`:** `Greedy-Largest-Activation-Only` — evict/checkpoint blocks strictly in descending order of activation bytes $M_i$, ignoring recompute FLOPs $F_i$.
  - **`breaks_at`:** Equal-footprint heterogeneous blocks: `Attn+SwiGLU` (`560 MB, 580 GFLOPs`) and `SSM+MoE` (`560 MB, 320 GFLOPs`) both occupy `560 MB`; evicting `Attn+SwiGLU` first wastes `260 GFLOPs/block`, totaling `7,800 GFLOPs` (**+74.89%** excess vs `SubOp-Selective-Pareto-DP`).
  - **`salvage`:** Sorting by ascending FLOP/byte ratio $F_i / M_i$ (or running exact `SubOp-Selective-Pareto-DP`) strictly eliminates this inversion.
  - **`closeness`:** Only valid if all blocks have identical recompute FLOPs $F_i = F$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `SubOp-Selective-Pareto-DP` to non-chain DAGs with cross-layer residual skips and KV-sharing (`cross-layer-kv-sharing-mla-v2/`).
- [ ] Jointly optimize HBM allocation between activation checkpoints and ZeRO-3 hot-layer pinning (`zero-offload-nvme-async-prefetch/`).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 32 / Activation Checkpointing:** `[Empirical Note — Promising]` `SubOp-Selective-Pareto-DP` (`activation-checkpoint-pareto-dp/`) computes the exact 121-point operator Pareto frontier (0 mismatches vs brute force) for 32-layer hybrid Attn/SSM/MoE stacks, cutting recompute FLOPs to **4,460 GFLOPs** at `5,600 MB` (**-33.63%** vs block DP, **-39.40%** vs uniform stride, **-42.82%** vs largest-activation greedy), backed by 9 Lean 4.36.0 theorems.
- **Wave 32 / Activation Checkpointing:** `[Empirical Note — Not Promising / Falsified]` Uniform stride-$k$ checkpointing wastes `+65.02%` excess recompute on hybrid Attn/SSM/MoE stacks, and greedy largest-activation eviction wastes `+74.89%` excess by evicting high-FLOP Attention blocks before equal-size MoE blocks.
