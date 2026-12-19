# Formal Proofs: Sparse Upcycling from Dense Checkpoints — Router Warm-Start & Expert Symmetry Breaking

All 10 theorems are machine-checked in pure **Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms)** in `proofs.lean`.

## Key Mathematical Results

1. **Exact Step-0 Function Preservation (`normalized_identical_experts_exact_parity`, `antisymmetric_perturbation_cancels_exact`, `zero_sum_quad_preserves_mean`):**
   - When top-$k$ gating weights are renormalized ($\sum_{e \in S} g_e = 1$), identical expert copies reproduce the exact dense checkpoint output at step 0 (`0.0` error).
   - Paired anti-symmetric perturbations $(W + \Delta, W - \Delta)$ cancel exactly in the mean while separating individual experts by $2\Delta$ (`antisymmetric_perturbation_breaks_symmetry`).
2. **Symmetry Trap vs 1-Step Warm-Start Breaking (`identical_grad_preserves_symmetry_trap`, `distinct_router_grads_break_symmetry_one_step`):**
   - Naive cloning with a zero-initialized uniform router produces identical gradients $g_1 = g_2$ across experts, keeping $W_1 - g_1 = W_2 - g_2$ permanently locked in symmetry.
   - Initializing the router from domain/activation cluster centroids routes distinct input subspaces to distinct experts at step 0, yielding $g_1 \neq g_2$ and breaking symmetry in 1 gradient step with **zero** weight-noise corruption.
3. **Unnormalized Top-$k$ Shrinkage Pathology (`unnormalized_topk_shrinks_step0_output`):**
   - Omitting top-$k$ weight renormalization shrinks step-0 output by factor $k / E < 1$, causing an immediate loss spike.
4. **Capacity Expansion (`upcycled_active_params_bounded`, `upcycled_capacity_exceeds_dense`, `neuron_partition_sum_exact_parity`):**
   - Sparse upcycling strictly expands total model capacity ($E \cdot P > P$) while keeping per-token active compute bounded by $k \cdot P \le E \cdot P$.
