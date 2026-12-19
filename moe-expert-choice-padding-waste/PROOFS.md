# Formal Proofs: Expert-Choice vs Token-Choice MoE Routing Padding Waste & Causal Leakage Bounds

All 10 theorems are machine-checked in pure **Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms)** in `proofs.lean`.

## Key Mathematical Results

1. **Zero Padding Waste under Exact Expert-Choice (`ec_zero_padding_waste`):**
   When $E \cdot C = T \cdot k$ and every expert fills its $C$ slots, padding waste is identically $E \cdot C - T \cdot k = 0$.
2. **Exact Padding-Drop Identity (`padding_equals_surplus_plus_drops`):**
   For any Token-Choice router with $E \cdot C \ge T \cdot k$ and $\text{assigned} + \text{dropped} = T \cdot k$,
   $$\text{paddingWaste} = E \cdot C - \text{assigned} = (E \cdot C - T \cdot k) + \text{dropped}.$$
   Consequently, at $\gamma = 1.0$, every dropped token directly creates a wasted zero-padded slot (`tc_drops_induce_strictly_more_waste_than_ec`).
3. **50% Compute Waste Floor for $2\times$ Over-Provisioned Token-Choice (`tc_overprovision_waste_half`, `ec_halves_compute_slots_vs_2x_tc`):**
   Setting $C = 2 C_0$ with $\text{assigned} \le E C_0$ forces padding waste $\ge E C_0$ (at least 50% of allocated FLOPs).
4. **Causal Leakage Separation (`causal_prefix_mask_zero_future_deps`, `cross_batch_ec_zero_leakage`, `vanilla_seq_ec_positive_leakage`):**
   - Vanilla sequence-level Expert-Choice computes top-$C$ over positions $0 \dots S-1$, so every prefix token $t < S - 1$ has strictly positive future dependency count $(S - 1) - t > 0$.
   - Cross-batch Expert-Choice (`CrossBatch-Causal-ExpertChoice`) and Prefix-Chunk Bounded Causal EC (`PrefixChunk-Bounded-Causal-EC`) restrict selection strictly to positions $\le t$, guaranteeing exact `0` future-token dependencies and `0.0` causal leakage under suffix perturbation.
5. **Coverage Guarantee (`min_one_expert_coverage_lower_bound`):**
   Guaranteeing at least 1 expert per token eliminates token starvation (`0.0` zero-expert tokens) while bounding total assignments $\ge T$.
