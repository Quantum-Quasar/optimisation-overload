# Formal Proofs: MoE Capacity-Factor vs Token-Drop-Rate Pareto Curve Under Zipfian Routing Skew

All 10 theorems are machine-checked in pure **Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms)** in `proofs.lean`.

## Key Mathematical Results

1. **Exact Heterogeneous Slack-Transfer Theorem (`heterogeneous_slack_transfer_reduces_drops`, `capacity_transfer_conserves_budget`):**
   Transferring $\delta$ unused capacity slots from a cold expert ($L_{\text{cold}} + \delta \le C_{\text{cold}}$) to an overloaded hot expert ($C_{\text{hot}} + \delta \le L_{\text{hot}}$) reduces total token drops by **exact $\delta$** while conserving total capacity budget $\sum_e C_e$.
2. **Uniform Capacity Pathology (`uniform_cap_simultaneous_slack_and_drops`, `cf3_padding_lower_bound`):**
   - Whenever $L_{\text{cold}} < C < L_{\text{hot}}$, uniform capacity simultaneously wastes slack on cold experts and drops tokens on hot experts.
   - Pushing uniform capacity to $\gamma = 3.0$ forces at least $2M$ zero-padded slots ($\ge 66.7\%$ compute waste).
3. **Fallback Rerouting Conservation (`fallback_reroute_eliminates_one_drop`):**
   Rerouting an overflow token to a non-full fallback expert eliminates the drop without increasing total capacity.
4. **Strict Pareto Dominance (`pareto_dominance_same_budget_fewer_drops`, `drop_count_monotone_in_cap`, `drops_bounded_by_total_routed`):**
   Allocations achieving strictly fewer drops at equal or lower effective capacity factor strictly Pareto-dominate static uniform capacity curves.
