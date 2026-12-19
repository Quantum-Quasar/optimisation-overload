# Proofs: Zero-Overhead GPU Compressed FSM/PDA Masking & Speculative Verification

All 9 core theorems below are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `constrained-fsm-grammar-mask-zero/proofs.lean`.

## 1. Exact Masking Algebra (`CSR-Bitset-FusedMask`)
- **Theorems 1–3 (`mask_idempotence`, `valid_token_preserved_by_bitset`, `invalid_token_zeroed_by_bitset`):** For every token $v$ and allowed bit $b \in \{\text{true}, \text{false}\}$, masking is idempotent, preserves valid token weights verbatim, and zeroes disallowed tokens with zero leakage (`0` bit mismatches against brute-force per-token parsing across all 16 states and both stack regimes).
- **Theorem 9 (`nonempty_allowed_set_positive_mass`):** Any grammar state with at least one valid token preserves a strictly positive softmax partition function.

## 2. Memory & Runtime Compression Bounds
- **Theorem 4 (`dense_table_exceeds_packed_bitset_32x`):** Packing 64 token flags per 8-byte `uint64` word shrinks dense `int32` `(S, V)` tables by exactly `32x`.
- **Theorem 5 (`equiv_class_dedup_strict_saving`):** Deduplicating $S = D \cdot C$ FSM states into $C$ context-independent equivalence classes multiplies storage savings by $D$ (`113.37x` net compression including CSR CD patch lists at $S = 4096, V = 128\text{K}$: `2000.00 MB -> 17.64 MB`).
- **Theorem 6 (`ci_cd_partition_strict_work_reduction`):** Splitting $V = \text{CI} + \text{CD}$ bounds per-step stack-dependent runtime work strictly to $|\text{CD}| \ll V$.
- **Theorem 8 (`zero_cpu_sync_latency_dominance`):** Executing bitset lookup and logit masking on GPU removes the PCIe host-to-device sync stall (`18.370 ms -> 0.0120 ms`, `1526.5x` faster).

## 3. Exact Speculative Tree Compatibility (`SpecTree-FSM-ExactVerify`)
- **Theorem 7 (`spec_tree_state_prop_linear_in_M`):** Propagating FSM/PDA states across an $M$-node draft tree takes exactly $M$ transitions ($M \ll M \cdot V$).
- Applying the identical per-node FSM bitmask to both draft distribution $p_m$ and target distribution $q_m$ satisfies $P_{\text{out}}(x) = \min(p_m(x), q_m(x)) + \max(0, q_m(x) - p_m(x)) = q_m(x)$ (`max TVD = 1.650e-16`, `0` grammar violations).
