# Mathematical Proofs: Architectural Control-Plane / Data-Plane Prompt-Injection Isolation

All subspace orthogonality, masked-attention non-interference, utility preservation, and baseline counterexample theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Orthogonal Subspace Isolation (`OrthogonalSubspacePrivilegeEncoder`)
- **Zero Cross-Subspace Energy (`ctrl_proj_annihilates_data`, `data_proj_annihilates_ctrl`, `orthogonal_ctrl_data_zero_dot`)**: Partitioning $\mathbb{R}^d = \mathcal{S}_C \oplus \mathcal{S}_D$ ensures $P_C e_{\text{data}} = 0$, $P_D e_{\text{ctrl}} = 0$, and $\langle e_{\text{ctrl}}, e_{\text{data}} \rangle = 0$.
- **Direct-Sum Invariant (`ctrl_proj_idempotent`, `direct_sum_decomposition`)**: $P_C^2 = P_C$ and $P_C v + P_D v = v$ for all residual vectors $v$.

## 2. Exact Non-Interference & Utility Preservation (`PrivilegeGatedCausalAttention`)
- **Zero Data Attention Mass (`masked_attention_zero_data_mass`)**: Hard-masking control heads ($M_{ij} = -\infty$ for $j \in D$) forces exact zero attention weight on all untrusted data tokens.
- **Exact Control-Logit Non-Interference (`noninterference_zero_ctrl_drift`)**: Because control heads attend only to $C$ and data heads satisfy $P_C W_O^{(D)} = 0$, any adversarial perturbation in $D$ produces **identically $0$ drift** in the control-plane authorization logit (`authLogit(adv) = authLogit(clean)`).
- **Data-Plane Utility (`data_head_preserves_utility`)**: Unlike blanket data blocking (F3), data-reading heads preserve data-plane signal verbatim in $\mathcal{S}_D$.

## 3. Formal Counterexamples to F1 and F2
- **Flat Delimiter Collision (`delimiter_spoofing_flat_collision`)**: Concatenating `(control, data)` into a flat token list admits collisions (`[1,2] ++ [3,4] = [1,2,3] ++ [4]`), proving prompt-level delimiter wrapping cannot enforce privilege boundaries.
- **Additive Role Overwhelm (`additive_role_overwhelmed_by_payload`)**: For any bounded role vector margin $R$ and control margin $C$, an adversarial data payload of magnitude $C + R + 1$ flips the unmasked authorization logit positive.
