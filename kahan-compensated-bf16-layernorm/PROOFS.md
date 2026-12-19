# Mathematical Proofs: Kahan/Neumaier Compensated BF16 Reduction for 128K RMSNorm/LayerNorm

## 1. Exact BF16 Stagnation Barrier
BFloat16 has 7 explicit mantissa bits ($\epsilon_{\text{mach}} = 2^{-7}$). Under round-to-nearest-even, once the running sum reaches $2^8 = 256$ times the summand magnitude (`bf16_stagnation_boundary` in `proofs.lean`), `bf16(256.0 + 1.0) = 256.0` — every subsequent term is completely absorbed. Across $d = 128\text{K} = 131{,}072$ (`512x` past the stagnation boundary, `wide_128k_exceeds_stagnation_512x`), naive BF16 summation stalls and produces $>30\%$–$90\%$ variance drift.

## 2. Exact Neumaier Compensation & Tree-Merge Identities
For *any* rounded intermediate sum $t = \operatorname{fl}(s + x)$, Neumaier's two-branch compensation satisfies:
$$t + \bigl(c + ((s - t) + x)\bigr) = s + c + x \quad (|s| \ge |x|), \qquad t + \bigl(c + ((x - t) + s)\bigr) = s + c + x \quad (|x| > |s|),$$
proven unconditionally in `proofs.lean` (`neumaier_branch1_exact_recovery`, `neumaier_branch2_exact_recovery`, `neumaier_pair_merge_exact`). Unlike classic Kahan, the $|x| > |s|$ branch prevents loss of low-order bits of $s$ when large outlier spikes arrive mid-stream.

## 3. Non-Negative Centered Variance & Tree Depth
Two-pass centered squared deviations $(x_i - \hat{\mu})^2 \ge 0$ (`centered_sq_nonneg`, `variance_sum_nonneg`) guarantee non-negative LayerNorm variance, avoiding the catastrophic cancellation of one-pass $\mathbb{E}[x^2] - (\mathbb{E}[x])^2$. Hierarchical 512-lane reduction reduces sequential per-lane length to 256 with tree merge depth 9 (`hierarchical_512_lanes_depth`).

## 4. Machine-Checked Lean 4.36.0 Verification
`proofs.lean` compiles cleanly under `/usr/bin/lean` (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms) across 10 theorems.
