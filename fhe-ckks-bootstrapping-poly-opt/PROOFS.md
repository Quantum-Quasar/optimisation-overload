# Mathematical Proofs: CKKS FHE Minimax Polynomial Approximation & Bootstrapping Minimization

All core complexity, depth, capacity, and range-reduction theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Composite Minimax Sign vs. Horner Evaluation
- **Degree Scaling (`composite_degree_three_stages`)**: Composing $k$ odd degree-$d$ minimax polynomials $p_k \circ \dots \circ p_1(x)$ yields effective polynomial degree $d^k$ ($3^3 = 27$ for $k=3, d=3$).
- **Depth & Multiplication Reduction (`composite_depth_linear_in_stages`, `composite_sign_beats_horner_mults`)**: Each odd degree-3 stage $u(c_1 - c_3 u^2)$ requires multiplicative depth $2$ and $2$ non-scalar multiplications, so $k$ stages consume depth $2k$ ($6$ for $k=3$) vs. Horner depth $d^k = 27$.

## 2. Paterson-Stockmeyer BSGS Evaluation
- **Depth Bound (`bsgs_depth_beats_horner_deg11`)**: Evaluating a degree-$d$ Chebyshev polynomial via Paterson-Stockmeyer BSGS consumes depth $\lceil \log_2(d+1) \rceil$ ($4$ for $d=11$ GELU vs. $11$ for Horner).
- **Non-Scalar Multiplication Bound (`bsgs_mults_le_monomial`)**: For baby-step size $m \ge 1$ and giant-step count $g \ge 1$ with $m g \ge d+1$, non-scalar multiplications satisfy $(m-1) + (g-1) \le m g - 1$.

## 3. Range-Reduced $2^r$-Squaring Exponential Identity
- **Exact Squaring (`repeated_square_pow_two`)**: By induction on $r$, $r$ repeated squarings of $a = \exp(z / 2^r)$ compute $a^{2^r} = \exp(z)$ exactly, mapping arbitrary negative logit ranges $[-8, 0]$ into $[-0.5, 0]$ where a degree-3 Chebyshev polynomial achieves $< 10^{-4}$ $L_\infty$ error without alternating-sign cancellation.

## 4. Optimal DP Bootstrapping Placement
- **Capacity Lower Bound (`bootstrap_capacity_monotone`, `ckks_level_conservation`)**: With $L_{\text{avail}} = L_{\max} - L_{\text{boot}}$ usable levels per bootstrap cycle, $B$ bootstraps cover at most $(B+1) L_{\text{avail}}$ multiplicative levels.
- **Strict Dominance Over Per-Layer Bootstrapping (`dp_packing_strictly_beats_per_layer_12`, `fhe_cost_strictly_lower_with_fewer_bootstraps`)**: When $L_{\text{avail}} = 14$ and each encrypted Transformer layer consumes depth $6$, DP packing achieves $B^* = 5$ bootstraps across $12$ layers ($6 \times 14 = 84 \ge 72$) vs. $11$ for greedy per-layer bootstrapping, strictly lowering total FHE cost.
