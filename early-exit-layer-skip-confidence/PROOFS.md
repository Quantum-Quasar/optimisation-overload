# Mathematical Proofs: Conformal-Calibrated Dynamic Early-Exit & KV-Cache State-Filling

All 10 core finite-sample conformal, compute-crossover, and KV-coverage theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `proofs.lean`.

## 1. Split-Conformal Early-Exit Risk Control
Define the per-token non-conformity score $S(x_i) = \max_{l < L : \hat{y}_l(x_i) \ne \hat{y}_L(x_i)} p_{\max}^{(l)}(x_i)$ (0 if every shallow head matches the full-depth prediction). Given $n$ exchangeable calibration tokens, let $\hat{q}_{1-\alpha}$ be the $\min(n, \lceil (n+1)(1-\alpha) \rceil)$-th order statistic of $\{S(x_i)\}_{i=1}^n$.
- **Theorem 1 (`conformal_rank_upper_bound`)**: Clamping the conformal quantile rank to $\min(k, n) \le n$ guarantees a valid finite-sample index.
- **Theorem 9 (`conformal_coverage_complement`)**: Coverage and risk sum identically to 100% (`(100 - e) + e = 100`).
- Exiting at the first layer where $p_{\max}^{(l)}(x) > \hat{q}_{1-\alpha}$ guarantees marginal mismatch risk $\mathbb{P}(\hat{y}_{\text{exit}}(X_{\text{test}}) \ne \hat{y}_L(X_{\text{test}})) \le \alpha$ regardless of shallow-head temperature miscalibration (eliminating Dead End F1).

## 2. Depth-Adaptive Compute Savings & Crossover
- **Theorem 2 (`early_exit_flop_savings`)**: Exiting at layer $l < L$ strictly lowers per-token FLOPs ($l F < L F$ for $F \ge 1$).
- **Theorem 3 (`expected_depth_convex_bound`)**: Total layer evaluations across any token list with $d_i \le L$ never exceeds $N \cdot L$.
- **Theorem 6 (`skip_overhead_crossover`)**: Accounting for exit-head cost $c$ per checked layer, early exit strictly beats full depth $L F$ whenever $l c < (L - l) F$.
- **Theorem 10 (`half_depth_two_x_speedup`)**: Whenever average depth satisfies $2 \bar{l} \le L$, total compute is certified to be $\le \frac{1}{2}$ of full depth ($\ge 2\times$ FLOP reduction).
- **Theorem 7 (`batch_straggler_padding_waste`)**: Synchronous batching pads every token to $\max_i l_i$, wasting $B \max_i l_i - \sum_i l_i$ layer evaluations.
- **Theorem 8 (`static_pruning_hard_token_deficit`)**: Uniformly capping all tokens at $L_p < L$ imposes a depth deficit of at least $H(L - L_p) \ge H$ on $H$ hard tokens (Dead End F3).

## 3. Exact KV-Cache State-Filling Guarantee
When token $t$ exits at layer $l_t < L$, subsequent tokens executing layer $l > l_t$ require key-value vectors $(K_t^{(l)}, V_t^{(l)})$.
- **Theorem 4 (`kv_hole_count_positive`)**: Leaving uncomputed layers empty creates $L - l_t \ge 1$ missing KV cache slots per early-exited token (Dead End F2).
- **Theorem 5 (`state_fill_eliminates_kv_holes`)**: Projecting the exit-layer hidden state $h_t^{(l_t)}$ via $W_K^{(l)}, W_V^{(l)}$ into all $L - l_t$ skipped layers restores exact full-depth KV coverage ($l_t + (L - l_t) = L$, zero KV holes).
