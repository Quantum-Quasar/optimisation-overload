# GPTQ / OBQ via Cholesky-Factored Blockwise Hessian Error Compensation

Inspired by [`IST-DASLab/gptq`](https://github.com/IST-DASLab/gptq) (Frantar et al., ICLR 2023). Replaces naive Round-To-Nearest (RTN) quantization with exact second-order layerwise Hessian error compensation:
$$\Delta W_{:, q+1:} = -\frac{w_q - \operatorname{quant}(w_q)}{U_{qq}} U_{q, q+1:}, \qquad U^T U = H^{-1} = (2 X X^T + \lambda I)^{-1}$$
combining three algorithmic breakthroughs:
1. **Single Shared Cholesky Factor (`O(d_col^3)`):** Computing upper-triangular `U = cholesky(H^{-1}, upper=True)` once across all `d_row` rows encodes every sequential Schur-complement inverse update, collapsing OBQ's `O(d_row · d_col^3)` to `O(d_col^3 + d_row · d_col^2)` (`128×` fewer ops at `d = 256`).
2. **Lazy Blockwise BLAS-3 Updates (`B = 64`):** Accumulates column errors inside a block and applies one `Err_blk @ U[i1:i2, i2:]` GEMM to all remaining columns — mathematically identical (`0.00e+00` diff) to sequential updates with **`4.12×` wall-clock speedup** at `d = 512`.
3. **Hessian Damping & Act-Order (`desc_act`):** `lambda = 0.01 * mean(diag(H))` prevents Cholesky failure on rank-deficient activations, and quantizing highest-curvature columns first further cuts output MSE.

## Verified Quantization Benchmarks (`sim.py` — `d_in = 256, d_out = 256, N_calib = 1024, B = 64`)

| Precision | RTN Output MSE | GPTQ MSE (vs RTN) | Act-Order GPTQ MSE (vs RTN) | `\|Q_blk - Q_seq\|` |
| ---: | ---: | ---: | ---: | ---: |
| **4-bit** | `2.613e-02` | `3.733e-03` (**`7.00×`**) | `3.418e-03` (**`7.64×`**) | **`0.00e+00`** |
| **3-bit** | `1.156e-01` | `1.715e-02` (**`6.74×`**) | `1.574e-02` (**`7.34×`**) | **`0.00e+00`** |

- **Blocked BLAS-3 Wall-Clock Speedup (`d_in = 512, d_out = 512, B = 64`):** Sequential `449.9 ms` → Blocked `109.3 ms` (**`4.12×` speedup**, `|Q_blk - Q_seq| < 1e-11`).

## Lean 4 Formal Theorem Inventory (`proofs.lean` — Pure `Init`, 13 Theorems)

1. `quad2d_obq_exact_decomposition` — Exact 2×2 Hessian completion-of-the-square identity.
2. `obq_2d_lagrange_minimality` — Exact OBQ/GPTQ Lagrange-multiplier lower bound `(a c - b^2) e^2`.
3. `obq_2d_exact_min_loss_achieved` — Exact minimum loss achieved at `c · d2 = -b · e`.
4. `gptq_strictly_dominates_rtn` — Strict dominance of GPTQ over RTN whenever `b ≠ 0` and `e ≠ 0`.
5. `gptq_equals_rtn_when_diagonal` — Exact equivalence when `H` is diagonal (`b = 0`).
6. `cholesky_schur_complement_step` — Exact Cholesky-Schur complement elimination identity.
7. `lazy_blockwise_equals_sequential` — Inductive proof that lazy blockwise updates equal sequential per-column updates.
8. `blockwise_two_block_associativity` — Associativity across consecutive blocks `b1 ++ b2`.
9. `damping_restores_strict_pd_diagonal` — `h_ii + damp > 0` for `damp > 0`.
10. `obq_vs_gptq_128x_collapse_at_256` — Concrete `128×` op collapse at `d_row = d_col = 256`.
11. `obq_vs_gptq_general_square_collapse` — General `2 d^3 < d^4` collapse for `d ≥ 3`.
12. `shared_cholesky_exact_savings` — Shared Cholesky saves exactly `(d_row - 1) · d_col^3` ops.
13. `obq_loss_antitone_in_hinv_diag` — Single-step loss monotonicity in inverse-Hessian diagonal `[H^{-1}]_{qq}`.

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
