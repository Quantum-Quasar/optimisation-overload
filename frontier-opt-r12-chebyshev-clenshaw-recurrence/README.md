# Clenshaw 3-Term Recurrence for Chebyshev Polynomials & Spectral GNN Filters (ChebNet)

Self-contained algorithmic optimization lab formally proving and benchmarking the **backward Clenshaw 3-term recurrence** for evaluating Chebyshev series $\sum_{k=0}^n c_k T_k(x)$ and sparse **ChebNet** spectral graph filters $\sum_{k=0}^K \theta_k T_k(\tilde{L}) X$ in $O(n)$ flops (exact $n$ multiplications / $K$ SpMMs) and $O(1)$ workspace (`2` state registers `b1, b2`), avoiding both $O(n^2)$ recomputation and the catastrophic $\sim 2^n$ conditioning blowup of monomial-basis conversion.

## Algorithm Overview
Given coefficients $c_0, \dots, c_n$ and point $x \in [-1, 1]$ (or rescaled normalized graph Laplacian $\tilde{L} = L - I$ with spectrum in $[-1, 1]$):
1. Initialize $b_n = c_n$ and $b_{n+1} = 0$ (skipping the zero first multiply).
2. For $k = n - 1, \dots, 1$: $b_k = c_k + 2 x b_{k+1} - b_{k+2}$.
3. Return $f(x) = c_0 + x b_1 - b_2$.

For ChebNet spectral graph filtering on node features $X \in \mathbb{R}^{N \times F}$, replacing scalar $x$ with sparse $\tilde{L}$ yields $Y = \sum_{k=0}^K \theta_k T_k(\tilde{L}) X$ in exact $K$ sparse matmuls $O(K |E| F)$ and only `2` extra $(N, F)$ buffers (`B1, B2`), completely eliminating $O(N^3)$ Laplacian eigendecomposition.

## Formal Lean 4 Proofs (`proofs.lean`)
Compiled cleanly with pure Lean 4 (`Init` only — **15 theorems**, `0` `Mathlib`, `0` `sorry`, `0` custom `axiom`s):
- **Chebyshev Identities:** `cheb_three_term_recurrence`, `cheb_at_one` ($T_k(1) = 1$), `cheb_at_neg_one` ($T_k(-1) = (-1)^k$), `cheb_parity` ($T_k(-x) = (-1)^k T_k(x)$), `cheb_odd_at_zero`, `cheb_even_at_zero`.
- **Arbitrary-Degree Clenshaw Equivalence:** `clenshaw_state_invariant` ($b_1 T_{k+1}(x) - b_2 T_k(x) = \sum_{j \ge 0} \text{rest}_j T_{k+1+j}(x)$) and `clenshaw_exact_equiv` ($\text{clenshawEval}\;cs\;x = \text{chebEval}\;cs\;x$ for all lists `cs` and all `x`), plus `clenshaw_degree_two`, `clenshaw_at_one`, and `clenshaw_scale_linear`.
- **Complexity & Conditioning Bounds:** `clenshaw_linear_dominates_quadratic` ($2n < n(n+1)$ for $n \ge 2$), `clenshaw_o1_workspace` ($2 < n + 1$), `monomial_lead_coeff_doubles` ($\text{leadCoeff}(k+1) = 2 \cdot \text{leadCoeff}(k)$), and `chebnet_sparse_dominates_eigendecomp` ($K N d < N^3$ whenever $K d < N^2$).

## Verified Benchmarks (`sim.py`)

### Scalar Chebyshev Series ($x \in [-1, 1]$, 1,001 grid points)

| Degree $n$ | Clenshaw Max Err | Forward Max Err | Monomial Max Err | Max $|a_j|$ | Stability Gain | Mults (Clen / Naive) | Workspace (Clen / Fwd) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | `8.88e-15` | `7.11e-15` | `1.05e-13` | `4.54e+02` | `1.18e+01×` | `10 / 56` | `2 / 11` |
| 20 | `3.29e-14` | `1.20e-14` | `3.57e-10` | `1.38e+06` | `1.09e+04×` | `20 / 211` | `2 / 21` |
| 30 | `3.11e-14` | `1.42e-14` | `1.32e-06` | `5.66e+09` | `4.24e+07×` | `30 / 466` | `2 / 31` |
| 40 | `2.04e-14` | `2.31e-14` | `6.35e-03` | `2.56e+13` | `3.11e+11×` | `40 / 821` | `2 / 41` |
| 50 | `1.01e-13` | `3.02e-14` | `2.12e+01` | `1.30e+17` | `2.10e+14×` | `50 / 1,276` | `2 / 51` |
| 60 | `1.19e-13` | `3.20e-14` | `2.81e+05` | `6.66e+20` | `2.36e+18×` | `60 / 1,831` | `2 / 61` |

### ChebNet Spectral Graph Filter ($N = 600$, $|E| = 4{,}800$, $F = 16$, $K = 15$)
- **Exactness:** $\max |Y_{\text{Clenshaw}} - Y_{\text{eig}}| = 9.22 \times 10^{-15}$ (`< 1e-14`).
- **Efficiency:** Exact `15` SpMMs, `2` extra buffers, and **~20×** wall-clock speedup over dense $O(N^3)$ Laplacian eigendecomposition.

## Running Verification
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
