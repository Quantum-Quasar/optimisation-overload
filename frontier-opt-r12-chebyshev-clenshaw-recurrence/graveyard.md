# Graveyard of Failed & Suboptimal Approaches

## 1. Converting Chebyshev Series to Monomial Power Basis (`T_k -> sum a_j x^j`)
- **What fails:** Expanding $\sum_{k=0}^n c_k T_k(x)$ into monomial coefficients $\sum_{j=0}^n a_j x^j$ and evaluating with Horner's method causes catastrophic floating-point cancellation for $n \ge 40$.
- **Why it fails:** The leading coefficient of $T_k(x)$ grows exponentially as $2^{k-1}$ (proved in `proofs.lean`: `monomial_lead_coeff_doubles`), and interior binomial-weighted alternating coefficients grow even faster—reaching $\max |a_j| \approx 1.30 \times 10^{17}$ at $n = 50$ and $6.66 \times 10^{20}$ at $n = 60$. Because IEEE-754 `float64` carries only ~15.95 decimal digits ($2^{-53} \approx 1.11 \times 10^{-16}$), subtracting alternating terms of magnitude $10^{17}$ to recover an $O(1)$ function value obliterates all mantissa bits.
- **Measured failure (`sim.py`):**
  - $n = 40$: Monomial error $= 6.35 \times 10^{-3}$ vs Clenshaw $2.04 \times 10^{-14}$ ($3.11 \times 10^{11}\times$ worse).
  - $n = 50$: Monomial error $= 21.23$ (complete numerical garbage) vs Clenshaw $1.01 \times 10^{-13}$ (**$2.10 \times 10^{14}\times$ worse**).
  - $n = 60$: Monomial error $= 2.81 \times 10^{5}$ vs Clenshaw $1.19 \times 10^{-13}$ (**$2.36 \times 10^{18}\times$ worse**).

## 2. Naive Per-Term $O(n^2)$ Recomputation of $T_k(x)$
- **What fails:** Evaluating each $T_k(x)$ independently via the 3-term recurrence from $T_0, T_1$ for each $k = 0, \dots, n$ performs $\sum_{k=0}^n O(k) = \Theta(n^2)$ multiplications (`1,276` mults at $n = 50$ and `1,831` mults at $n = 60$, vs exact `50` and `60` mults for backward Clenshaw—proved in `clenshaw_linear_dominates_quadratic`).
- **Secondary trap (Forward Basis Storage):** Caching the entire basis `[T_0(x), ..., T_n(x)]` reduces flops to $O(n)$ but requires $O(n)$ workspace (`n + 1` vectors or matrices). For GNN feature tensors $X \in \mathbb{R}^{N \times F}$, storing $K + 1$ Chebyshev basis matrices multiplies activation memory by $(K + 1)\times$, whereas backward Clenshaw needs only `2` working buffers (`B1, B2` — $O(1)$ extra memory).

## 3. Dense $O(N^3)$ Laplacian Eigendecomposition for Spectral GNNs
- **What fails:** Computing spectral graph convolutions $g_\theta(\tilde{L}) X = U g_\theta(\Lambda) U^\top X$ via full symmetric eigendecomposition `eigh(L_tilde)` costs $O(N^3)$ compute and $O(N^2)$ dense memory for the eigenvector matrix $U$, making graphs with $N \ge 10^4$ intractable.
- **Why Clenshaw ChebNet wins:** Evaluating $g_\theta(\tilde{L}) X = \sum_{k=0}^K \theta_k T_k(\tilde{L}) X$ directly via backward matrix-vector Clenshaw executes exactly $K$ sparse matrix-matrix products (`L_csr @ B1`) in $O(K |E| F)$ flops with zero eigendecomposition, matching the dense eigendecomposition oracle to `< 1e-14` (`9.22e-15` at $N=600, K=15$) while delivering **~20×** wall-clock speedup even at $N = 600$ (and orders of magnitude more as $N$ grows).
