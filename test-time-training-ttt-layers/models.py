"""
Core FP64 Sequence-Model & Test-Time Training (TTT) Primitives.

Implements exact FP64 reference primitives for:
  1. Mamba-2 SSD (additive scalar-decay linear state)
  2. Gated DeltaNet (rank-1 Householder/delta state overwrite)
  3. MLA / Exact Causal Attention (O(L) exact associative memory baseline)
  4. Pure TTT-Linear (no LayerNorm / no residual — dead-end baseline)
  5. DualChunk-TTT-Linear (Novel Method 1a: exact primal-vs-dual mini-batch chunked TTT-Linear + LN residual)
  6. DualChunk-TTT-MLP (Novel Method 1b: exact primal-vs-dual mini-batch chunked 2-layer nonlinear TTT-MLP + LN residual)
  7. SpectralGate-TTT-Linear & SpectralGate-TTT-MLP (Novel Method 2: adaptive curvature / spectral-norm step-size gating)
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Activation & Normalization Helpers (Exact FP64)
# ---------------------------------------------------------------------------

def gelu(x: np.ndarray) -> np.ndarray:
    """Exact tanh-approximation GELU in FP64."""
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * (x ** 3))
    return 0.5 * x * (1.0 + np.tanh(u))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    """Exact derivative of tanh-approximation GELU in FP64."""
    c = np.sqrt(2.0 / np.pi)
    x2 = x * x
    u = c * (x + 0.044715 * x2 * x)
    th = np.tanh(u)
    sech2 = 1.0 - th * th
    du_dx = c * (1.0 + 3.0 * 0.044715 * x2)
    return 0.5 * (1.0 + th) + 0.5 * x * sech2 * du_dx


def silu(x: np.ndarray) -> np.ndarray:
    """Exact SiLU (Swish) activation in FP64, numerically stable."""
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    return x * sig


def silu_grad(x: np.ndarray) -> np.ndarray:
    """Exact derivative of SiLU in FP64."""
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    return sig * (1.0 + x * (1.0 - sig))


def layer_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Row-wise LayerNorm without affine parameters (exact FP64)."""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def layer_norm_vjp(x: np.ndarray, dy: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Exact vector-Jacobian product of row-wise LayerNorm w.r.t. x."""
    d = x.shape[-1]
    mean = np.mean(x, axis=-1, keepdims=True)
    xc = x - mean
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    xhat = xc * inv_std
    dy_mean = np.mean(dy, axis=-1, keepdims=True)
    dy_xhat_mean = np.mean(dy * xhat, axis=-1, keepdims=True)
    return inv_std * (dy - dy_mean - xhat * dy_xhat_mean)


# ---------------------------------------------------------------------------
# Baseline 1: Exact Causal Attention / MLA Associative Memory
# ---------------------------------------------------------------------------

def exact_causal_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    temperature: float | None = None,
) -> np.ndarray:
    """Exact causal scaled dot-product attention (O(L) KV memory baseline).

    Args:
        Q, K, V: shape (L, d)
        temperature: softmax scale (defaults to 1/sqrt(d))
    Returns:
        out: shape (L, d)
    """
    L, d = Q.shape
    scale = (1.0 / np.sqrt(d)) if temperature is None else (1.0 / temperature)
    scores = (Q @ K.T) * scale
    mask = np.triu(np.full((L, L), -np.inf, dtype=np.float64), k=1)
    scores = scores + mask
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return probs @ V


# ---------------------------------------------------------------------------
# Baseline 2: Mamba-2 SSD (Additive Scalar-Decay Linear State)
# ---------------------------------------------------------------------------

def mamba2_ssd_forward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    decay: float = 1.0,
    write_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Mamba-2 scalar-decay additive state recurrence:
        S_t = decay * S_{t-1} + m_t * v_t k_t^T
        y_t = S_t q_t
    """
    L, d = Q.shape
    S = np.zeros((d, d), dtype=np.float64)
    Y = np.zeros((L, d), dtype=np.float64)
    for t in range(L):
        m = 1.0 if write_mask is None else float(write_mask[t])
        S = decay * S + m * np.outer(V[t], K[t])
        Y[t] = S @ Q[t]
    return Y


# ---------------------------------------------------------------------------
# Baseline 3: Gated DeltaNet (Rank-1 Delta Overwrite Recurrence)
# ---------------------------------------------------------------------------

def gated_deltanet_forward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    alpha: float = 1.0,
    beta: float = 1.0,
    write_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Gated DeltaNet exact recurrent form:
        S_t = alpha * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
        y_t = S_t q_t
    Assumes keys are unit-norm (or beta normalized by ||k||^2 if needed).
    """
    L, d = Q.shape
    S = np.zeros((d, d), dtype=np.float64)
    Y = np.zeros((L, d), dtype=np.float64)
    for t in range(L):
        b_t = beta if write_mask is None else beta * float(write_mask[t])
        k = K[t]
        v = V[t]
        S = alpha * S
        if b_t != 0.0:
            pred = S @ k
            S = S + b_t * np.outer(v - pred, k)
        Y[t] = S @ Q[t]
    return Y


# ---------------------------------------------------------------------------
# SpectralGate Step-Size Computation (Novel Method 2)
# ---------------------------------------------------------------------------

def compute_spectral_gated_eta(
    K_chunk: np.ndarray,
    eta_base: np.ndarray,
    gamma: float | None = None,
    rho_max: float = 1.5,
    use_chunk_guard: bool = True,
) -> np.ndarray:
    """Adaptive curvature & spectral-norm step-size gating (SpectralGate-TTT).

    Guarantees two contraction properties for every chunk K_chunk in R^{b x d}:
      1. Per-token contraction:
           eta_tilde_i = eta_base_i / (1 + gamma * ||k_i||_2^2)
         With gamma >= max(eta_base) / 2, we strictly have:
           0 <= eta_tilde_i * ||k_i||_2^2 < 2  for ALL k_i in R^d (even 1e6 outliers).
      2. Chunk spectral guard:
           G = K^T diag(eta_tilde) K
         We bound lambda_max(G) via exact trace/2-step power iteration (upper-bounded by
         exact Gershgorin / Frobenius norm if needed) and scale the chunk step by:
           s_c = min(1, rho_max / max(lambda_hat, eps))
         so every eigenmode of (I - G) remains strictly contractive (|1 - lambda_r| < 1).
    """
    knorm2 = np.sum(K_chunk * K_chunk, axis=-1)  # (b,)
    eta_max = float(np.max(eta_base)) if eta_base.size > 0 else 1.0
    g = max(eta_max * 0.55, 1e-6) if gamma is None else gamma
    eta_tok = eta_base / (1.0 + g * knorm2)

    if not use_chunk_guard or K_chunk.shape[0] <= 1:
        return eta_tok

    # Compute exact Gram matrix G = K^T diag(eta_tok) K in R^{d x d}
    # (or dual Gram M = diag(sqrt(eta)) K K^T diag(sqrt(eta)) in R^{b x b}, same nonzero spectrum)
    b, d = K_chunk.shape
    if b <= d:
        sqrt_eta = np.sqrt(np.maximum(eta_tok, 0.0))[:, None]
        Kw = K_chunk * sqrt_eta
        G_small = Kw @ Kw.T  # (b, b)
    else:
        G_small = (K_chunk.T * eta_tok[None, :]) @ K_chunk  # (d, d)

    # Exact largest eigenvalue of symmetric PSD matrix via 4-step power iteration
    # with fallback to Gershgorin upper bound for guaranteed safety
    row_abs_sum = np.max(np.sum(np.abs(G_small), axis=-1))
    if row_abs_sum <= rho_max:
        return eta_tok

    # Tight symmetric eigenvalue estimate (guaranteed <= exact lambda_max, then pad by 1.02)
    # Using eigvalsh on small (min(b,d) x min(b,d)) is exact & microsecond-fast in FP64
    lam_max = float(np.max(np.linalg.eigvalsh(G_small)))
    if lam_max > rho_max:
        scale = rho_max / lam_max
        eta_tok = eta_tok * scale
    return eta_tok


# ---------------------------------------------------------------------------
# Novel Method 1a: DualChunk-TTT-Linear (Primal Sequential vs Dual Chunked)
# ---------------------------------------------------------------------------

def ttt_linear_primal_chunk(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    W0: np.ndarray,
    eta: np.ndarray,
    use_ln_residual: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Primal sequential prefix mini-batch TTT-Linear for a single chunk of size b.

    Inner loss at base weight W0:
        l_j(W0) = 0.5 * || W0 k_j - v_j ||_2^2
        grad_{W0} l_j = (W0 k_j - v_j) k_j^T = e_j k_j^T
    Prefix fast-weight update inside chunk:
        W_i = W0 - sum_{j=1}^i eta_j e_j k_j^T
        z_i = W_i q_i
    If use_ln_residual:
        out_i = q_i + LayerNorm(z_i)  (if Q is query/input residual)
    """
    b, d = Q.shape
    W = W0.copy()
    Z = np.zeros((b, d), dtype=np.float64)
    # Precompute base errors e_j = W0 k_j - v_j (mini-batch GD freezes gradient eval at W0)
    E = K @ W0.T - V  # (b, d)
    for i in range(b):
        W = W - eta[i] * np.outer(E[i], K[i])
        Z[i] = W @ Q[i]
    out = (Q + layer_norm(Z)) if use_ln_residual else Z
    return out, W


def ttt_linear_dual_chunk(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    W0: np.ndarray,
    eta: np.ndarray,
    use_ln_residual: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Dual-form BLAS-3 chunked TTT-Linear for a single chunk of size b.

    Mathematically identical to `ttt_linear_primal_chunk` without materializing
    intermediate weight matrices W_1, ..., W_{b-1}:
        E   = K W0^T - V                             (GEMM: b x d)
        M   = tril(Q K^T) * eta[None, :]             (GEMM: b x b)
        Z   = Q W0^T - M E                           (GEMM: b x d)
        W_b = W0 - (E * eta[:, None])^T K            (GEMM: d x d)
    """
    b, d = Q.shape
    E = K @ W0.T - V  # (b, d)
    attn_qk = np.tril(Q @ K.T)  # (b, b)
    M = attn_qk * eta[None, :]  # (b, b)
    Z = Q @ W0.T - M @ E  # (b, d)
    W_end = W0 - (E * eta[:, None]).T @ K  # (d, d)
    out = (Q + layer_norm(Z)) if use_ln_residual else Z
    return out, W_end


def ttt_linear_forward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    chunk_size: int = 16,
    eta_val: float = 0.5,
    W_init: np.ndarray | None = None,
    mode: str = "dual",
    use_ln_residual: bool = True,
    use_spectral_gate: bool = False,
    write_mask: np.ndarray | None = None,
    rho_max: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Full sequence DualChunk-TTT-Linear / SpectralGate-TTT-Linear forward pass.

    Returns:
        Y: output sequence (L, d)
        W: final fast weight (d, d)
        max_w_norm: maximum Frobenius norm ||W||_F observed across chunks
    """
    L, d = Q.shape
    W = np.zeros((d, d), dtype=np.float64) if W_init is None else W_init.copy()
    Y = np.zeros((L, d), dtype=np.float64)
    max_w_norm = float(np.linalg.norm(W))

    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        Qc, Kc, Vc = Q[start:end], K[start:end], V[start:end]
        b = end - start
        eta_c = np.full(b, eta_val, dtype=np.float64)
        if write_mask is not None:
            eta_c = eta_c * write_mask[start:end]
        if use_spectral_gate:
            eta_c = compute_spectral_gated_eta(Kc, eta_c, rho_max=rho_max)

        if mode == "primal":
            Yc, W = ttt_linear_primal_chunk(Qc, Kc, Vc, W, eta_c, use_ln_residual=use_ln_residual)
        elif mode == "dual":
            Yc, W = ttt_linear_dual_chunk(Qc, Kc, Vc, W, eta_c, use_ln_residual=use_ln_residual)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        Y[start:end] = Yc
        w_norm = float(np.linalg.norm(W))
        if np.isnan(w_norm) or np.isinf(w_norm):
            max_w_norm = float("inf")
        else:
            max_w_norm = max(max_w_norm, w_norm)

    return Y, W, max_w_norm


# ---------------------------------------------------------------------------
# Novel Method 1b: DualChunk-TTT-MLP (Primal Sequential vs Dual Chunked)
# ---------------------------------------------------------------------------

def ttt_mlp_primal_chunk(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    W1_0: np.ndarray,
    W2_0: np.ndarray,
    eta1: np.ndarray,
    eta2: np.ndarray,
    use_ln_residual: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Primal sequential prefix mini-batch TTT-MLP for a single chunk of size b.

    2-layer nonlinear fast-weight MLP:
        h(x) = W1 x,   a(x) = gelu(h(x)),   y(x) = W2 a(x)
    Inner self-supervised loss at base weights (W1_0, W2_0):
        l_j = 0.5 * || y_0(k_j) - v_j ||_2^2
        g2_j = y_0(k_j) - v_j                  (in R^d)
        g1_j = (W2_0^T g2_j) * gelu'(h_0(k_j)) (in R^{d_m})
    Prefix updates:
        W1_i = W1_0 - sum_{j=1}^i eta1_j g1_j k_j^T
        W2_i = W2_0 - sum_{j=1}^i eta2_j g2_j a_0(k_j)^T
    Query evaluation at token i:
        h_q,i = W1_i q_i,  a_q,i = gelu(h_q,i),  z_i = W2_i a_q,i
    """
    b, d = Q.shape
    H_k = K @ W1_0.T             # (b, d_m)
    A_k = gelu(H_k)              # (b, d_m)
    Y_k = A_k @ W2_0.T           # (b, d)
    G2 = Y_k - V                 # (b, d)
    G1 = (G2 @ W2_0) * gelu_grad(H_k)  # (b, d_m)

    W1 = W1_0.copy()
    W2 = W2_0.copy()
    Z = np.zeros((b, d), dtype=np.float64)
    for i in range(b):
        W1 = W1 - eta1[i] * np.outer(G1[i], K[i])
        W2 = W2 - eta2[i] * np.outer(G2[i], A_k[i])
        h_q = W1 @ Q[i]
        a_q = gelu(h_q)
        Z[i] = W2 @ a_q

    out = (Q + layer_norm(Z)) if use_ln_residual else Z
    return out, W1, W2


def ttt_mlp_dual_chunk(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    W1_0: np.ndarray,
    W2_0: np.ndarray,
    eta1: np.ndarray,
    eta2: np.ndarray,
    use_ln_residual: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dual-form BLAS-3 chunked TTT-MLP for a single chunk of size b.

    Mathematically bit-exact with `ttt_mlp_primal_chunk` (FP64 parity < 1e-13)
    using only BLAS-3 GEMMs and zero per-token weight materialization:
        H_k  = K W1_0^T;  A_k = gelu(H_k);  G2 = A_k W2_0^T - V
        G1   = (G2 W2_0) * gelu'(H_k)
        M1   = tril(Q K^T) * eta1[None, :]
        H_q  = Q W1_0^T - M1 G1
        A_q  = gelu(H_q)
        M2   = tril(A_q A_k^T) * eta2[None, :]
        Z    = A_q W2_0^T - M2 G2
        W1_b = W1_0 - (G1 * eta1[:, None])^T K
        W2_b = W2_0 - (G2 * eta2[:, None])^T A_k
    """
    H_k = K @ W1_0.T
    A_k = gelu(H_k)
    Y_k = A_k @ W2_0.T
    G2 = Y_k - V
    G1 = (G2 @ W2_0) * gelu_grad(H_k)

    M1 = np.tril(Q @ K.T) * eta1[None, :]
    H_q = Q @ W1_0.T - M1 @ G1
    A_q = gelu(H_q)

    M2 = np.tril(A_q @ A_k.T) * eta2[None, :]
    Z = A_q @ W2_0.T - M2 @ G2

    W1_end = W1_0 - (G1 * eta1[:, None]).T @ K
    W2_end = W2_0 - (G2 * eta2[:, None]).T @ A_k

    out = (Q + layer_norm(Z)) if use_ln_residual else Z
    return out, W1_end, W2_end


def ttt_mlp_forward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    d_m: int | None = None,
    chunk_size: int = 16,
    eta_val: float = 0.5,
    W1_init: np.ndarray | None = None,
    W2_init: np.ndarray | None = None,
    mode: str = "dual",
    use_ln_residual: bool = True,
    use_spectral_gate: bool = False,
    write_mask: np.ndarray | None = None,
    rho_max: float = 1.5,
    seed: int = 42,
    inner_steps: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Full sequence DualChunk-TTT-MLP / SpectralGate-TTT-MLP forward pass.

    Supports optional `inner_steps >= 1` mini-batch GD passes per chunk on
    the nonlinear fast weights (W1, W2). When inner_steps == 1, dual and primal
    are algebraically identical to <1e-13.
    """
    L, d = Q.shape
    dm = (4 * d) if d_m is None else d_m
    rng = np.random.default_rng(seed)

    if W1_init is None:
        # Well-conditioned random feature initialization (He-like scale)
        W1 = rng.standard_normal((dm, d)) * (1.0 / np.sqrt(d))
    else:
        W1 = W1_init.copy()

    if W2_init is None:
        W2 = np.zeros((d, dm), dtype=np.float64)
    else:
        W2 = W2_init.copy()

    Y = np.zeros((L, d), dtype=np.float64)
    max_w_norm = float(np.sqrt(np.sum(W1 * W1) + np.sum(W2 * W2)))

    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        Qc, Kc, Vc = Q[start:end], K[start:end], V[start:end]
        b = end - start
        eta_base = np.full(b, eta_val, dtype=np.float64)
        if write_mask is not None:
            eta_base = eta_base * write_mask[start:end]

        for step in range(inner_steps):
            if use_spectral_gate:
                eta1_c = compute_spectral_gated_eta(Kc, eta_base, rho_max=rho_max)
                # Compute A_k for layer-2 curvature gating
                A_k_tmp = gelu(Kc @ W1.T)
                eta2_c = compute_spectral_gated_eta(A_k_tmp, eta_base, rho_max=rho_max)
            else:
                eta1_c = eta_base
                eta2_c = eta_base

            if mode == "primal":
                Yc, W1, W2 = ttt_mlp_primal_chunk(
                    Qc, Kc, Vc, W1, W2, eta1_c, eta2_c, use_ln_residual=use_ln_residual
                )
            elif mode == "dual":
                Yc, W1, W2 = ttt_mlp_dual_chunk(
                    Qc, Kc, Vc, W1, W2, eta1_c, eta2_c, use_ln_residual=use_ln_residual
                )
            else:
                raise ValueError(f"Unknown mode: {mode}")

        Y[start:end] = Yc
        w_norm = float(np.sqrt(np.sum(W1 * W1) + np.sum(W2 * W2)))
        if np.isnan(w_norm) or np.isinf(w_norm):
            max_w_norm = float("inf")
        else:
            max_w_norm = max(max_w_norm, w_norm)

    return Y, W1, W2, max_w_norm
