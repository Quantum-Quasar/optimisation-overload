"""Core sequence-modeling primitives for SSM, Gated DeltaNet, Attention, and Hybrids.

Implements exact FP64-verifiable formulations:
  1. Exact Causal Softmax Attention (parallel + incremental KV-cache decode).
  2. Sliding-Window Causal Attention (SWA, constant O(W) KV cache).
  3. Mamba-2 / Scalar-Decay SSD (recurrent, quadratic semiseparable dual, chunkwise dual).
  4. Gated DeltaNet (step-by-step recurrence, exact chunkwise WY parallel form,
     and no-overwrite ablation).
  5. Multi-layer Hybrid SSM + Attention router (Jamba / Samba / Zamba-style placement
     and KV-sharing modes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence
import numpy as np
from scipy.linalg import solve_triangular


# ---------------------------------------------------------------------------
# 1. Exact Causal Softmax Attention (Parallel & Incremental KV-Cache Decode)
# ---------------------------------------------------------------------------

def causal_softmax_attention_parallel(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    scale: Optional[float] = None,
    window_size: Optional[int] = None,
) -> np.ndarray:
    """Exact causal softmax attention (optionally restricted to a sliding window W).

    Args:
        Q: [L, d_k]
        K: [L, d_k]
        V: [L, d_v]
        scale: Attention logit scale; defaults to 1 / sqrt(d_k).
        window_size: If provided, token t attends only to max(0, t - window_size + 1) .. t.

    Returns:
        Y: [L, d_v]
    """
    L, d_k = Q.shape
    if scale is None:
        scale = 1.0 / np.sqrt(float(d_k))
    logits = (Q @ K.T) * scale
    idx = np.arange(L)
    # Causal mask: j <= i
    mask = idx[None, :] <= idx[:, None]
    if window_size is not None:
        mask = mask & (idx[None, :] >= idx[:, None] - (window_size - 1))
    logits = np.where(mask, logits, -np.inf)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(logits)
    weights = weights / np.sum(weights, axis=-1, keepdims=True)
    return weights @ V


def causal_softmax_attention_decode(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    scale: Optional[float] = None,
    window_size: Optional[int] = None,
) -> np.ndarray:
    """Step-by-step autoregressive decode with explicit KV cache (exact parity with parallel)."""
    L, d_k = Q.shape
    d_v = V.shape[1]
    if scale is None:
        scale = 1.0 / np.sqrt(float(d_k))
    Y = np.zeros((L, d_v), dtype=Q.dtype)
    for t in range(L):
        start = 0 if window_size is None else max(0, t - window_size + 1)
        k_cache = K[start : t + 1]
        v_cache = V[start : t + 1]
        logits = (k_cache @ Q[t]) * scale
        logits = logits - np.max(logits)
        w = np.exp(logits)
        w /= np.sum(w)
        Y[t] = w @ v_cache
    return Y


# ---------------------------------------------------------------------------
# 2. Mamba-2 / Scalar-Decay SSD (Recurrent, Semiseparable Dual, Chunkwise)
# ---------------------------------------------------------------------------

def mamba2_ssd_recurrent(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    alpha: np.ndarray,
    S0: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Recurrent form of Mamba-2 / Scalar-Decay SSD.

    Recurrence (d_v x d_k state S_t):
        S_t = alpha_t * S_{t-1} + outer(v_t, k_t)
        y_t = S_t @ q_t
    """
    L, d_k = Q.shape
    d_v = V.shape[1]
    S = np.zeros((d_v, d_k), dtype=np.float64) if S0 is None else S0.astype(np.float64).copy()
    Y = np.zeros((L, d_v), dtype=np.float64)
    for t in range(L):
        S = float(alpha[t]) * S + np.outer(V[t], K[t])
        Y[t] = S @ Q[t]
    return Y, S


def _build_decay_mask(alpha: np.ndarray) -> np.ndarray:
    """Build causal 1-semiseparable lower-triangular mask M[t, j] = prod_{r=j+1}^t alpha_r."""
    L = len(alpha)
    log_a = np.log(np.clip(alpha.astype(np.float64), 1e-30, None))
    csum = np.cumsum(log_a)
    diff = csum[:, None] - csum[None, :]
    M = np.zeros((L, L), dtype=np.float64)
    tril = np.tril(np.ones((L, L), dtype=bool))
    M[tril] = np.exp(diff[tril])
    return M


def mamba2_ssd_quadratic(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    alpha: np.ndarray,
    S0: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Quadratic Structured State Space Duality (SSD) form: Y = (M_alpha * (Q K^T)) V."""
    M = _build_decay_mask(alpha)
    Y = (M * (Q @ K.T)) @ V
    if S0 is not None:
        gamma = np.exp(np.cumsum(np.log(np.clip(alpha.astype(np.float64), 1e-30, None))))
        Y = Y + (gamma[:, None] * (Q @ S0.T))
    return Y


def mamba2_ssd_chunkwise(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    alpha: np.ndarray,
    chunk_size: int = 32,
    S0: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Chunkwise SSD algorithm (Mamba-2): O(L * C + L * d_k * d_v / C) exact parallel form."""
    L, d_k = Q.shape
    d_v = V.shape[1]
    S = np.zeros((d_v, d_k), dtype=np.float64) if S0 is None else S0.astype(np.float64).copy()
    Y = np.zeros((L, d_v), dtype=np.float64)

    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        Qc = Q[start:end]
        Kc = K[start:end]
        Vc = V[start:end]
        ac = alpha[start:end].astype(np.float64)

        log_ac = np.log(np.clip(ac, 1e-30, None))
        csum = np.cumsum(log_ac)
        gamma = np.exp(csum)  # prod_{r=0}^t a_r
        M_intra = _build_decay_mask(ac)

        # Intra-chunk contribution + inter-chunk contribution from incoming S
        Y_intra = (M_intra * (Qc @ Kc.T)) @ Vc
        Y_inter = gamma[:, None] * (Qc @ S.T)
        Y[start:end] = Y_intra + Y_inter

        # Chunk-end state update: S_end = gamma[-1] * S + sum_j (gamma[-1]/gamma_j) v_j k_j^T
        decay_to_end = np.exp(csum[-1] - csum)
        S = gamma[-1] * S + (Vc * decay_to_end[:, None]).T @ Kc

    return Y, S


# ---------------------------------------------------------------------------
# 3. Gated DeltaNet (Recurrent, Chunkwise WY Parallel, and No-Overwrite Ablation)
# ---------------------------------------------------------------------------

def gated_deltanet_recurrent(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    S0: Optional[np.ndarray] = None,
    use_delta_overwrite: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Gated DeltaNet step-by-step recurrence.

    Update rule (with use_delta_overwrite=True):
        S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
            = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * S_{t-1} k_t) k_t^T
        y_t = S_t @ q_t

    When use_delta_overwrite=False (ablation):
        S_t = alpha_t * S_{t-1} + beta_t * v_t k_t^T   (pure additive gated SSD)
    """
    L, d_k = Q.shape
    d_v = V.shape[1]
    S = np.zeros((d_v, d_k), dtype=np.float64) if S0 is None else S0.astype(np.float64).copy()
    Y = np.zeros((L, d_v), dtype=np.float64)

    for t in range(L):
        a_t = float(alpha[t])
        b_t = float(beta[t])
        k_t = K[t]
        v_t = V[t]
        if use_delta_overwrite:
            S_decayed = a_t * S
            v_pred = S_decayed @ k_t
            S = S_decayed + b_t * np.outer(v_t - v_pred, k_t)
        else:
            S = a_t * S + b_t * np.outer(v_t, k_t)
        Y[t] = S @ Q[t]

    return Y, S


def gated_deltanet_chunkwise_wy(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    chunk_size: int = 32,
    S0: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact chunkwise WY-representation parallel form of Gated DeltaNet.

    Within each chunk of size C:
        (I + A) U = diag(beta) * (V - diag(gamma) * K @ S_init^T)
    where A[t, j] = beta_t * (gamma_t / gamma_j) * (k_t^T k_j) for j < t, else 0.
    Precomputing W = (I + A)^{-1} diag(beta * gamma) K and U_val = (I + A)^{-1} diag(beta) V
    is completely independent of S_init and parallelizes across all chunks.
    """
    L, d_k = Q.shape
    d_v = V.shape[1]
    S = np.zeros((d_v, d_k), dtype=np.float64) if S0 is None else S0.astype(np.float64).copy()
    Y = np.zeros((L, d_v), dtype=np.float64)

    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        C = end - start
        Qc = Q[start:end].astype(np.float64)
        Kc = K[start:end].astype(np.float64)
        Vc = V[start:end].astype(np.float64)
        ac = alpha[start:end].astype(np.float64)
        bc = beta[start:end].astype(np.float64)

        log_ac = np.log(np.clip(ac, 1e-30, None))
        csum = np.cumsum(log_ac)
        gamma = np.exp(csum)
        M_intra = _build_decay_mask(ac)  # lower-triangular gamma_t / gamma_j

        # Strictly lower-triangular A_strict[t, j] = beta_t * (gamma_t / gamma_j) * (k_t^T k_j)
        M_strict = np.tril(M_intra, k=-1)
        A_sys = np.eye(C, dtype=np.float64) + (bc[:, None] * M_strict * (Kc @ Kc.T))

        # Parallelizable intra-chunk WY factors (independent of S_init)
        rhs_W = (bc * gamma)[:, None] * Kc
        rhs_U = bc[:, None] * Vc
        W = solve_triangular(A_sys, rhs_W, lower=True, unit_diagonal=True)
        U_val = solve_triangular(A_sys, rhs_U, lower=True, unit_diagonal=True)

        # Apply incoming chunk state S
        U = U_val - W @ S.T  # [C, d_v]

        # Output and chunk-end state
        Y[start:end] = gamma[:, None] * (Qc @ S.T) + (M_intra * (Qc @ Kc.T)) @ U
        decay_to_end = np.exp(csum[-1] - csum)
        S = gamma[-1] * S + (U * decay_to_end[:, None]).T @ Kc

    return Y, S


# ---------------------------------------------------------------------------
# 4. Hybrid Layer Placement & Architectural Routing (Jamba / Samba / Zamba)
# ---------------------------------------------------------------------------

PlacementType = Literal["none", "early", "uniform", "middle", "final", "all"]


def select_attention_layers(
    n_layers: int,
    attn_ratio: float,
    placement: PlacementType = "uniform",
) -> list[int]:
    """Return sorted list of global-attention layer indices for a hybrid stack.

    Args:
        n_layers: Total number of layers (e.g., 8 or 32).
        attn_ratio: Fraction of layers using global attention in [0.0, 1.0].
        placement: One of 'none', 'early', 'uniform', 'middle', 'final', 'all'.
    """
    if attn_ratio <= 0.0 or placement == "none":
        return []
    if attn_ratio >= 1.0 or placement == "all":
        return list(range(n_layers))

    n_attn = max(1, int(round(n_layers * attn_ratio)))
    n_attn = min(n_attn, n_layers)

    if placement == "early":
        return list(range(n_attn))
    if placement == "final":
        return list(range(n_layers - n_attn, n_layers))
    if placement == "middle":
        start = (n_layers - n_attn) // 2
        return list(range(start, start + n_attn))
    if placement == "uniform":
        # Jamba-style interleaved placement: evenly spaced, avoiding degenerate clustering at ends
        stride = n_layers / n_attn
        return sorted({min(n_layers - 1, int(np.floor((i + 0.5) * stride))) for i in range(n_attn)})
    raise ValueError(f"Unknown placement: {placement}")


@dataclass
class HybridArchitectureConfig:
    """Configuration for a hybrid SSM + Attention stack."""

    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    d_head: int
    d_state: int
    attn_layers: list[int]
    swa_layers: list[int]
    swa_window: int = 0
    ssm_type: Literal["mamba2_ssd", "gated_deltanet"] = "gated_deltanet"
    shared_kv_attn: bool = False  # Zamba-style single shared KV cache across global attn layers

    @property
    def attn_ratio(self) -> float:
        return len(self.attn_layers) / float(self.n_layers)

    @property
    def n_ssm_layers(self) -> int:
        return self.n_layers - len(self.attn_layers) - len(self.swa_layers)


def build_hybrid_presets(
    n_layers: int = 32,
    d_model: int = 4096,
    n_heads: int = 32,
    n_kv_heads: int = 8,
    d_head: int = 128,
    d_state: int = 128,
    swa_window: int = 4096,
) -> list[HybridArchitectureConfig]:
    """Construct canonical 7B/8B-class hybrid architecture presets."""
    common = dict(
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_head=d_head,
        d_state=d_state,
    )
    return [
        HybridArchitectureConfig(
            name="Pure-SSM-0pct (Mamba-2 / DeltaNet)",
            attn_layers=[],
            swa_layers=[],
            **common,
        ),
        HybridArchitectureConfig(
            name="Jamba-12.5pct (Uniform 1:7)",
            attn_layers=select_attention_layers(n_layers, 0.125, "uniform"),
            swa_layers=[],
            **common,
        ),
        HybridArchitectureConfig(
            name="Jamba-25pct (Uniform 1:3)",
            attn_layers=select_attention_layers(n_layers, 0.25, "uniform"),
            swa_layers=[],
            **common,
        ),
        HybridArchitectureConfig(
            name="Hybrid-50pct (Uniform 1:1)",
            attn_layers=select_attention_layers(n_layers, 0.50, "uniform"),
            swa_layers=[],
            **common,
        ),
        HybridArchitectureConfig(
            name="Samba-Hybrid (50% SSM + 50% SWA-4K)",
            attn_layers=[],
            swa_layers=select_attention_layers(n_layers, 0.50, "uniform"),
            swa_window=swa_window,
            **common,
        ),
        HybridArchitectureConfig(
            name="Zamba-SharedKV (25% Attn, 1 Shared KV)",
            attn_layers=select_attention_layers(n_layers, 0.25, "uniform"),
            swa_layers=[],
            shared_kv_attn=True,
            **common,
        ),
        HybridArchitectureConfig(
            name="Full-Attention-100pct (GQA-8)",
            attn_layers=list(range(n_layers)),
            swa_layers=[],
            **common,
        ),
    ]
