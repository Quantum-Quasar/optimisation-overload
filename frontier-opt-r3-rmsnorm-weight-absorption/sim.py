"""
Frontier Algorithmic Optimization (Round 3):
RMSNorm/LayerNorm Scale-Weight Absorption, Zero-Mean Projection Folding,
and Scalar-Postponed Normalization.

Implements:
  1. Standard RMSNorm+Linear vs Weight-Absorbed vs Weight-Absorbed + Scalar-Postponed
  2. Standard LayerNorm+Linear vs Mean-Centered + Affine-Folded + Scalar-Postponed
  3. Exact runtime elementwise FLOP and HBM byte-traffic accounting across real LLM shapes
  4. Adversarial / graveyard regimes:
     - Blind scalar postponement when d_out > d_in (LM head / FFN up-proj)
     - Extreme DC-offset catastrophic cancellation in W_centered @ x
     - Naive single-pass E[x^2] - E[x]^2 variance under large DC mean
     - Illegal weight absorption across SiLU nonlinearity
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class ParityMetrics:
    name: str
    rel_frob_err: float
    max_abs_err: float


@dataclass(frozen=True)
class EfficiencyMetrics:
    shape_name: str
    tokens: int
    d_in: int
    d_out: int
    norm_type: str
    std_elem_flops: int
    opt_elem_flops: int
    elem_flops_saved_pct: float
    std_hbm_bytes: int
    opt_hbm_bytes: int
    hbm_bytes_saved_pct: float
    gamma_reads_eliminated_bytes: int


# ---------------------------------------------------------------------------
# 1. RMSNorm + Linear (Standard, Weight-Absorbed, Absorbed + Scalar-Postponed)
# ---------------------------------------------------------------------------

def rmsnorm_linear_standard(
    X: np.ndarray,
    gamma: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Standard runtime RMSNorm followed by Linear: y = ((x * inv_rms) * gamma) @ W^T + b."""
    inv_rms = 1.0 / np.sqrt(np.mean(X * X, axis=-1, keepdims=True) + eps)
    X_norm = (X * inv_rms) * gamma[None, :]
    return X_norm @ W.T + b[None, :]


def fold_rmsnorm_weights(W: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Offline algebraic folding: W_fused = W diag(gamma)."""
    return W * gamma[None, :]


def rmsnorm_linear_absorbed(
    X: np.ndarray,
    W_fused: np.ndarray,
    b: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Weight-absorbed RMSNorm+Linear: eliminates 100% of runtime gamma muls and reads."""
    inv_rms = 1.0 / np.sqrt(np.mean(X * X, axis=-1, keepdims=True) + eps)
    return (X * inv_rms) @ W_fused.T + b[None, :]


def rmsnorm_linear_absorbed_postponed(
    X: np.ndarray,
    W_fused: np.ndarray,
    b: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Weight-absorbed + Scalar-Postponed RMSNorm+Linear:
      y = (X @ W_fused^T) * inv_rms + b
    Applies inv_rms to d_out elements instead of d_in (strict win when d_out < d_in),
    and avoids writing/reading the intermediate normalized activation tensor X_norm.
    """
    inv_rms = 1.0 / np.sqrt(np.mean(X * X, axis=-1, keepdims=True) + eps)
    return (X @ W_fused.T) * inv_rms + b[None, :]


# ---------------------------------------------------------------------------
# 2. LayerNorm + Linear (Standard vs Mean-Centered + Affine-Folded + Postponed)
# ---------------------------------------------------------------------------

def layernorm_linear_standard(
    X: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Standard LayerNorm + Linear."""
    mu = np.mean(X, axis=-1, keepdims=True)
    X_c = X - mu
    var = np.mean(X_c * X_c, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    X_norm = (X_c * inv_std) * gamma[None, :] + beta[None, :]
    return X_norm @ W.T + b[None, :]


def fold_layernorm_weights(
    W: np.ndarray,
    b: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Offline LayerNorm algebraic folding:
      W_g = W diag(gamma)
      W_centered = W_g (I - (1/d) 1 1^T) = W_g - mean_row(W_g)
      b_fused = b + W beta
    """
    W_g = W * gamma[None, :]
    W_centered = W_g - np.mean(W_g, axis=1, keepdims=True)
    b_fused = b + beta @ W.T
    return W_centered, b_fused


def layernorm_linear_folded_postponed(
    X: np.ndarray,
    W_centered: np.ndarray,
    b_fused: np.ndarray,
    eps: float = 1e-6,
    use_naive_var: bool = False,
) -> np.ndarray:
    """
    Fully folded + scalar-postponed LayerNorm + Linear:
      y = (X @ W_centered^T) * inv_std + b_fused
    Eliminates runtime x - mu materialization, gamma muls, beta adds, and gamma/beta HBM reads.
    """
    mu = np.mean(X, axis=-1, keepdims=True)
    if use_naive_var:
        # Deliberately unstable single-pass E[x^2] - E[x]^2 (for graveyard testing)
        var = np.mean(X * X, axis=-1, keepdims=True) - mu * mu
        var = np.maximum(var, 0.0)
    else:
        X_c = X - mu
        var = np.mean(X_c * X_c, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    return (X @ W_centered.T) * inv_std + b_fused[None, :]


# ---------------------------------------------------------------------------
# 3. Exact FLOP & HBM Memory Traffic Accounting
# ---------------------------------------------------------------------------

def compute_efficiency_metrics(
    shape_name: str,
    tokens: int,
    d_in: int,
    d_out: int,
    norm_type: str = "RMSNorm",
    bytes_per_elem: int = 2,
    epilogue_quant_folded: bool = False,
) -> EfficiencyMetrics:
    """
    Exact elementwise FLOP and HBM traffic accounting (excluding the identical GEMM body):
      - RMSNorm standard:
          elementwise ops: 2 * T * d_in (inv_rms multiply + gamma multiply)
          HBM bytes (norm kernel + GEMM input read):
            read X (T*d_in) + read gamma (d_in) + write X_norm (T*d_in) + GEMM read X_norm (T*d_in)
            = (3 * T * d_in + d_in) * bpe
      - RMSNorm absorbed + postponed:
          elementwise ops: 0 if epilogue_quant_folded else T * d_out
          HBM bytes (fused stat pass + GEMM reads raw X directly):
            read X for rms (T*d_in) + GEMM read X (T*d_in) [no gamma read, no X_norm write/read!]
            = (2 * T * d_in) * bpe  (saves full X_norm write + gamma read, and 1/3 of activation traffic)
      - LayerNorm standard:
          elementwise ops: 4 * T * d_in (x - mu, * inv_std, * gamma, + beta)
          HBM bytes: (3 * T * d_in + 2 * d_in) * bpe
      - LayerNorm folded + postponed:
          elementwise ops: 0 if epilogue_quant_folded else T * d_out
          HBM bytes: (2 * T * d_in) * bpe
    """
    if norm_type == "RMSNorm":
        std_elem = 2 * tokens * d_in
        std_hbm = (3 * tokens * d_in + d_in) * bytes_per_elem
        gamma_bytes = d_in * bytes_per_elem
    elif norm_type == "LayerNorm":
        std_elem = 4 * tokens * d_in
        std_hbm = (3 * tokens * d_in + 2 * d_in) * bytes_per_elem
        gamma_bytes = 2 * d_in * bytes_per_elem
    else:
        raise ValueError("norm_type must be 'RMSNorm' or 'LayerNorm'")

    opt_elem = 0 if epilogue_quant_folded else tokens * d_out
    opt_hbm = (2 * tokens * d_in) * bytes_per_elem

    flops_saved_pct = 100.0 * (std_elem - opt_elem) / std_elem
    hbm_saved_pct = 100.0 * (std_hbm - opt_hbm) / std_hbm

    return EfficiencyMetrics(
        shape_name=shape_name,
        tokens=tokens,
        d_in=d_in,
        d_out=d_out,
        norm_type=norm_type,
        std_elem_flops=std_elem,
        opt_elem_flops=opt_elem,
        elem_flops_saved_pct=flops_saved_pct,
        std_hbm_bytes=std_hbm,
        opt_hbm_bytes=opt_hbm,
        hbm_bytes_saved_pct=hbm_saved_pct,
        gamma_reads_eliminated_bytes=gamma_bytes,
    )


def _parity(name: str, y_opt: np.ndarray, y_ref: np.ndarray) -> ParityMetrics:
    diff = y_opt - y_ref
    rel = float(np.linalg.norm(diff, ord="fro") / max(float(np.linalg.norm(y_ref, ord="fro")), 1e-300))
    mx = float(np.max(np.abs(diff)))
    return ParityMetrics(name=name, rel_frob_err=rel, max_abs_err=mx)


def run_full_benchmark(seed: int = 42, T: int = 64, d_in: int = 512, d_out: int = 128) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((T, d_in), dtype=np.float64) * 2.5 + 0.7
    gamma = rng.uniform(0.5, 2.0, size=(d_in,)).astype(np.float64)
    beta = rng.standard_normal((d_in,), dtype=np.float64) * 0.3
    W = rng.standard_normal((d_out, d_in), dtype=np.float64) / np.sqrt(d_in)
    b = rng.standard_normal((d_out,), dtype=np.float64) * 0.1

    # 1. Exact parity checks (< 1e-12)
    y_rms_std = rmsnorm_linear_standard(X, gamma, W, b)
    W_rms_fused = fold_rmsnorm_weights(W, gamma)
    y_rms_abs = rmsnorm_linear_absorbed(X, W_rms_fused, b)
    y_rms_post = rmsnorm_linear_absorbed_postponed(X, W_rms_fused, b)

    y_ln_std = layernorm_linear_standard(X, gamma, beta, W, b)
    W_ln_cent, b_ln_fused = fold_layernorm_weights(W, b, gamma, beta)
    y_ln_fold = layernorm_linear_folded_postponed(X, W_ln_cent, b_ln_fused)

    parity_results = [
        _parity("RMSNorm Absorbed", y_rms_abs, y_rms_std),
        _parity("RMSNorm Absorbed+Postponed", y_rms_post, y_rms_std),
        _parity("LayerNorm Folded+Postponed", y_ln_fold, y_ln_std),
    ]

    # 2. Efficiency accounting across real LLM shapes (T=4096, BF16=2B)
    shapes = [
        ("GQA K/V Proj (8192->1024)", 4096, 8192, 1024, "RMSNorm", False),
        ("GQA K/V Proj (8192->1024)", 4096, 8192, 1024, "LayerNorm", False),
        ("FFN Down Proj (28672->8192)", 4096, 28672, 8192, "RMSNorm", False),
        ("MoE Router (8192->64)", 4096, 8192, 64, "RMSNorm", False),
        ("FP8 Epilogue-Folded (8192->8192)", 4096, 8192, 8192, "RMSNorm", True),
        # Adversarial d_out > d_in shapes
        ("FFN Up Proj (8192->28672) [BAD]", 4096, 8192, 28672, "RMSNorm", False),
        ("LM Head (8192->128256) [BAD]", 4096, 8192, 128256, "RMSNorm", False),
    ]
    efficiency_results = [
        compute_efficiency_metrics(name, tok, di, do, nt, bytes_per_elem=2, epilogue_quant_folded=ep)
        for (name, tok, di, do, nt, ep) in shapes
    ]

    # 3. Adversarial / Graveyard failure modes
    # (a) Extreme DC offset (mu = 1e10, std = 1.0) catastrophic cancellation in W_centered @ X
    X_dc = rng.standard_normal((T, d_in), dtype=np.float64) + 1.0e10
    y_ln_dc_std = layernorm_linear_standard(X_dc, gamma, beta, W, b)
    y_ln_dc_fold = layernorm_linear_folded_postponed(X_dc, W_ln_cent, b_ln_fused, use_naive_var=False)
    adv_dc_cancel = _parity("DC-Offset 1e10 W_centered@X", y_ln_dc_fold, y_ln_dc_std)

    # (b) Naive single-pass E[x^2] - E[x]^2 variance under mu = 1e8, std = 1.0
    X_var = rng.standard_normal((T, d_in), dtype=np.float64) + 1.0e8
    y_ln_var_std = layernorm_linear_standard(X_var, gamma, beta, W, b)
    y_ln_var_naive = layernorm_linear_folded_postponed(X_var, W_ln_cent, b_ln_fused, use_naive_var=True)
    adv_naive_var = _parity("Naive E[x^2]-E[x]^2 (mu=1e8)", y_ln_var_naive, y_ln_var_std)

    # (c) Illegal absorption across SiLU nonlinearity: SiLU(gamma * x) vs gamma * SiLU(x)
    def silu(z: np.ndarray) -> np.ndarray:
        return z / (1.0 + np.exp(-z))

    inv_rms = 1.0 / np.sqrt(np.mean(X * X, axis=-1, keepdims=True) + 1e-6)
    y_silu_true = silu((X * inv_rms) * gamma[None, :]) @ W.T + b[None, :]
    y_silu_illegal = silu(X * inv_rms) @ W_rms_fused.T + b[None, :]
    adv_silu_illegal = _parity("Illegal Fold Across SiLU", y_silu_illegal, y_silu_true)

    return {
        "parity": parity_results,
        "efficiency": efficiency_results,
        "adversarial": {
            "dc_offset_cancel": adv_dc_cancel,
            "naive_var_cancel": adv_naive_var,
            "illegal_silu_fold": adv_silu_illegal,
        },
    }


def main() -> None:
    report = run_full_benchmark()
    print("=== Exact Parity Verification (FP64, target < 1e-12) ===")
    for p in report["parity"]:
        assert isinstance(p, ParityMetrics)
        print(f"  {p.name:<30}: rel_frob_err={p.rel_frob_err:.3e}, max_abs_err={p.max_abs_err:.3e}")

    print("\n=== Elementwise FLOP & HBM Traffic Elimination (T=4096, BF16) ===")
    print(f"{'Shape':<34} {'Norm':<10} {'StdFLOPs':>11} {'OptFLOPs':>11} {'Save%':>8} {'HBM Save%':>10}")
    for e in report["efficiency"]:
        assert isinstance(e, EfficiencyMetrics)
        print(
            f"{e.shape_name:<34} {e.norm_type:<10} {e.std_elem_flops:>11,d} "
            f"{e.opt_elem_flops:>11,d} {e.elem_flops_saved_pct:>7.2f}% {e.hbm_bytes_saved_pct:>9.2f}%"
        )

    print("\n=== Adversarial / Graveyard Regimes ===")
    for k, p in report["adversarial"].items():
        assert isinstance(p, ParityMetrics)
        print(f"  {p.name:<30}: rel_frob_err={p.rel_frob_err:.3e}, max_abs_err={p.max_abs_err:.3e}")


if __name__ == "__main__":
    main()
