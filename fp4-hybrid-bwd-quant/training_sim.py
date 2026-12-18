"""Synthetic heavy-tailed/wide-range gradient benchmarks and Transformer-MLP
training loop comparing BF16, MXFP4, NVFP4, dead-end baselines, and novel
DynaBias-HyScale-FP4 (SignBit-HyScale + Dual-Axis Hadamard + VO-SR).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from formats_hyscale import (
    block_hadamard_transform,
    quantize_bf16,
    quantize_fp4_block,
    rademacher_hadamard_matrix,
)


# ---------------------------------------------------------------------------
# Adversarial & Realistic Tensor Distributions
# ---------------------------------------------------------------------------

def make_wide_grad_tensor(
    rows: int = 128,
    cols: int = 256,
    min_exp10: float = -7.0,
    max_exp10: float = 2.0,
    seed: int = 42,
) -> np.ndarray:
    """Wide-dynamic-range backward gradient tensor whose block maxima span
    [10^min_exp10, 10^max_exp10] (exact 9.0 decades for -7..2) with Student-t
    (nu=3) heavy tails and per-row log-uniform energy decay.
    """
    rng = np.random.default_rng(seed)
    row_exps = np.linspace(min_exp10, max_exp10, rows)
    row_scales = 10.0 ** row_exps
    raw = rng.standard_t(df=3.0, size=(rows, cols))
    raw = np.clip(raw, -6.0, 6.0)
    # Normalize per 16-element tile so block maxima cleanly span [10^min_exp10, 10^max_exp10]
    tiles = raw.reshape(rows, cols // 16, 16)
    tile_max = np.maximum(np.max(np.abs(tiles), axis=-1, keepdims=True), 1e-12)
    normed = (tiles / tile_max).reshape(rows, cols)
    return normed * row_scales[:, None]


def make_outlier_12sigma_tensor(
    rows: int = 128,
    cols: int = 256,
    outlier_sigma: float = 12.0,
    outlier_frac: float = 0.03125,  # 1/32 channels
    seed: int = 43,
) -> np.ndarray:
    """Channel-outlier tensor with +/-12sigma spikes (typical LLM hidden/grad spikes)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, cols))
    n_out = max(1, int(round(cols * outlier_frac)))
    out_cols = rng.choice(cols, size=n_out, replace=False)
    signs = rng.choice([-1.0, 1.0], size=(rows, n_out))
    x[:, out_cols] = signs * outlier_sigma * (0.85 + 0.3 * rng.random((rows, n_out)))
    return x


def make_dense_gaussian_tensor(rows: int = 128, cols: int = 256, seed: int = 44) -> np.ndarray:
    """Well-behaved dense Gaussian forward activation tensor."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((rows, cols))


# ---------------------------------------------------------------------------
# Quantized Linear Layer with Dual-Axis Hadamard & Hybrid Backward Quantization
# ---------------------------------------------------------------------------

def _quant_gemm(
    a: np.ndarray,
    b: np.ndarray,
    method: str,
    block_size: int,
    sr: bool,
    hadamard: bool,
    loss_scale: float,
    seed: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, float]:
    """Compute quantized A @ B where contraction axis (last of A, first of B) is block-quantized.

    When hadamard=True, applies orthonormal block Rademacher-Hadamard Q on the
    shared contraction dimension: (A Q) (Q^T B) = A B identically in exact arithmetic,
    dispersing +/-12sigma channel outliers across blocks.
    """
    if method == "bf16":
        return quantize_bf16(a) @ quantize_bf16(b), 0.0, 0.0

    k_dim = a.shape[-1]
    if hadamard and k_dim % block_size == 0:
        q = rademacher_hadamard_matrix(block_size, seed=seed)
        a_rot = block_hadamard_transform(a, q, axis=-1)
        b_rot_t = block_hadamard_transform(b.T, q, axis=-1)
    else:
        a_rot = a
        b_rot_t = b.T

    qa = quantize_fp4_block(
        a_rot,
        method=method,
        block_size=block_size,
        stochastic_rounding=sr,
        hadamard_seed=None,
        global_loss_scale=loss_scale,
        rng=rng,
    )
    qb = quantize_fp4_block(
        b_rot_t,
        method=method,
        block_size=block_size,
        stochastic_rounding=sr,
        hadamard_seed=None,
        global_loss_scale=loss_scale,
        rng=rng,
    )
    out = qa.dequant @ qb.dequant.T
    uf = max(qa.scale_underflow_rate, qb.scale_underflow_rate)
    ovf = max(qa.scale_overflow_rate, qb.scale_overflow_rate)
    return out, uf, ovf


@dataclass
class TrainConfig:
    name: str
    fwd_method: str
    bwd_method: str
    block_size: int
    bwd_sr: bool
    hadamard: bool
    loss_scale: float = 1.0


@dataclass
class TrainResult:
    name: str
    init_val_loss: float
    final_val_loss: float
    val_loss_delta_vs_bf16_pct: float
    mean_bwd_scale_underflow: float
    mean_bwd_scale_overflow: float
    effective_bits_per_elem: float


def _gelu(x: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * (x ** 3))))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * (x ** 3))
    t = np.tanh(u)
    du = c * (1.0 + 3.0 * 0.044715 * (x ** 2))
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du


def _layer_norm(x: np.ndarray, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    return (x - mean) * inv_std, mean, inv_std


def build_transformer_mlp_dataset(
    n_train: int = 512,
    n_val: int = 256,
    d_model: int = 64,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a challenging Transformer-MLP benchmark dataset with:
      1. +/-12sigma outlier channels in inputs (like LLM attention-sink channels),
      2. Multi-scale target weighting spanning 7 decades (10^-5 to 10^2) inducing
         realistic wide-dynamic-range backward gradients across tokens/features.
    """
    rng = np.random.default_rng(seed)

    def _gen_x(n: int) -> np.ndarray:
        x = rng.standard_normal((n, d_model))
        x[:, 0] *= 12.0
        x[:, d_model // 2] *= 12.0
        return x

    x_train = _gen_x(n_train)
    x_val = _gen_x(n_val)

    w1_t = rng.standard_normal((d_model, d_model * 2)) / np.sqrt(d_model)
    w2_t = rng.standard_normal((d_model * 2, d_model)) / np.sqrt(d_model * 2)

    def _teacher(x: np.ndarray) -> np.ndarray:
        xn, _, _ = _layer_norm(x)
        h = _gelu(xn @ w1_t)
        return xn + 0.5 * (h @ w2_t)

    y_train = _teacher(x_train)
    y_val = _teacher(x_val)

    sample_weights = 10.0 ** np.linspace(-5.0, 2.0, n_train)
    sample_weights = sample_weights / np.mean(sample_weights)
    return x_train, y_train, x_val, y_val, sample_weights


def run_transformer_mlp_training(
    cfg: TrainConfig,
    dataset: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    steps: int = 120,
    batch_size: int = 64,
    lr: float = 4e-3,
    seed: int = 2026,
) -> TrainResult:
    """Train a 2-layer Pre-LN Residual Transformer-MLP with AdamW and quantized GEMMs."""
    x_train, y_train, x_val, y_val, sample_weights = dataset
    n_train, d_model = x_train.shape
    d_ff = d_model * 2

    rng = np.random.default_rng(seed)
    w1 = rng.standard_normal((d_model, d_ff)) * (1.0 / np.sqrt(d_model))
    w2 = rng.standard_normal((d_ff, d_model)) * (1.0 / np.sqrt(d_ff))

    m1 = np.zeros_like(w1)
    v1 = np.zeros_like(w1)
    m2 = np.zeros_like(w2)
    v2 = np.zeros_like(w2)
    beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 1e-2

    def _eval_val_loss() -> float:
        xn, _, _ = _layer_norm(x_val)
        h = _gelu(xn @ w1)
        pred = xn + 0.5 * (h @ w2)
        return float(np.mean((pred - y_val) ** 2))

    init_val = _eval_val_loss()
    uf_hist: list[float] = []
    ovf_hist: list[float] = []

    for step in range(1, steps + 1):
        idx = (np.arange(batch_size) * (n_train // batch_size) + (step * 7)) % n_train
        xb = x_train[idx]
        yb = y_train[idx]
        wb = sample_weights[idx][:, None]

        xn, _, _ = _layer_norm(xb)

        # Forward pass (RTNE)
        z1, _, _ = _quant_gemm(
            xn, w1, cfg.fwd_method, cfg.block_size,
            sr=False, hadamard=cfg.hadamard, loss_scale=1.0,
            seed=step * 13 + 1, rng=rng,
        )
        h = _gelu(z1)
        out2, _, _ = _quant_gemm(
            h, w2, cfg.fwd_method, cfg.block_size,
            sr=False, hadamard=cfg.hadamard, loss_scale=1.0,
            seed=step * 13 + 2, rng=rng,
        )
        pred = xn + 0.5 * out2

        d_pred = (2.0 / (batch_size * d_model)) * wb * (pred - yb)
        d_out2 = 0.5 * d_pred

        # Backward GEMMs
        dw2, uf1, ovf1 = _quant_gemm(
            h.T, d_out2, cfg.bwd_method, cfg.block_size,
            sr=cfg.bwd_sr, hadamard=cfg.hadamard, loss_scale=cfg.loss_scale,
            seed=step * 13 + 3, rng=rng,
        )
        dh, uf2, ovf2 = _quant_gemm(
            d_out2, w2.T, cfg.bwd_method, cfg.block_size,
            sr=cfg.bwd_sr, hadamard=cfg.hadamard, loss_scale=cfg.loss_scale,
            seed=step * 13 + 4, rng=rng,
        )
        dz1 = dh * _gelu_grad(z1)

        dw1, uf3, ovf3 = _quant_gemm(
            xn.T, dz1, cfg.bwd_method, cfg.block_size,
            sr=cfg.bwd_sr, hadamard=cfg.hadamard, loss_scale=cfg.loss_scale,
            seed=step * 13 + 5, rng=rng,
        )

        uf_hist.append(float(np.mean([uf1, uf2, uf3])))
        ovf_hist.append(float(np.mean([ovf1, ovf2, ovf3])))

        lr_t = lr * 0.5 * (1.0 + np.cos(np.pi * step / steps))
        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step

        for w, dw, m, v in ((w1, dw1, m1, v1), (w2, dw2, m2, v2)):
            m[:] = beta1 * m + (1.0 - beta1) * dw
            v[:] = beta2 * v + (1.0 - beta2) * (dw * dw)
            m_hat = m / bc1
            v_hat = v / bc2
            w[:] = w * (1.0 - lr_t * wd) - lr_t * m_hat / (np.sqrt(v_hat) + eps)

    final_val = _eval_val_loss()
    eff_bits = 16.0 if cfg.bwd_method == "bf16" else (4.0 + 8.0 / cfg.block_size)

    return TrainResult(
        name=cfg.name,
        init_val_loss=init_val,
        final_val_loss=final_val,
        val_loss_delta_vs_bf16_pct=0.0,
        mean_bwd_scale_underflow=float(np.mean(uf_hist)),
        mean_bwd_scale_overflow=float(np.mean(ovf_hist)),
        effective_bits_per_elem=eff_bits,
    )
