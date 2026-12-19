"""
From-scratch Straight-Through Estimator (STE) training dynamics simulator for
BitNet b1.58 vs BF16 AdamW vs `HystBit-158`.

Architecture: 2-block Pre-RMSNorm Residual Transformer-FFN network trained from
scratch via exact analytical backprop + AdamW on a deterministic structured
nonlinear sequence/regression-classification benchmark.

Tracks full training telemetry:
  - Train & validation MSE / cross-entropy loss curves
  - Per-step ternary weight-flip rate (early / mid / late)
  - Latent FP32 master-weight dead-zone trapping fraction
  - Scale drift / activation norm explosion (when AbsMean or RMSNorm is removed)
  - Exact zero-weight sparsity (for exact add-only energy accounting)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from quantization import (
    absmean_quantize_ternary,
    hysteresis_absmean_quantize_ternary,
    raw_quantize_ternary_no_absmean,
    simulate_bf16,
)


@dataclass(frozen=True)
class TrainConfig:
    method: str  # bf16_adamw | bitnet_low_lr | bitnet_no_absmean_no_norm | bitnet_boosted_no_hyst | hystbit_158
    d_in: int = 32
    d_hidden: int = 96
    d_out: int = 16
    num_steps: int = 320
    batch_size: int = 64
    lr: float = 2.0e-3
    min_lr_ratio: float = 0.05
    weight_decay: float = 1e-2
    use_rmsnorm: bool = True
    use_absmean: bool = True
    hysteresis_max: float = 0.0  # > 0 activates cosine-ramped late hysteresis (HystBit-158)
    hysteresis_start_frac: float = 0.55
    decay_lr: bool = True
    seed: int = 42


@dataclass(frozen=True)
class TrainResult:
    method: str
    d_hidden: int
    num_params: int
    weight_mem_kb: float
    final_train_loss: float
    final_val_loss: float
    best_val_loss: float
    diverged: bool
    early_flip_rate: float  # Mean flip rate over first 25% of steps
    late_flip_rate: float  # Mean flip rate over last 25% of steps
    zero_sparsity: float  # Fraction of Q == 0 at end of training
    dead_zone_trapped_frac: float  # Fraction of weights that NEVER flipped from init
    max_activation_norm: float
    val_loss_history: Tuple[float, ...]


def make_synthetic_dataset(
    d_in: int = 32,
    d_out: int = 16,
    n_train: int = 2048,
    n_val: int = 512,
    seed: int = 1234,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministic structured nonlinear teacher-student regression dataset
    (2-layer GELU teacher + controlled observation noise) so models of varying
    width `d_hidden` exhibit realistic capacity scaling and STE dynamics.
    """
    rng = np.random.default_rng(seed)
    X_all = rng.standard_normal((n_train + n_val, d_in))
    # High-rank smooth nonlinear teacher
    d_teacher = 128
    W1_t = rng.standard_normal((d_teacher, d_in)) / math.sqrt(d_in)
    W2_t = rng.standard_normal((d_out, d_teacher)) / math.sqrt(d_teacher)
    H_t = np.tanh(X_all @ W1_t.T) + 0.35 * np.maximum(0.0, X_all @ W1_t.T)
    Y_clean = H_t @ W2_t.T
    # Normalize target variance to ~1.0
    Y_clean = Y_clean / (np.std(Y_clean) + 1e-8)
    Y_all = Y_clean + 0.05 * rng.standard_normal(Y_clean.shape)
    return (
        X_all[:n_train],
        Y_all[:n_train],
        X_all[n_train:],
        Y_clean[n_train:],  # Evaluate val loss against clean ground truth
    )


def _rmsnorm_fwd(x: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms, rms


def _rmsnorm_bwd(dy: np.ndarray, x: np.ndarray, rms: np.ndarray) -> np.ndarray:
    d = x.shape[-1]
    x_hat = x / rms
    dot = np.sum(dy * x_hat, axis=-1, keepdims=True)
    return (dy - x_hat * (dot / d)) / rms


def _silu_fwd(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # Clip for numerical stability during divergent ablation runs
    xc = np.clip(x, -30.0, 30.0)
    sig = 1.0 / (1.0 + np.exp(-xc))
    return x * sig, sig


def _silu_bwd(dy: np.ndarray, x: np.ndarray, sig: np.ndarray) -> np.ndarray:
    return dy * (sig * (1.0 + x * (1.0 - sig)))


def _schedule_lr(step: int, total_steps: int, base_lr: float, min_ratio: float, decay: bool) -> float:
    # Linear warmup over first 10% of steps
    warmup = max(1, int(0.10 * total_steps))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    if not decay:
        return base_lr
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos_val)


def _schedule_hysteresis(step: int, total_steps: int, max_margin: float, start_frac: float) -> float:
    if max_margin <= 0.0:
        return 0.0
    start_step = int(start_frac * total_steps)
    if step < start_step:
        return 0.0
    prog = float(step - start_step) / float(max(1, total_steps - start_step))
    # Smooth half-cosine ramp from 0 to max_margin
    return max_margin * 0.5 * (1.0 - math.cos(math.pi * prog))


def train_model(
    cfg: TrainConfig,
    dataset: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> TrainResult:
    """
    Train a 3-layer Residual RMSNorm + (BitLinear or BF16) network from scratch
    with AdamW + STE, returning full convergence and flip-rate telemetry.
    """
    if dataset is None:
        dataset = make_synthetic_dataset(d_in=cfg.d_in, d_out=cfg.d_out)
    X_tr, Y_tr, X_val, Y_val = dataset
    n_train = X_tr.shape[0]

    rng = np.random.default_rng(cfg.seed)
    d_in, d_h, d_out = cfg.d_in, cfg.d_hidden, cfg.d_out

    # Three linear layers: W1 (d_h, d_in), W2 (d_h, d_h) [residual], W3 (d_out, d_h)
    # Standard Kaiming/Xavier init
    params: Dict[str, np.ndarray] = {
        "W1": rng.standard_normal((d_h, d_in)) * math.sqrt(2.0 / d_in),
        "W2": rng.standard_normal((d_h, d_h)) * math.sqrt(1.0 / d_h),
        "W3": rng.standard_normal((d_out, d_h)) * math.sqrt(1.0 / d_h),
    }
    is_bitnet = cfg.method != "bf16_adamw"

    # AdamW moments
    m_state = {k: np.zeros_like(v) for k, v in params.items()}
    v_state = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    prev_q: Dict[str, Optional[np.ndarray]] = {k: None for k in params}
    init_q: Dict[str, Optional[np.ndarray]] = {k: None for k in params}
    ever_flipped: Dict[str, np.ndarray] = {k: np.zeros(v.shape, dtype=bool) for k, v in params.items()}

    flip_rates: List[float] = []
    val_losses: List[float] = []
    max_act_norm = 0.0
    diverged = False
    final_train_loss = math.inf

    def quantize_weights(margin: float) -> Tuple[Dict[str, np.ndarray], Dict[str, Optional[np.ndarray]]]:
        w_eff: Dict[str, np.ndarray] = {}
        q_cur: Dict[str, Optional[np.ndarray]] = {}
        for k, w in params.items():
            if not is_bitnet:
                w_eff[k] = simulate_bf16(w)
                q_cur[k] = None
            elif not cfg.use_absmean:
                q, g = raw_quantize_ternary_no_absmean(w)
                w_eff[k] = q.astype(np.float64) * g
                q_cur[k] = q
            elif margin > 0.0:
                q, g = hysteresis_absmean_quantize_ternary(w, prev_q[k], margin)
                w_eff[k] = q.astype(np.float64) * g
                q_cur[k] = q
            else:
                q, g = absmean_quantize_ternary(w)
                w_eff[k] = q.astype(np.float64) * g
                q_cur[k] = q
        return w_eff, q_cur

    def forward_loss(
        X: np.ndarray,
        Y: np.ndarray,
        w_eff: Dict[str, np.ndarray],
        return_cache: bool = False,
    ):
        # Block 1: Norm -> W1 -> SiLU
        if cfg.use_rmsnorm:
            x0, rms0 = _rmsnorm_fwd(X)
        else:
            x0, rms0 = X, None
        z1 = x0 @ w_eff["W1"].T
        h1, sig1 = _silu_fwd(z1)

        # Block 2 (Residual): Norm -> W2 -> SiLU + h1
        if cfg.use_rmsnorm:
            h1_n, rms1 = _rmsnorm_fwd(h1)
        else:
            h1_n, rms1 = h1, None
        z2 = h1_n @ w_eff["W2"].T
        a2, sig2 = _silu_fwd(z2)
        h2 = h1 + a2

        # Output head: Norm -> W3
        if cfg.use_rmsnorm:
            h2_n, rms2 = _rmsnorm_fwd(h2)
        else:
            h2_n, rms2 = h2, None
        y_pred = h2_n @ w_eff["W3"].T

        diff = y_pred - Y
        loss = float(np.mean(diff * diff))
        if not return_cache:
            return loss
        act_norm = float(np.sqrt(np.mean(h2 * h2)))
        cache = (X, x0, rms0, z1, h1, sig1, h1_n, rms1, z2, sig2, h2, h2_n, rms2, diff)
        return loss, act_norm, cache

    total_weights = sum(v.size for v in params.values())

    for step in range(cfg.num_steps):
        lr_t = _schedule_lr(step, cfg.num_steps, cfg.lr, cfg.min_lr_ratio, cfg.decay_lr)
        hyst_margin = _schedule_hysteresis(
            step, cfg.num_steps, cfg.hysteresis_max, cfg.hysteresis_start_frac
        )

        w_eff, q_cur = quantize_weights(hyst_margin)

        # Track ternary flips
        if is_bitnet:
            flips = 0
            for k in params:
                qk = q_cur[k]
                assert qk is not None
                if init_q[k] is None:
                    init_q[k] = qk.copy()
                if prev_q[k] is not None:
                    changed = qk != prev_q[k]
                    flips += int(np.sum(changed))
                    ever_flipped[k] |= changed
                prev_q[k] = qk
            if step > 0:
                flip_rates.append(float(flips) / float(total_weights))

        # Deterministic minibatch sampling
        idx = rng.integers(0, n_train, size=cfg.batch_size)
        xb, yb = X_tr[idx], Y_tr[idx]

        loss, act_norm, cache = forward_loss(xb, yb, w_eff, return_cache=True)
        max_act_norm = max(max_act_norm, act_norm)
        final_train_loss = loss

        if (not math.isfinite(loss)) or loss > 1e4:
            diverged = True
            val_losses.append(1e4)
            break

        # Analytical backward with Straight-Through Estimator (STE)
        (X_c, x0, rms0, z1, h1, sig1, h1_n, rms1, z2, sig2, h2, h2_n, rms2, diff) = cache
        B = float(xb.shape[0])
        dy = (2.0 / (B * d_out)) * diff

        gW3 = dy.T @ h2_n
        dh2_n = dy @ w_eff["W3"]
        dh2 = _rmsnorm_bwd(dh2_n, h2, rms2) if cfg.use_rmsnorm else dh2_n

        # Residual split: h2 = h1 + a2
        da2 = dh2
        dz2 = _silu_bwd(da2, z2, sig2)
        gW2 = dz2.T @ h1_n
        dh1_n = dz2 @ w_eff["W2"]
        dh1_from_b2 = _rmsnorm_bwd(dh1_n, h1, rms1) if cfg.use_rmsnorm else dh1_n
        dh1 = dh2 + dh1_from_b2

        dz1 = _silu_bwd(dh1, z1, sig1)
        gW1 = dz1.T @ x0

        grads = {"W1": gW1, "W2": gW2, "W3": gW3}

        # Gradient clipping for numerical sanity (except non-norm divergence detection still shows huge loss)
        if cfg.use_rmsnorm and cfg.use_absmean:
            total_gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            if total_gnorm > 5.0:
                scale = 5.0 / (total_gnorm + 1e-12)
                for k in grads:
                    grads[k] = grads[k] * scale

        # AdamW update on latent FP32 master weights
        t_step = step + 1
        bc1 = 1.0 - (beta1 ** t_step)
        bc2 = 1.0 - (beta2 ** t_step)
        for k, g in grads.items():
            m_state[k] = beta1 * m_state[k] + (1.0 - beta1) * g
            v_state[k] = beta2 * v_state[k] + (1.0 - beta2) * (g * g)
            m_hat = m_state[k] / bc1
            v_hat = v_state[k] / bc2
            params[k] = params[k] * (1.0 - lr_t * cfg.weight_decay) - lr_t * m_hat / (
                np.sqrt(v_hat) + eps_adam
            )

        # Periodic validation loss
        if (step % 20 == 0) or (step == cfg.num_steps - 1):
            w_eval, _ = quantize_weights(hyst_margin)
            v_loss = float(forward_loss(X_val, Y_val, w_eval, return_cache=False))
            val_losses.append(min(v_loss, 1e4) if math.isfinite(v_loss) else 1e4)

    # Final telemetry
    final_val_loss = val_losses[-1] if val_losses else 1e4
    best_val_loss = min(val_losses) if val_losses else 1e4

    if is_bitnet and flip_rates:
        q_n = max(1, len(flip_rates) // 4)
        early_flip = float(np.mean(flip_rates[:q_n]))
        late_flip = float(np.mean(flip_rates[-q_n:]))
        zeros = sum(int(np.sum(prev_q[k] == 0)) for k in params if prev_q[k] is not None)
        zero_sparsity = float(zeros) / float(total_weights)
        never_flipped = sum(int(np.sum(~ever_flipped[k])) for k in params)
        dead_zone_trapped = float(never_flipped) / float(total_weights)
    else:
        early_flip = 0.0
        late_flip = 0.0
        zero_sparsity = 0.0
        dead_zone_trapped = 0.0

    # Weight memory footprint (KB): BF16 = 2 bytes/weight; 1.58-bit packed (5 trits/byte) = 0.2 bytes/weight
    bytes_per_w = 0.2 if is_bitnet else 2.0
    weight_mem_kb = (total_weights * bytes_per_w) / 1024.0

    return TrainResult(
        method=cfg.method,
        d_hidden=d_h,
        num_params=total_weights,
        weight_mem_kb=weight_mem_kb,
        final_train_loss=final_train_loss,
        final_val_loss=final_val_loss,
        best_val_loss=best_val_loss,
        diverged=diverged,
        early_flip_rate=early_flip,
        late_flip_rate=late_flip,
        zero_sparsity=zero_sparsity,
        dead_zone_trapped_frac=dead_zone_trapped,
        max_activation_norm=max_act_norm,
        val_loss_history=tuple(val_losses),
    )
