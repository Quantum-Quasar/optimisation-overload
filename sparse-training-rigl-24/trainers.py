"""Attention + MLP (Transformer Block) sparse training harness in pure NumPy.

Benchmarks 9 training regimes across 400+ steps on a deterministic teacher-student
Self-Attention + GELU-MLP sequence modeling task:
1. dense_bf16          : Dense BF16-simulated baseline
2. fwd_24_srste        : Row-wise 2:4 SR-STE (Forward-only 2:4, lambda=2e-4)
3. greedy_t24_undamped : Naive greedy 4x4 Transposable 2:4 + un-damped STE
4. exact_t24_undamped  : Exact 90-pattern Transposable 2:4 + un-damped STE
5. exact_t24_hyst_ste  : Novel ExactT24-HystSTE (Exact 90-pattern + EMA hysteresis + calibrated SR-STE + support lock)
6. dd_t24_curriculum   : Novel Delayed-Dense-to-T24 Curriculum (20% dense warmup -> ExactT24-HystSTE)
7. rigl_50             : Unstructured RigL at 50% sparsity (DeltaT=20, cosine drop)
8. rigl_75             : Unstructured RigL at 75% sparsity (DeltaT=20, cosine drop)
9. rigl_90             : Unstructured RigL at 90% sparsity (DeltaT=20, cosine drop)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from masks import (
    exact_transposable_24_mask,
    frobenius_retention,
    greedy_transposable_24_mask,
    hysteresis_transposable_24_mask,
    is_valid_transposable_24,
    random_unstructured_mask,
    rigl_update_mask,
    row_24_mask,
)


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * (x ** 3))))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = 0.7978845608028654
    x2 = x * x
    u = c * (x + 0.044715 * x2 * x)
    th = np.tanh(u)
    sech2 = 1.0 - th * th
    du_dx = c * (1.0 + 0.134145 * x2)
    return 0.5 * (1.0 + th) + 0.5 * x * sech2 * du_dx


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def _sim_bf16(x: np.ndarray) -> np.ndarray:
    """Fast vectorized BF16 rounding (round-to-nearest-even on float32 mantissa)."""
    f32 = x.astype(np.float32, copy=False)
    u32 = f32.view(np.uint32)
    rounding = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    bf16_u32 = (u32 + rounding) & np.uint32(0xFFFF0000)
    return bf16_u32.view(np.float32).astype(np.float64)


@dataclass
class TransformerBlockWeights:
    wq: np.ndarray  # (D, D)
    wk: np.ndarray  # (D, D)
    wv: np.ndarray  # (D, D)
    wo: np.ndarray  # (D, D)
    w1: np.ndarray  # (D_ff, D)
    w2: np.ndarray  # (D, D_ff)

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {
            "wq": self.wq,
            "wk": self.wk,
            "wv": self.wv,
            "wo": self.wo,
            "w1": self.w1,
            "w2": self.w2,
        }

    def clone(self) -> "TransformerBlockWeights":
        return TransformerBlockWeights(
            wq=self.wq.copy(),
            wk=self.wk.copy(),
            wv=self.wv.copy(),
            wo=self.wo.copy(),
            w1=self.w1.copy(),
            w2=self.w2.copy(),
        )


def init_block_weights(d_model: int, d_ff: int, rng: np.random.Generator) -> TransformerBlockWeights:
    s_d = 1.0 / np.sqrt(d_model)
    s_ff = 1.0 / np.sqrt(d_ff)
    return TransformerBlockWeights(
        wq=rng.normal(0.0, s_d, (d_model, d_model)),
        wk=rng.normal(0.0, s_d, (d_model, d_model)),
        wv=rng.normal(0.0, s_d, (d_model, d_model)),
        wo=rng.normal(0.0, s_d, (d_model, d_model)),
        w1=rng.normal(0.0, s_d, (d_ff, d_model)),
        w2=rng.normal(0.0, s_ff, (d_model, d_ff)),
    )


def forward_backward(
    X: np.ndarray,
    Y_target: np.ndarray,
    weights: Dict[str, np.ndarray],
    use_bf16: bool = True,
) -> Tuple[float, Dict[str, np.ndarray]]:
    """Fast batched-matmul forward + backward pass for Self-Attention + GELU-MLP block."""
    B, T, D = X.shape
    scale = 1.0 / np.sqrt(D)

    wq = _sim_bf16(weights["wq"]) if use_bf16 else weights["wq"]
    wk = _sim_bf16(weights["wk"]) if use_bf16 else weights["wk"]
    wv = _sim_bf16(weights["wv"]) if use_bf16 else weights["wv"]
    wo = _sim_bf16(weights["wo"]) if use_bf16 else weights["wo"]
    w1 = _sim_bf16(weights["w1"]) if use_bf16 else weights["w1"]
    w2 = _sim_bf16(weights["w2"]) if use_bf16 else weights["w2"]

    X2d = X.reshape(B * T, D)
    Q = (X2d @ wq.T).reshape(B, T, D)
    K = (X2d @ wk.T).reshape(B, T, D)
    V = (X2d @ wv.T).reshape(B, T, D)

    scores = (Q @ K.transpose(0, 2, 1)) * scale
    attn = _softmax(scores, axis=-1)
    ctx = attn @ V

    ctx2d = ctx.reshape(B * T, D)
    H1_2d = X2d + (ctx2d @ wo.T)

    Z1 = H1_2d @ w1.T
    A1 = _gelu(Z1)
    Y_pred_2d = H1_2d + (A1 @ w2.T)

    diff = Y_pred_2d - Y_target.reshape(B * T, D)
    loss = float(0.5 * np.mean(diff * diff))

    dY2d = diff / float(B * T * D)

    dw2 = dY2d.T @ A1
    dA1 = dY2d @ w2
    dZ1 = dA1 * _gelu_grad(Z1)
    dw1 = dZ1.T @ H1_2d
    dH1_2d = dY2d + dZ1 @ w1

    dwo = dH1_2d.T @ ctx2d
    dctx = (dH1_2d @ wo).reshape(B, T, D)

    dV = attn.transpose(0, 2, 1) @ dctx
    dattn = dctx @ V.transpose(0, 2, 1)
    dot = np.sum(attn * dattn, axis=-1, keepdims=True)
    dscores = attn * (dattn - dot) * scale

    dQ = dscores @ K
    dK = dscores.transpose(0, 2, 1) @ Q

    dwq = dQ.reshape(B * T, D).T @ X2d
    dwk = dK.reshape(B * T, D).T @ X2d
    dwv = dV.reshape(B * T, D).T @ X2d

    return loss, {
        "wq": dwq,
        "wk": dwk,
        "wv": dwv,
        "wo": dwo,
        "w1": dw1,
        "w2": dw2,
    }


def make_synthetic_dataset(
    n_train: int = 128,
    n_val: int = 64,
    seq_len: int = 8,
    d_model: int = 32,
    d_ff: int = 64,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a deterministic teacher-student Attention+MLP dataset."""
    rng = np.random.default_rng(seed)
    teacher = init_block_weights(d_model, d_ff, rng)
    tw = teacher.as_dict()

    def _gen(n: int) -> Tuple[np.ndarray, np.ndarray]:
        X = rng.normal(0.0, 1.0, (n, seq_len, d_model))
        X2d = X.reshape(n * seq_len, d_model)
        Q = (X2d @ tw["wq"].T).reshape(n, seq_len, d_model)
        K = (X2d @ tw["wk"].T).reshape(n, seq_len, d_model)
        V = (X2d @ tw["wv"].T).reshape(n, seq_len, d_model)
        attn = _softmax((Q @ K.transpose(0, 2, 1)) / np.sqrt(d_model), axis=-1)
        ctx = (attn @ V).reshape(n * seq_len, d_model)
        H1_2d = X2d + (ctx @ tw["wo"].T)
        A1 = _gelu(H1_2d @ tw["w1"].T)
        Y = (H1_2d + (A1 @ tw["w2"].T)).reshape(n, seq_len, d_model)
        Y += rng.normal(0.0, 0.02, Y.shape)
        return X, Y

    X_tr, Y_tr = _gen(n_train)
    X_val, Y_val = _gen(n_val)
    return X_tr, Y_tr, X_val, Y_val


def run_training_regime(
    regime: str,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    init_weights: TransformerBlockWeights,
    steps: int = 400,
    batch_size: int = 16,
    lr: float = 1.5e-2,
    seed: int = 123,
) -> Dict[str, float]:
    """Run one sparse or dense training regime for `steps` iterations and return exact metrics."""
    rng = np.random.default_rng(seed)
    w = init_weights.clone().as_dict()
    names = list(w.keys())

    m_opt = {k: np.zeros_like(v) for k, v in w.items()}
    v_opt = {k: np.zeros_like(v) for k, v in w.items()}
    beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 1e-4

    masks: Dict[str, np.ndarray] = {}
    prev_pattern_idx: Dict[str, np.ndarray | None] = {k: None for k in names}
    score_ema: Dict[str, np.ndarray] = {k: (w[k] ** 2).copy() for k in names}

    is_rigl = regime.startswith("rigl_")
    if is_rigl:
        rigl_sparsity = int(regime.split("_")[1]) / 100.0
        for k in names:
            masks[k] = random_unstructured_mask(w[k].shape, rigl_sparsity, rng)
            w[k] *= masks[k]
    else:
        for k in names:
            masks[k] = np.ones_like(w[k], dtype=np.uint8)

    total_params = sum(v.size for v in w.values())
    flip_rates: List[float] = []
    retentions: List[float] = []
    total_dead_blocks = 0
    t24_valid_steps = 0
    sparse_steps = 0

    n_train = X_tr.shape[0]
    warmup_steps = int(0.20 * steps) if regime == "dd_t24_curriculum" else 0
    freeze_step = int(0.65 * steps) if regime in ("exact_t24_hyst_ste", "dd_t24_curriculum") else steps
    srste_lambda_std = 2e-4
    srste_lambda_hyst = 1e-2
    ema_decay = 0.70
    hyst_tau = 0.08
    rigl_delta_t = 20

    for step in range(1, steps + 1):
        lr_t = lr * 0.5 * (1.0 + np.cos(np.pi * (step - 1) / steps))
        b_idx = rng.integers(0, n_train, size=batch_size)
        Xb, Yb = X_tr[b_idx], Y_tr[b_idx]

        eff_w: Dict[str, np.ndarray] = {}
        new_masks: Dict[str, np.ndarray] = {}
        step_dead = 0

        in_dense_phase = (regime == "dense_bf16") or (
            regime == "dd_t24_curriculum" and step <= warmup_steps
        )
        in_locked_phase = (
            regime in ("exact_t24_hyst_ste", "dd_t24_curriculum") and step > freeze_step
        )

        if regime == "dd_t24_curriculum" and step == warmup_steps + 1:
            for k in names:
                score_ema[k] = (w[k] ** 2).copy()
                prev_pattern_idx[k] = None

        if in_dense_phase:
            for k in names:
                new_masks[k] = np.ones_like(w[k], dtype=np.uint8)
                eff_w[k] = w[k]
        elif in_locked_phase:
            for k in names:
                new_masks[k] = masks[k]
                eff_w[k] = w[k] * masks[k]
        elif regime == "fwd_24_srste":
            for k in names:
                new_masks[k] = row_24_mask(w[k])
                eff_w[k] = w[k] * new_masks[k]
        elif regime == "greedy_t24_undamped":
            for k in names:
                mk, dead = greedy_transposable_24_mask(w[k], allow_dead_end=True)
                new_masks[k] = mk
                eff_w[k] = w[k] * mk
                step_dead += dead
        elif regime == "exact_t24_undamped":
            for k in names:
                mk = exact_transposable_24_mask(w[k], metric="l2")
                new_masks[k] = mk
                eff_w[k] = w[k] * mk
        elif regime in ("exact_t24_hyst_ste", "dd_t24_curriculum"):
            for k in names:
                score_ema[k] = ema_decay * score_ema[k] + (1.0 - ema_decay) * (w[k] ** 2)
                mk, p_idx = hysteresis_transposable_24_mask(
                    score_ema[k], prev_pattern_idx[k], hysteresis_tau=hyst_tau
                )
                prev_pattern_idx[k] = p_idx
                new_masks[k] = mk
                eff_w[k] = w[k] * mk
        elif is_rigl:
            for k in names:
                new_masks[k] = masks[k]
                eff_w[k] = w[k] * masks[k]
        else:
            raise ValueError(f"Unknown regime: {regime}")

        _, grads = forward_backward(Xb, Yb, eff_w, use_bf16=True)

        if is_rigl and step % rigl_delta_t == 0 and step < int(0.85 * steps):
            drop_frac = 0.30 * 0.5 * (1.0 + np.cos(np.pi * step / (0.85 * steps)))
            for k in names:
                new_masks[k] = rigl_update_mask(w[k], grads[k], masks[k], drop_frac)

        if not in_dense_phase:
            sparse_steps += 1
            if step > warmup_steps + 1:
                flips = sum(int(np.sum(new_masks[k] != masks[k])) for k in names)
                flip_rates.append(flips / total_params)
            if step % 25 == 0 or step == steps:
                ret = np.mean([frobenius_retention(w[k], new_masks[k]) for k in names])
                retentions.append(float(ret))
            if regime in (
                "greedy_t24_undamped",
                "exact_t24_undamped",
                "exact_t24_hyst_ste",
                "dd_t24_curriculum",
            ):
                if all(is_valid_transposable_24(new_masks[k]) for k in names):
                    t24_valid_steps += 1
        total_dead_blocks += step_dead
        masks = new_masks

        for k in names:
            g = grads[k]
            if is_rigl or in_locked_phase:
                g = g * masks[k]
            elif regime == "fwd_24_srste":
                g = g + srste_lambda_std * (1.0 - masks[k]) * w[k]
            elif regime in ("exact_t24_hyst_ste", "dd_t24_curriculum") and not in_dense_phase:
                g = g + srste_lambda_hyst * (1.0 - masks[k]) * w[k]

            m_opt[k] = beta1 * m_opt[k] + (1.0 - beta1) * g
            v_opt[k] = beta2 * v_opt[k] + (1.0 - beta2) * (g * g)
            m_hat = m_opt[k] / (1.0 - beta1 ** step)
            v_hat = v_opt[k] / (1.0 - beta2 ** step)
            w[k] -= lr_t * (m_hat / (np.sqrt(v_hat) + eps) + wd * w[k])
            if is_rigl:
                w[k] *= masks[k]

    eval_w = {k: (w[k] if regime == "dense_bf16" else w[k] * masks[k]) for k in names}
    val_loss, _ = forward_backward(X_val, Y_val, eval_w, use_bf16=True)
    train_loss, _ = forward_backward(X_tr, Y_tr, eval_w, use_bf16=True)

    achieved_sparsity = 1.0 - (
        sum(float(np.sum(masks[k])) for k in names) / float(total_params)
    )
    mean_flip_rate = float(np.mean(flip_rates)) if flip_rates else 0.0
    late_flip_rate = float(np.mean(flip_rates[-100:])) if len(flip_rates) >= 100 else mean_flip_rate
    mean_retention = float(np.mean(retentions)) if retentions else 1.0

    return {
        "val_loss": float(val_loss),
        "train_loss": float(train_loss),
        "achieved_sparsity": float(achieved_sparsity),
        "mean_mask_flip_rate": mean_flip_rate,
        "late_mask_flip_rate": late_flip_rate,
        "mean_frobenius_retention": mean_retention,
        "total_dead_blocks": int(total_dead_blocks),
        "t24_valid_step_ratio": (
            float(t24_valid_steps) / float(sparse_steps) if sparse_steps > 0 else 1.0
        ),
    }
