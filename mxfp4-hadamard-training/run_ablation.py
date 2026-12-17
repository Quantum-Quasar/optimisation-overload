"""Controlled ablation experiments for Native MXFP4 Training with Online FWHT & SR.

Experiment A: Outlier-Injected Linear Layer Micro-Benchmark
  Measures forward/backward relative MSE, SQNR (dB), gradient cosine similarity,
  and Monte Carlo bias-variance decomposition across:
    1. FP32 Baseline
    2. Naive MXFP4 (RTNE, no FWHT)
    3. MXFP4 + Online FWHT (RTNE)
    4. MXFP4 + SR (no FWHT)
    5. MXFP4 + Online FWHT + SR (all GEMMs)
    6. MXFP4 + Online FWHT + Bwd-SR (Fprop RTNE, Bwd SR)
    7. MXFP4 + Online FWHT + Bwd-SR (ocp_floor scale)

Experiment B: 2-Layer Causal Transformer Training Ablation
  Trains a 2-layer Decoder-Only Transformer (RMSNorm, Causal MHA, SiLU-MLP,
  AdamW + cosine LR) on a structured associative-recall + Markov sequence modeling
  task with emergent channel-outlier scaling, comparing:
    1. FP32 Baseline
    2. BF16 Baseline
    3. Naive MXFP4 (RTNE, no FWHT)
    4. MXFP4 + Online FWHT (RTNE)
    5. MXFP4 + SR (no FWHT, Bwd-SR)
    6. MXFP4 + Online FWHT + All-SR (Fprop SR + Bwd SR)
    7. MXFP4 + Online FWHT + Bwd-SR (Fprop RTNE + Bwd SR)

Saves JSON metrics (`ablation_results.json`) and a loss-curve figure (`ablation_curves.png`).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mxfp4_sim import mxfp4_matmul, round_bf16


# ---------------------------------------------------------------------------
# Experiment A: Outlier-Injected Linear Layer Micro-Benchmark
# ---------------------------------------------------------------------------

def run_linear_layer_ablation(
    m: int = 256,
    k: int = 256,
    n: int = 256,
    mc_trials: int = 64,
    seed: int = 2026,
) -> dict:
    """Measure Fprop/Dgrad/Wgrad MSE and gradient bias/variance under LLM-style outliers."""
    rng_data = np.random.default_rng(seed)

    # Activations X: Gaussian + 2% persistent channel outliers (25x magnitude)
    x = rng_data.standard_normal((m, k)).astype(np.float32)
    n_out_ch = max(1, int(0.02 * k))
    outlier_cols = rng_data.choice(k, size=n_out_ch, replace=False)
    x[:, outlier_cols] *= 25.0

    # Weights W: Xavier/Kaiming scale
    w = (rng_data.standard_normal((n, k)) / np.sqrt(k)).astype(np.float32)

    # Upstream gradient dY: heavy-tailed Student-t(df=3) + 1.5% token outlier spikes (20x)
    dy = rng_data.standard_t(df=3, size=(m, n)).astype(np.float32)
    dy /= np.std(dy)
    n_out_tok = max(1, int(0.015 * m))
    outlier_rows = rng_data.choice(m, size=n_out_tok, replace=False)
    dy[outlier_rows, :] *= 20.0

    # Exact FP32 references
    y_ref = x @ w.T
    dx_ref = dy @ w
    dw_ref = dy.T @ x

    y_norm2 = float(np.sum(y_ref.astype(np.float64) ** 2))
    dx_norm2 = float(np.sum(dx_ref.astype(np.float64) ** 2))
    dw_norm2 = float(np.sum(dw_ref.astype(np.float64) ** 2))

    # (name, fwd_mode, bwd_mode, use_fwht, scale_mode)
    configs = [
        ("FP32 Baseline", "fp32", "fp32", False, "ceil_max"),
        ("Naive MXFP4 (RTNE, no FWHT)", "rtne", "rtne", False, "ceil_max"),
        ("MXFP4 + Online FWHT (RTNE)", "rtne", "rtne", True, "ceil_max"),
        ("MXFP4 + SR (no FWHT)", "sr", "sr", False, "ceil_max"),
        ("MXFP4 + Online FWHT + All-SR", "sr", "sr", True, "ceil_max"),
        ("MXFP4 + Online FWHT + Bwd-SR", "rtne", "sr", True, "ceil_max"),
        ("MXFP4 + Online FWHT + Bwd-SR (ocp_floor)", "rtne", "sr", True, "ocp_floor"),
    ]

    results = {}
    for name, fwd_mode, bwd_mode, use_fwht, scale_mode in configs:
        if fwd_mode == "fp32":
            results[name] = {
                "fprop_rel_mse": 0.0,
                "fprop_sqnr_db": float("inf"),
                "dgrad_rel_mse": 0.0,
                "dgrad_rel_bias2": 0.0,
                "dgrad_rel_var": 0.0,
                "wgrad_rel_mse": 0.0,
                "wgrad_rel_bias2": 0.0,
                "wgrad_rel_var": 0.0,
                "wgrad_cos_sim": 1.0,
            }
            continue

        trials = mc_trials if ("sr" in (fwd_mode, bwd_mode)) else 1
        rng_q = np.random.default_rng(seed + 100)

        y_samples, dx_samples, dw_samples = [], [], []
        for _ in range(trials):
            y_hat = mxfp4_matmul(
                x, w.T, rounding_a=fwd_mode, rounding_b=fwd_mode,
                use_hadamard=use_fwht, hadamard_block_size=32,
                hadamard_seed=101, scale_mode=scale_mode, rng=rng_q,
            )
            dx_hat = mxfp4_matmul(
                dy, w, rounding_a=bwd_mode, rounding_b=bwd_mode,
                use_hadamard=use_fwht, hadamard_block_size=32,
                hadamard_seed=202, scale_mode=scale_mode, rng=rng_q,
            )
            dw_hat = mxfp4_matmul(
                dy.T, x, rounding_a=bwd_mode, rounding_b=bwd_mode,
                use_hadamard=use_fwht, hadamard_block_size=32,
                hadamard_seed=303, scale_mode=scale_mode, rng=rng_q,
            )
            y_samples.append(y_hat.astype(np.float64))
            dx_samples.append(dx_hat.astype(np.float64))
            dw_samples.append(dw_hat.astype(np.float64))

        y_arr = np.stack(y_samples, axis=0)
        dx_arr = np.stack(dx_samples, axis=0)
        dw_arr = np.stack(dw_samples, axis=0)

        y_mse = float(np.mean(np.sum((y_arr - y_ref) ** 2, axis=(1, 2)))) / y_norm2
        fprop_sqnr = -10.0 * np.log10(max(y_mse, 1e-12))

        dx_mean = np.mean(dx_arr, axis=0)
        dx_bias2 = float(np.sum((dx_mean - dx_ref) ** 2)) / dx_norm2
        dx_var = float(np.mean(np.sum((dx_arr - dx_mean) ** 2, axis=(1, 2)))) / dx_norm2
        dx_mse = dx_bias2 + dx_var

        dw_mean = np.mean(dw_arr, axis=0)
        dw_bias2 = float(np.sum((dw_mean - dw_ref) ** 2)) / dw_norm2
        dw_var = float(np.mean(np.sum((dw_arr - dw_mean) ** 2, axis=(1, 2)))) / dw_norm2
        dw_mse = dw_bias2 + dw_var

        cos_list = []
        dw_ref_flat = dw_ref.ravel().astype(np.float64)
        dw_ref_norm = np.linalg.norm(dw_ref_flat)
        for sample in dw_samples:
            sf = sample.ravel()
            cos_list.append(float(np.dot(sf, dw_ref_flat) / (np.linalg.norm(sf) * dw_ref_norm + 1e-12)))

        results[name] = {
            "fprop_rel_mse": y_mse,
            "fprop_sqnr_db": float(fprop_sqnr),
            "dgrad_rel_mse": dx_mse,
            "dgrad_rel_bias2": dx_bias2,
            "dgrad_rel_var": dx_var,
            "wgrad_rel_mse": dw_mse,
            "wgrad_rel_bias2": dw_bias2,
            "wgrad_rel_var": dw_var,
            "wgrad_cos_sim": float(np.mean(cos_list)),
        }

    return results


# ---------------------------------------------------------------------------
# Experiment B: 2-Layer Causal Transformer in Pure NumPy
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    name: str
    precision: str  # "fp32", "bf16", "mxfp4"
    fwd_rounding: str = "rtne"
    bwd_rounding: str = "rtne"
    use_hadamard: bool = False
    scale_mode: str = "ceil_max"


def quantized_linear_forward(
    x: np.ndarray,
    w: np.ndarray,
    cfg: TrainConfig,
    rng: np.random.Generator,
    h_seed: int,
) -> np.ndarray:
    """Compute Y = X @ W^T where X is (M, K) and W is (N, K)."""
    if cfg.precision == "fp32":
        return x @ w.T
    if cfg.precision == "bf16":
        return round_bf16(round_bf16(x) @ round_bf16(w).T)
    return mxfp4_matmul(
        x, w.T, rounding_a=cfg.fwd_rounding, rounding_b=cfg.fwd_rounding,
        use_hadamard=cfg.use_hadamard, hadamard_block_size=32,
        hadamard_seed=h_seed, scale_mode=cfg.scale_mode, rng=rng,
    )


def quantized_linear_backward(
    dy: np.ndarray,
    x: np.ndarray,
    w: np.ndarray,
    cfg: TrainConfig,
    rng: np.random.Generator,
    h_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dX = dY @ W and dW = dY^T @ X."""
    if cfg.precision == "fp32":
        return dy @ w, dy.T @ x
    if cfg.precision == "bf16":
        dy_b = round_bf16(dy)
        return round_bf16(dy_b @ round_bf16(w)), round_bf16(dy_b.T @ round_bf16(x))
    # Dgrad: contracting dim N (SR on upstream gradient dy, RTNE/SR on W)
    dx = mxfp4_matmul(
        dy, w, rounding_a=cfg.bwd_rounding, rounding_b=cfg.bwd_rounding,
        use_hadamard=cfg.use_hadamard, hadamard_block_size=32,
        hadamard_seed=h_seed + 1, scale_mode=cfg.scale_mode, rng=rng,
    )
    # Wgrad: contracting dim M (tokens)
    dw = mxfp4_matmul(
        dy.T, x, rounding_a=cfg.bwd_rounding, rounding_b=cfg.bwd_rounding,
        use_hadamard=cfg.use_hadamard, hadamard_block_size=32,
        hadamard_seed=h_seed + 2, scale_mode=cfg.scale_mode, rng=rng,
    )
    return dx, dw


def rmsnorm_forward(x: np.ndarray, g: np.ndarray, eps: float = 1e-5):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + eps)
    x_norm = x * inv_rms
    y = x_norm * g
    return y, (x, inv_rms, x_norm, g)


def rmsnorm_backward(dy: np.ndarray, cache):
    x, inv_rms, x_norm, g = cache
    dg = np.sum(dy * x_norm, axis=tuple(range(dy.ndim - 1)))
    dx_norm = dy * g
    mean_dot = np.mean(dx_norm * x_norm, axis=-1, keepdims=True)
    dx = (dx_norm - x_norm * mean_dot) * inv_rms
    return dx, dg


def silu_forward(x: np.ndarray):
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
    return x * sig, (x, sig)


def silu_backward(dy: np.ndarray, cache):
    x, sig = cache
    return dy * (sig * (1.0 + x * (1.0 - sig)))


def softmax_forward(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=-1, keepdims=True)


class TinyTransformer:
    """2-Layer Causal Decoder Transformer with RMSNorm, Causal MHA, and SiLU MLP."""

    def __init__(
        self,
        vocab_size: int = 64,
        seq_len: int = 32,
        d_model: int = 64,
        n_heads: int = 2,
        d_ff: int = 128,
        n_layers: int = 2,
        seed: int = 42,
        outlier_gain: float = 10.0,
    ):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ff = d_ff
        self.n_layers = n_layers

        rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {}

        self.params["w_tok"] = (rng.standard_normal((vocab_size, d_model)) * 0.1).astype(np.float32)
        self.params["w_pos"] = (rng.standard_normal((seq_len, d_model)) * 0.05).astype(np.float32)

        for l in range(n_layers):
            s_attn = np.float32(1.0 / np.sqrt(d_model))
            s_ff = np.float32(1.0 / np.sqrt(d_ff))
            self.params[f"l{l}_ln1"] = np.ones((d_model,), dtype=np.float32)
            # Persistent high-magnitude RMSNorm channels mirroring LLM massive activations
            self.params[f"l{l}_ln1"][[3 % d_model, (d_model // 2 + 5) % d_model]] = np.float32(outlier_gain)

            self.params[f"l{l}_wq"] = (rng.standard_normal((d_model, d_model)) * s_attn).astype(np.float32)
            self.params[f"l{l}_wk"] = (rng.standard_normal((d_model, d_model)) * s_attn).astype(np.float32)
            self.params[f"l{l}_wv"] = (rng.standard_normal((d_model, d_model)) * s_attn).astype(np.float32)
            self.params[f"l{l}_wo"] = (rng.standard_normal((d_model, d_model)) * s_attn).astype(np.float32)

            self.params[f"l{l}_ln2"] = np.ones((d_model,), dtype=np.float32)
            self.params[f"l{l}_ln2"][[7 % d_model, (d_model // 2 + 13) % d_model]] = np.float32(outlier_gain)

            self.params[f"l{l}_w1"] = (rng.standard_normal((d_ff, d_model)) * s_attn).astype(np.float32)
            self.params[f"l{l}_w2"] = (rng.standard_normal((d_model, d_ff)) * s_ff).astype(np.float32)

        self.params["ln_f"] = np.ones((d_model,), dtype=np.float32)
        self.params["w_head"] = (rng.standard_normal((vocab_size, d_model)) * (1.0 / np.sqrt(d_model))).astype(np.float32)
        self.causal_mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float32), k=1)[None, None, :, :]

    def forward_and_backward(
        self,
        tokens: np.ndarray,
        targets: np.ndarray,
        cfg: TrainConfig,
        rng: np.random.Generator,
        compute_grads: bool = True,
    ) -> tuple[float, dict[str, np.ndarray]]:
        b, t = tokens.shape
        m = b * t
        d = self.d_model
        nh = self.n_heads
        dh = self.d_head

        x = self.params["w_tok"][tokens] + self.params["w_pos"][:t][None, :, :]
        caches = []
        for l in range(self.n_layers):
            h_seed_base = 1000 + l * 100
            x_ln1, ln1_cache = rmsnorm_forward(x, self.params[f"l{l}_ln1"])
            x_ln1_2d = x_ln1.reshape(m, d)

            q = quantized_linear_forward(x_ln1_2d, self.params[f"l{l}_wq"], cfg, rng, h_seed_base + 10)
            k = quantized_linear_forward(x_ln1_2d, self.params[f"l{l}_wk"], cfg, rng, h_seed_base + 20)
            v = quantized_linear_forward(x_ln1_2d, self.params[f"l{l}_wv"], cfg, rng, h_seed_base + 30)

            qh = q.reshape(b, t, nh, dh).transpose(0, 2, 1, 3)
            kh = k.reshape(b, t, nh, dh).transpose(0, 2, 1, 3)
            vh = v.reshape(b, t, nh, dh).transpose(0, 2, 1, 3)

            scale = np.float32(1.0 / np.sqrt(dh))
            scores = np.matmul(qh, kh.transpose(0, 1, 3, 2)) * scale + self.causal_mask[:, :, :t, :t]
            attn = softmax_forward(scores)
            ctx_h = np.matmul(attn, vh)
            ctx = ctx_h.transpose(0, 2, 1, 3).reshape(m, d)

            o = quantized_linear_forward(ctx, self.params[f"l{l}_wo"], cfg, rng, h_seed_base + 40)
            x_mid = x + o.reshape(b, t, d)

            x_ln2, ln2_cache = rmsnorm_forward(x_mid, self.params[f"l{l}_ln2"])
            x_ln2_2d = x_ln2.reshape(m, d)

            h1_pre = quantized_linear_forward(x_ln2_2d, self.params[f"l{l}_w1"], cfg, rng, h_seed_base + 50)
            h1, silu_cache = silu_forward(h1_pre)
            h2 = quantized_linear_forward(h1, self.params[f"l{l}_w2"], cfg, rng, h_seed_base + 60)
            x = x_mid + h2.reshape(b, t, d)

            caches.append((
                ln1_cache, x_ln1_2d, qh, kh, vh, attn, ctx,
                ln2_cache, x_ln2_2d, silu_cache, h1,
            ))

        x_f, lnf_cache = rmsnorm_forward(x, self.params["ln_f"])
        x_f_2d = x_f.reshape(m, d)
        logits = x_f_2d @ self.params["w_head"].T

        probs = softmax_forward(logits)
        targets_flat = targets.reshape(-1)
        log_probs = -np.log(np.clip(probs[np.arange(m), targets_flat], 1e-12, 1.0))
        loss = float(np.mean(log_probs))

        if not compute_grads:
            return loss, {}

        grads: dict[str, np.ndarray] = {}
        dlogits = probs
        dlogits[np.arange(m), targets_flat] -= 1.0
        dlogits /= np.float32(m)

        grads["w_head"] = dlogits.T @ x_f_2d
        dx_f = (dlogits @ self.params["w_head"]).reshape(b, t, d)
        dx, grads["ln_f"] = rmsnorm_backward(dx_f, lnf_cache)

        for l in reversed(range(self.n_layers)):
            h_seed_base = 1000 + l * 100
            (
                ln1_cache, x_ln1_2d, qh, kh, vh, attn, ctx,
                ln2_cache, x_ln2_2d, silu_cache, h1,
            ) = caches[l]

            dh2 = dx.reshape(m, d)
            dh1, grads[f"l{l}_w2"] = quantized_linear_backward(
                dh2, h1, self.params[f"l{l}_w2"], cfg, rng, h_seed_base + 60
            )
            dh1_pre = silu_backward(dh1, silu_cache)
            dx_ln2_2d, grads[f"l{l}_w1"] = quantized_linear_backward(
                dh1_pre, x_ln2_2d, self.params[f"l{l}_w1"], cfg, rng, h_seed_base + 50
            )
            dx_ln2, grads[f"l{l}_ln2"] = rmsnorm_backward(dx_ln2_2d.reshape(b, t, d), ln2_cache)
            dx_mid = dx + dx_ln2

            do = dx_mid.reshape(m, d)
            dctx, grads[f"l{l}_wo"] = quantized_linear_backward(
                do, ctx, self.params[f"l{l}_wo"], cfg, rng, h_seed_base + 40
            )
            dctx_h = dctx.reshape(b, t, nh, dh).transpose(0, 2, 1, 3)

            dattn = np.matmul(dctx_h, vh.transpose(0, 1, 3, 2))
            dvh = np.matmul(attn.transpose(0, 1, 3, 2), dctx_h)

            dot_da = np.sum(dattn * attn, axis=-1, keepdims=True)
            dscores = attn * (dattn - dot_da) * np.float32(1.0 / np.sqrt(dh))

            dqh = np.matmul(dscores, kh)
            dkh = np.matmul(dscores.transpose(0, 1, 3, 2), qh)

            dq = dqh.transpose(0, 2, 1, 3).reshape(m, d)
            dk = dkh.transpose(0, 2, 1, 3).reshape(m, d)
            dv = dvh.transpose(0, 2, 1, 3).reshape(m, d)

            dxq, grads[f"l{l}_wq"] = quantized_linear_backward(
                dq, x_ln1_2d, self.params[f"l{l}_wq"], cfg, rng, h_seed_base + 10
            )
            dxk, grads[f"l{l}_wk"] = quantized_linear_backward(
                dk, x_ln1_2d, self.params[f"l{l}_wk"], cfg, rng, h_seed_base + 20
            )
            dxv, grads[f"l{l}_wv"] = quantized_linear_backward(
                dv, x_ln1_2d, self.params[f"l{l}_wv"], cfg, rng, h_seed_base + 30
            )
            dx_ln1, grads[f"l{l}_ln1"] = rmsnorm_backward((dxq + dxk + dxv).reshape(b, t, d), ln1_cache)
            dx = dx_mid + dx_ln1

        grads["w_pos"] = np.zeros_like(self.params["w_pos"])
        grads["w_pos"][:t] = np.sum(dx, axis=0)
        grads["w_tok"] = np.zeros_like(self.params["w_tok"])
        np.add.at(grads["w_tok"], tokens, dx)

        return loss, grads


def verify_transformer_gradients() -> None:
    """Finite-difference check on FP32 Transformer backward pass."""
    model = TinyTransformer(vocab_size=16, seq_len=8, d_model=32, n_heads=2, d_ff=64, n_layers=1, seed=7)
    rng = np.random.default_rng(7)
    tokens = rng.integers(0, 16, size=(2, 8))
    targets = rng.integers(0, 16, size=(2, 8))
    cfg = TrainConfig("fp32", "fp32")

    _, grads = model.forward_and_backward(tokens, targets, cfg, rng)
    eps = 1e-3
    for key in ["l0_wq", "l0_wo", "l0_w1", "l0_w2", "l0_ln1", "w_head"]:
        p = model.params[key]
        idx = tuple(0 for _ in p.shape)
        orig = p[idx]
        p[idx] = orig + eps
        lp, _ = model.forward_and_backward(tokens, targets, cfg, rng, compute_grads=False)
        p[idx] = orig - eps
        lm, _ = model.forward_and_backward(tokens, targets, cfg, rng, compute_grads=False)
        p[idx] = orig
        num_g = (lp - lm) / (2 * eps)
        ana_g = float(grads[key][idx])
        err = abs(num_g - ana_g) / max(abs(num_g), abs(ana_g), 1e-6)
        assert err < 2e-2, f"Grad check failed for {key}: num={num_g}, ana={ana_g}, err={err}"
    print("[PASS] verify_transformer_gradients (finite-difference check)")


def generate_synthetic_lm_dataset(
    n_sequences: int,
    seq_len: int = 32,
    vocab_size: int = 64,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a low-entropy structured LM dataset mixing sharp Markov motifs and associative recall."""
    rng = np.random.default_rng(seed)

    # Sharp deterministic-dominant Markov transition table (entropy ~ 1.0 nat)
    probs = np.full((vocab_size, vocab_size), 0.08 / (vocab_size - 2), dtype=np.float64)
    for i in range(vocab_size):
        nxt1 = (i + 1) % vocab_size
        nxt2 = (i * 3 + 7) % vocab_size
        if nxt2 == nxt1:
            nxt2 = (nxt1 + 1) % vocab_size
        probs[i, nxt1] = 0.68
        probs[i, nxt2] = 0.24
    probs /= probs.sum(axis=-1, keepdims=True)
    cdf = np.cumsum(probs, axis=-1)

    seqs = np.empty((n_sequences, seq_len + 1), dtype=np.int64)
    for s in range(n_sequences):
        tok = int(rng.integers(0, vocab_size))
        seqs[s, 0] = tok
        for t in range(1, seq_len + 1):
            u = rng.random()
            tok = min(int(np.searchsorted(cdf[tok], u)), vocab_size - 1)
            seqs[s, t] = tok

        # Inject 3 associative-recall pairs (requires attention copying + MLP routing)
        for k_pos, q_pos in [(1, 14), (4, 20), (8, 26)]:
            if q_pos + 1 <= seq_len:
                seqs[s, q_pos] = seqs[s, k_pos]
                seqs[s, q_pos + 1] = seqs[s, k_pos + 1]

    return seqs[:, :-1], seqs[:, 1:]


def run_transformer_training_ablation(
    steps: int = 250,
    batch_size: int = 16,
    lr: float = 5e-3,
    seed: int = 42,
) -> dict:
    """Train 2-layer Transformer across 7 precision configurations with identical data & init."""
    train_x, train_y = generate_synthetic_lm_dataset(n_sequences=2048, seq_len=32, vocab_size=64, seed=100)
    val_x, val_y = generate_synthetic_lm_dataset(n_sequences=256, seq_len=32, vocab_size=64, seed=200)

    configs = [
        TrainConfig("FP32 Baseline", "fp32"),
        TrainConfig("BF16 Baseline", "bf16"),
        TrainConfig("Naive MXFP4 (RTNE, no FWHT)", "mxfp4", fwd_rounding="rtne", bwd_rounding="rtne", use_hadamard=False),
        TrainConfig("MXFP4 + Online FWHT (RTNE)", "mxfp4", fwd_rounding="rtne", bwd_rounding="rtne", use_hadamard=True),
        TrainConfig("MXFP4 + Bwd-SR (no FWHT)", "mxfp4", fwd_rounding="rtne", bwd_rounding="sr", use_hadamard=False),
        TrainConfig("MXFP4 + Online FWHT + All-SR", "mxfp4", fwd_rounding="sr", bwd_rounding="sr", use_hadamard=True),
        TrainConfig("MXFP4 + Online FWHT + Bwd-SR", "mxfp4", fwd_rounding="rtne", bwd_rounding="sr", use_hadamard=True),
    ]

    all_results = {}
    for cfg in configs:
        t0 = time.perf_counter()
        model = TinyTransformer(
            vocab_size=64, seq_len=32, d_model=64, n_heads=2, d_ff=128, n_layers=2,
            seed=seed, outlier_gain=10.0,
        )
        rng_batch = np.random.default_rng(seed + 1)
        rng_quant = np.random.default_rng(seed + 2)

        m_state = {k: np.zeros_like(v) for k, v in model.params.items()}
        v_state = {k: np.zeros_like(v) for k, v in model.params.items()}
        beta1, beta2, eps_adam, wd = 0.9, 0.999, 1e-8, 0.01

        train_losses, val_steps, val_losses = [], [], []

        for step in range(1, steps + 1):
            idx = rng_batch.integers(0, len(train_x), size=batch_size)
            loss, grads = model.forward_and_backward(train_x[idx], train_y[idx], cfg, rng_quant)
            train_losses.append(loss)

            if step <= 15:
                cur_lr = lr * (step / 15.0)
            else:
                prog = (step - 15) / max(1, steps - 15)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog)))

            total_norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            clip_coef = min(1.0, 1.0 / (total_norm + 1e-6))

            b1_corr = 1.0 - beta1 ** step
            b2_corr = 1.0 - beta2 ** step
            for k, p in model.params.items():
                g = grads[k] * clip_coef
                m_state[k] = beta1 * m_state[k] + (1.0 - beta1) * g
                v_state[k] = beta2 * v_state[k] + (1.0 - beta2) * (g * g)
                m_hat = m_state[k] / b1_corr
                v_hat = v_state[k] / b2_corr
                if p.ndim >= 2:
                    p *= (1.0 - cur_lr * wd)
                p -= cur_lr * m_hat / (np.sqrt(v_hat) + eps_adam)

            if step == 1 or step % 25 == 0 or step == steps:
                val_loss, _ = model.forward_and_backward(
                    val_x, val_y, TrainConfig("eval", "fp32"), rng_quant, compute_grads=False
                )
                val_steps.append(step)
                val_losses.append(val_loss)

        elapsed = time.perf_counter() - t0
        final_train_floor = float(np.mean(train_losses[-40:]))
        final_val = float(val_losses[-1])
        min_val = float(np.min(val_losses))

        all_results[cfg.name] = {
            "train_losses": train_losses,
            "val_steps": val_steps,
            "val_losses": val_losses,
            "final_train_floor_40": final_train_floor,
            "final_val_loss": final_val,
            "best_val_loss": min_val,
            "elapsed_sec": elapsed,
        }
        print(
            f"  {cfg.name:<32s} | final_val={final_val:.4f} | best_val={min_val:.4f} "
            f"| train_floor={final_train_floor:.4f} | {elapsed:.1f}s"
        )

    return all_results


def plot_training_curves(train_results: dict, out_path: Path) -> None:
    """Save a crisp 2-panel validation + smoothed training loss comparison plot."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)

    styles = {
        "FP32 Baseline": ("#111827", "-", 2.2),
        "BF16 Baseline": ("#6b7280", "--", 1.8),
        "Naive MXFP4 (RTNE, no FWHT)": ("#dc2626", "-", 2.0),
        "MXFP4 + Online FWHT (RTNE)": ("#ea580c", "-.", 2.0),
        "MXFP4 + Bwd-SR (no FWHT)": ("#2563eb", ":", 2.0),
        "MXFP4 + Online FWHT + All-SR": ("#9333ea", "--", 1.9),
        "MXFP4 + Online FWHT + Bwd-SR": ("#059669", "-", 2.4),
    }

    for name, res in train_results.items():
        color, ls, lw = styles[name]
        tl = np.array(res["train_losses"])
        ema = np.empty_like(tl)
        ema[0] = tl[0]
        for i in range(1, len(tl)):
            ema[i] = 0.88 * ema[i - 1] + 0.12 * tl[i]
        axes[0].plot(np.arange(1, len(tl) + 1), ema, label=name, color=color, linestyle=ls, linewidth=lw)
        axes[1].plot(res["val_steps"], res["val_losses"], label=name, color=color, linestyle=ls, linewidth=lw, marker="o", markersize=3)

    axes[0].set_title("Training Loss (EMA-smoothed)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Validation Loss (2-Layer Transformer)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.0, loc="upper right", frameon=True)

    fig.suptitle("Native MXFP4 Training Ablation: Online FWHT & Stochastic Rounding", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    verify_transformer_gradients()

    print("\n=== Experiment A: Outlier-Injected Linear Layer (256x256x256, 64 MC trials) ===")
    lin_res = run_linear_layer_ablation(m=256, k=256, n=256, mc_trials=64, seed=2026)
    header = (
        f"{'Configuration':<42s} | {'Fwd MSE':>8s} | {'SQNR(dB)':>8s} | "
        f"{'dW MSE':>8s} | {'dW Bias2':>8s} | {'dW Var':>8s} | {'dW Cos':>7s}"
    )
    print(header)
    print("-" * len(header))
    for name, r in lin_res.items():
        sqnr_str = "inf" if np.isinf(r["fprop_sqnr_db"]) else f"{r['fprop_sqnr_db']:8.2f}"
        print(
            f"{name:<42s} | {r['fprop_rel_mse']:8.5f} | {sqnr_str:>8s} | "
            f"{r['wgrad_rel_mse']:8.5f} | {r['wgrad_rel_bias2']:8.5f} | "
            f"{r['wgrad_rel_var']:8.5f} | {r['wgrad_cos_sim']:7.4f}"
        )

    print("\n=== Experiment B: 2-Layer Causal Transformer Training (250 steps, B=16, L=32) ===")
    train_res = run_transformer_training_ablation(steps=250, batch_size=16, lr=5e-3, seed=42)

    fp32_val = train_res["FP32 Baseline"]["final_val_loss"]
    print("\n--- Validation Loss Gap vs FP32 Baseline ---")
    for name, r in train_res.items():
        gap_pct = 100.0 * (r["final_val_loss"] - fp32_val) / fp32_val
        print(f"  {name:<32s} | final_val={r['final_val_loss']:.4f} | gap={gap_pct:+.2f}%")

    plot_training_curves(train_res, out_dir / "ablation_curves.png")

    summary = {
        "experiment_a_linear_layer": lin_res,
        "experiment_b_transformer": {
            k: {
                "final_val_loss": v["final_val_loss"],
                "best_val_loss": v["best_val_loss"],
                "final_train_floor_40": v["final_train_floor_40"],
                "val_loss_gap_vs_fp32_pct": 100.0 * (v["final_val_loss"] - fp32_val) / fp32_val,
                "elapsed_sec": v["elapsed_sec"],
            }
            for k, v in train_res.items()
        },
    }
    with open(out_dir / "ablation_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved results to {out_dir / 'ablation_results.json'} and {out_dir / 'ablation_curves.png'}")


if __name__ == "__main__":
    main()
