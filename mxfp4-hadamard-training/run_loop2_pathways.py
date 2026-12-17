"""Loop 2 Deep Research: Competing Mathematical & Algorithmic Pathways for Native FP4 Training.

Evaluates 4 pathways across (1) an outlier-injected 256x256x256 linear micro-benchmark
(64 Monte Carlo trials) and (2) a 700-step long-horizon 2-layer Causal Transformer training
run to test late-training loss-floor divergence:

  - Pathway A: Decoupled Hadamard Width B in {32, 64, 128} vs. Block-32 E8M0 scale.
  - Pathway B: 2D Block-32x32 Weight Scaling & Dual-Axis Hadamard (R_N W R_K^T) for
               Fprop/Dgrad weight consistency without double-quantizing master weights.
  - Pathway C: NVIDIA Blackwell NVFP4 (Block-16 FP8-E4M3 micro-scales + FP32 global scale)
               vs. OCP MXFP4 (Block-32 E8M0 ceil_max and ocp_floor).
  - Pathway D: Selective MXFP8 Fallback (MLP w2 only vs. last transformer block) across a
               700-step horizon to map the compute-vs-accuracy Pareto knee.

Saves `loop2_results.json` and `loop2_pathways.png`.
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

from mxfp4_sim import (
    dual_hadamard_2d_prepare_weight,
    mxfp4_matmul,
    mxfp8_matmul,
    nvfp4_matmul,
    quantize_dequantize_mxfp4,
    rht,
    rht_inverse,
    round_bf16,
)
from run_ablation import (
    TinyTransformer,
    generate_synthetic_lm_dataset,
    rmsnorm_backward,
    rmsnorm_forward,
    silu_backward,
    silu_forward,
    softmax_forward,
)


# ---------------------------------------------------------------------------
# Part 1: Linear-Layer Micro-Benchmark Across Pathways A, B, C, D
# ---------------------------------------------------------------------------

def run_loop2_linear_benchmark(
    m: int = 256,
    k: int = 256,
    n: int = 256,
    mc_trials: int = 64,
    seed: int = 2026,
) -> dict:
    """Compare Pathways A, B, C, D on an outlier-injected 256x256x256 linear layer."""
    rng_data = np.random.default_rng(seed)

    # Activations X: Gaussian + 2% persistent 25x channel outliers
    x = rng_data.standard_normal((m, k)).astype(np.float32)
    outlier_cols = rng_data.choice(k, size=max(1, int(0.02 * k)), replace=False)
    x[:, outlier_cols] *= 25.0

    # Weights W: Xavier/Kaiming scale
    w = (rng_data.standard_normal((n, k)) / np.sqrt(k)).astype(np.float32)

    # Upstream gradient dY: Student-t(df=3) + 1.5% 20x token spikes
    dy = rng_data.standard_t(df=3, size=(m, n)).astype(np.float32)
    dy /= np.std(dy)
    outlier_rows = rng_data.choice(m, size=max(1, int(0.015 * m)), replace=False)
    dy[outlier_rows, :] *= 20.0

    y_ref = x @ w.T
    dx_ref = dy @ w
    dw_ref = dy.T @ x

    y_norm2 = float(np.sum(y_ref.astype(np.float64) ** 2))
    dx_norm2 = float(np.sum(dx_ref.astype(np.float64) ** 2))
    dw_norm2 = float(np.sum(dw_ref.astype(np.float64) ** 2))
    w_norm2 = float(np.sum(w.astype(np.float64) ** 2))

    # Measure 1D Fprop/Dgrad weight inconsistency: ||Q_K(W) - Q_N(W)||_F^2 / ||W||_F^2
    wq_k = quantize_dequantize_mxfp4(w, rounding="rtne", scale_mode="ceil_max")
    wq_n = quantize_dequantize_mxfp4(w.T, rounding="rtne", scale_mode="ceil_max").T
    w_1d_mismatch = float(np.sum((wq_k - wq_n) ** 2)) / w_norm2

    specs = [
        ("MXFP4 + FWHT(B=32) + Bwd-SR [L1 Base]", "mxfp4", 32, True, "ceil_max"),
        ("Pathway A: MXFP4 + FWHT(B=64) + Bwd-SR", "mxfp4", 64, True, "ceil_max"),
        ("Pathway A: MXFP4 + FWHT(B=128) + Bwd-SR", "mxfp4", 128, True, "ceil_max"),
        ("Pathway B: MXFP4 2D-W(32x32) no-Had", "mxfp4_2d", 32, False, "ceil_max"),
        ("Pathway B: MXFP4 2D-W(32x32) + Dual-Had", "mxfp4_2d", 32, True, "ceil_max"),
        ("Pathway C: NVFP4 (Blk16 E4M3) no-FWHT", "nvfp4", 32, False, "ceil"),
        ("Pathway C: NVFP4 (Blk16 E4M3 ceil)+FWHT32", "nvfp4", 32, True, "ceil"),
        ("Pathway C: NVFP4 (Blk16 E4M3 rtne)+FWHT32", "nvfp4", 32, True, "rtne"),
        ("Pathway C Ref: MXFP4 (ocp_floor)+FWHT32", "mxfp4", 32, True, "ocp_floor"),
        ("Pathway D Ref: MXFP8 (E4M3+Blk32 E8M0)", "mxfp8", 32, False, "ceil_max"),
    ]

    results = {"meta_1d_weight_fprop_dgrad_mismatch_rel_mse": w_1d_mismatch}

    for name, kind, hb, use_h, smode in specs:
        rng_q = np.random.default_rng(seed + 500)
        y_samples, dx_samples, dw_samples = [], [], []

        # Precompute single 2D quantized weight for Pathway B (zero Fprop/Dgrad mismatch!)
        if kind == "mxfp4_2d":
            w_q2d, signs_n, signs_k, hb_n, hb_k = dual_hadamard_2d_prepare_weight(
                w, use_dual_hadamard=use_h, hadamard_block_size=hb,
                seed_n=202, seed_k=101, scale_mode=smode,
            )

        for _ in range(mc_trials):
            if kind == "mxfp4":
                y_hat = mxfp4_matmul(
                    x, w.T, rounding_a="rtne", rounding_b="rtne",
                    use_hadamard=use_h, hadamard_block_size=hb, hadamard_seed=101,
                    scale_mode=smode, rng=rng_q,
                )
                dx_hat = mxfp4_matmul(
                    dy, w, rounding_a="sr", rounding_b="sr",
                    use_hadamard=use_h, hadamard_block_size=hb, hadamard_seed=202,
                    scale_mode=smode, rng=rng_q,
                )
                dw_hat = mxfp4_matmul(
                    dy.T, x, rounding_a="sr", rounding_b="sr",
                    use_hadamard=use_h, hadamard_block_size=hb, hadamard_seed=303,
                    scale_mode=smode, rng=rng_q,
                )
            elif kind == "mxfp4_2d":
                if use_h:
                    x_rot_q = quantize_dequantize_mxfp4(
                        rht(x, signs=signs_k, block_size=hb_k), rounding="rtne", scale_mode=smode
                    )
                    y_hat = rht_inverse(x_rot_q @ w_q2d.T, signs=signs_n, block_size=hb_n)

                    dy_rot_q = quantize_dequantize_mxfp4(
                        rht(dy, signs=signs_n, block_size=hb_n), rounding="sr", scale_mode=smode, rng=rng_q
                    )
                    dx_hat = rht_inverse(dy_rot_q @ w_q2d, signs=signs_k, block_size=hb_k)
                else:
                    x_q = quantize_dequantize_mxfp4(x, rounding="rtne", scale_mode=smode)
                    y_hat = x_q @ w_q2d.T
                    dy_q = quantize_dequantize_mxfp4(dy, rounding="sr", scale_mode=smode, rng=rng_q)
                    dx_hat = dy_q @ w_q2d

                # Wgrad does not use W; uses standard online FWHT along M
                dw_hat = mxfp4_matmul(
                    dy.T, x, rounding_a="sr", rounding_b="sr",
                    use_hadamard=use_h, hadamard_block_size=hb, hadamard_seed=303,
                    scale_mode=smode, rng=rng_q,
                )
            elif kind == "nvfp4":
                y_hat = nvfp4_matmul(
                    x, w.T, rounding_a="rtne", rounding_b="rtne",
                    use_hadamard=use_h, hadamard_block_size=hb, hadamard_seed=101,
                    e4m3_scale_mode=smode, rng=rng_q,
                )
                dx_hat = nvfp4_matmul(
                    dy, w, rounding_a="sr", rounding_b="sr",
                    use_hadamard=use_h, hadamard_block_size=hb, hadamard_seed=202,
                    e4m3_scale_mode=smode, rng=rng_q,
                )
                dw_hat = nvfp4_matmul(
                    dy.T, x, rounding_a="sr", rounding_b="sr",
                    use_hadamard=use_h, hadamard_block_size=hb, hadamard_seed=303,
                    e4m3_scale_mode=smode, rng=rng_q,
                )
            elif kind == "mxfp8":
                y_hat = mxfp8_matmul(
                    x, w.T, rounding_a="rtne", rounding_b="rtne",
                    use_hadamard=use_h, hadamard_block_size=hb, hadamard_seed=101,
                    scale_mode=smode, rng=rng_q,
                )
                dx_hat = mxfp8_matmul(
                    dy, w, rounding_a="sr", rounding_b="sr",
                    use_hadamard=use_h, hadamard_block_size=hb, hadamard_seed=202,
                    scale_mode=smode, rng=rng_q,
                )
                dw_hat = mxfp8_matmul(
                    dy.T, x, rounding_a="sr", rounding_b="sr",
                    use_hadamard=use_h, hadamard_block_size=hb, hadamard_seed=303,
                    scale_mode=smode, rng=rng_q,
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

        dw_mean = np.mean(dw_arr, axis=0)
        dw_bias2 = float(np.sum((dw_mean - dw_ref) ** 2)) / dw_norm2
        dw_var = float(np.mean(np.sum((dw_arr - dw_mean) ** 2, axis=(1, 2)))) / dw_norm2

        results[name] = {
            "fprop_rel_mse": y_mse,
            "fprop_sqnr_db": float(fprop_sqnr),
            "dgrad_rel_mse": dx_bias2 + dx_var,
            "dgrad_rel_bias2": dx_bias2,
            "dgrad_rel_var": dx_var,
            "wgrad_rel_mse": dw_bias2 + dw_var,
            "wgrad_rel_bias2": dw_bias2,
            "wgrad_rel_var": dw_var,
            "fprop_dgrad_w_mismatch": 0.0 if kind == "mxfp4_2d" else w_1d_mismatch,
        }

    return results


# ---------------------------------------------------------------------------
# Part 2: Long-Horizon (600-Step) 2-Layer Transformer Ablation
# ---------------------------------------------------------------------------

@dataclass
class Loop2Config:
    name: str
    mode: str  # "fp32", "bf16", "mxfp4", "mxfp4_2d", "nvfp4"
    hadamard_block_size: int = 32
    use_hadamard: bool = True
    scale_mode: str = "ceil_max"
    mxfp8_layers: tuple[str, ...] = ()  # e.g. ("w2",) or ("l1_",)


def _use_mxfp8(layer_key: str, cfg: Loop2Config) -> bool:
    return any(pat in layer_key for pat in cfg.mxfp8_layers)


def loop2_linear_forward(
    x: np.ndarray,
    w: np.ndarray,
    layer_key: str,
    cfg: Loop2Config,
    rng: np.random.Generator,
    h_seed: int,
):
    """Forward Y = X @ W^T, returning (Y, aux_cache_for_2d)."""
    if cfg.mode == "fp32":
        return x @ w.T, None
    if cfg.mode == "bf16":
        return round_bf16(round_bf16(x) @ round_bf16(w).T), None
    if _use_mxfp8(layer_key, cfg):
        return mxfp8_matmul(
            x, w.T, rounding_a="rtne", rounding_b="rtne",
            use_hadamard=False, scale_mode="ceil_max", rng=rng,
        ), None
    if cfg.mode == "nvfp4":
        return nvfp4_matmul(
            x, w.T, rounding_a="rtne", rounding_b="rtne",
            use_hadamard=cfg.use_hadamard, hadamard_block_size=cfg.hadamard_block_size,
            hadamard_seed=h_seed, e4m3_scale_mode="ceil", rng=rng,
        ), None
    if cfg.mode == "mxfp4_2d":
        w_q2d, signs_n, signs_k, hb_n, hb_k = dual_hadamard_2d_prepare_weight(
            w, use_dual_hadamard=cfg.use_hadamard, hadamard_block_size=cfg.hadamard_block_size,
            seed_n=h_seed + 1, seed_k=h_seed, scale_mode=cfg.scale_mode,
        )
        if cfg.use_hadamard:
            x_rot_q = quantize_dequantize_mxfp4(
                rht(x, signs=signs_k, block_size=hb_k), rounding="rtne", scale_mode=cfg.scale_mode
            )
            y = rht_inverse(x_rot_q @ w_q2d.T, signs=signs_n, block_size=hb_n)
        else:
            x_q = quantize_dequantize_mxfp4(x, rounding="rtne", scale_mode=cfg.scale_mode)
            y = x_q @ w_q2d.T
        return y, (w_q2d, signs_n, signs_k, hb_n, hb_k)

    # Standard 1D MXFP4
    return mxfp4_matmul(
        x, w.T, rounding_a="rtne", rounding_b="rtne",
        use_hadamard=cfg.use_hadamard, hadamard_block_size=cfg.hadamard_block_size,
        hadamard_seed=h_seed, scale_mode=cfg.scale_mode, rng=rng,
    ), None


def loop2_linear_backward(
    dy: np.ndarray,
    x: np.ndarray,
    w: np.ndarray,
    layer_key: str,
    cfg: Loop2Config,
    rng: np.random.Generator,
    h_seed: int,
    aux_2d=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Backward Dgrad (dX = dY W) and Wgrad (dW = dY^T X) with Bwd-SR."""
    if cfg.mode == "fp32":
        return dy @ w, dy.T @ x
    if cfg.mode == "bf16":
        dy_b = round_bf16(dy)
        return round_bf16(dy_b @ round_bf16(w)), round_bf16(dy_b.T @ round_bf16(x))
    if _use_mxfp8(layer_key, cfg):
        dx = mxfp8_matmul(
            dy, w, rounding_a="sr", rounding_b="rtne",
            use_hadamard=False, scale_mode="ceil_max", rng=rng,
        )
        dw = mxfp8_matmul(
            dy.T, x, rounding_a="sr", rounding_b="rtne",
            use_hadamard=False, scale_mode="ceil_max", rng=rng,
        )
        return dx, dw
    if cfg.mode == "nvfp4":
        dx = nvfp4_matmul(
            dy, w, rounding_a="sr", rounding_b="sr",
            use_hadamard=cfg.use_hadamard, hadamard_block_size=cfg.hadamard_block_size,
            hadamard_seed=h_seed + 1, e4m3_scale_mode="ceil", rng=rng,
        )
        dw = nvfp4_matmul(
            dy.T, x, rounding_a="sr", rounding_b="sr",
            use_hadamard=cfg.use_hadamard, hadamard_block_size=cfg.hadamard_block_size,
            hadamard_seed=h_seed + 2, e4m3_scale_mode="ceil", rng=rng,
        )
        return dx, dw
    if cfg.mode == "mxfp4_2d":
        w_q2d, signs_n, signs_k, hb_n, hb_k = aux_2d
        if cfg.use_hadamard:
            dy_rot_q = quantize_dequantize_mxfp4(
                rht(dy, signs=signs_n, block_size=hb_n), rounding="sr", scale_mode=cfg.scale_mode, rng=rng
            )
            dx = rht_inverse(dy_rot_q @ w_q2d, signs=signs_k, block_size=hb_k)
        else:
            dy_q = quantize_dequantize_mxfp4(dy, rounding="sr", scale_mode=cfg.scale_mode, rng=rng)
            dx = dy_q @ w_q2d
        dw = mxfp4_matmul(
            dy.T, x, rounding_a="sr", rounding_b="sr",
            use_hadamard=cfg.use_hadamard, hadamard_block_size=cfg.hadamard_block_size,
            hadamard_seed=h_seed + 2, scale_mode=cfg.scale_mode, rng=rng,
        )
        return dx, dw

    dx = mxfp4_matmul(
        dy, w, rounding_a="sr", rounding_b="sr",
        use_hadamard=cfg.use_hadamard, hadamard_block_size=cfg.hadamard_block_size,
        hadamard_seed=h_seed + 1, scale_mode=cfg.scale_mode, rng=rng,
    )
    dw = mxfp4_matmul(
        dy.T, x, rounding_a="sr", rounding_b="sr",
        use_hadamard=cfg.use_hadamard, hadamard_block_size=cfg.hadamard_block_size,
        hadamard_seed=h_seed + 2, scale_mode=cfg.scale_mode, rng=rng,
    )
    return dx, dw


def forward_backward_loop2(
    model: TinyTransformer,
    tokens: np.ndarray,
    targets: np.ndarray,
    cfg: Loop2Config,
    rng: np.random.Generator,
    compute_grads: bool = True,
) -> tuple[float, dict[str, np.ndarray]]:
    """Forward & backward pass supporting all Loop 2 pathways."""
    b, t = tokens.shape
    m = b * t
    d = model.d_model
    nh = model.n_heads
    dh = model.d_head

    x = model.params["w_tok"][tokens] + model.params["w_pos"][:t][None, :, :]
    caches = []
    for l in range(model.n_layers):
        hb = 1000 + l * 100
        x_ln1, ln1_cache = rmsnorm_forward(x, model.params[f"l{l}_ln1"])
        x_ln1_2d = x_ln1.reshape(m, d)

        q, aux_q = loop2_linear_forward(x_ln1_2d, model.params[f"l{l}_wq"], f"l{l}_wq", cfg, rng, hb + 10)
        k, aux_k = loop2_linear_forward(x_ln1_2d, model.params[f"l{l}_wk"], f"l{l}_wk", cfg, rng, hb + 20)
        v, aux_v = loop2_linear_forward(x_ln1_2d, model.params[f"l{l}_wv"], f"l{l}_wv", cfg, rng, hb + 30)

        qh = q.reshape(b, t, nh, dh).transpose(0, 2, 1, 3)
        kh = k.reshape(b, t, nh, dh).transpose(0, 2, 1, 3)
        vh = v.reshape(b, t, nh, dh).transpose(0, 2, 1, 3)

        scores = np.matmul(qh, kh.transpose(0, 1, 3, 2)) * np.float32(1.0 / np.sqrt(dh)) + model.causal_mask[:, :, :t, :t]
        attn = softmax_forward(scores)
        ctx = np.matmul(attn, vh).transpose(0, 2, 1, 3).reshape(m, d)

        o, aux_o = loop2_linear_forward(ctx, model.params[f"l{l}_wo"], f"l{l}_wo", cfg, rng, hb + 40)
        x_mid = x + o.reshape(b, t, d)

        x_ln2, ln2_cache = rmsnorm_forward(x_mid, model.params[f"l{l}_ln2"])
        x_ln2_2d = x_ln2.reshape(m, d)

        h1_pre, aux_w1 = loop2_linear_forward(x_ln2_2d, model.params[f"l{l}_w1"], f"l{l}_w1", cfg, rng, hb + 50)
        h1, silu_cache = silu_forward(h1_pre)
        h2, aux_w2 = loop2_linear_forward(h1, model.params[f"l{l}_w2"], f"l{l}_w2", cfg, rng, hb + 60)
        x = x_mid + h2.reshape(b, t, d)

        caches.append((
            ln1_cache, x_ln1_2d, qh, kh, vh, attn, ctx,
            ln2_cache, x_ln2_2d, silu_cache, h1,
            (aux_q, aux_k, aux_v, aux_o, aux_w1, aux_w2),
        ))

    x_f, lnf_cache = rmsnorm_forward(x, model.params["ln_f"])
    x_f_2d = x_f.reshape(m, d)
    logits = x_f_2d @ model.params["w_head"].T
    probs = softmax_forward(logits)
    targets_flat = targets.reshape(-1)
    loss = float(np.mean(-np.log(np.clip(probs[np.arange(m), targets_flat], 1e-12, 1.0))))

    if not compute_grads:
        return loss, {}

    grads: dict[str, np.ndarray] = {}
    dlogits = probs
    dlogits[np.arange(m), targets_flat] -= 1.0
    dlogits /= np.float32(m)

    grads["w_head"] = dlogits.T @ x_f_2d
    dx_f = (dlogits @ model.params["w_head"]).reshape(b, t, d)
    dx, grads["ln_f"] = rmsnorm_backward(dx_f, lnf_cache)

    for l in reversed(range(model.n_layers)):
        hb = 1000 + l * 100
        (
            ln1_cache, x_ln1_2d, qh, kh, vh, attn, ctx,
            ln2_cache, x_ln2_2d, silu_cache, h1,
            (aux_q, aux_k, aux_v, aux_o, aux_w1, aux_w2),
        ) = caches[l]

        dh2 = dx.reshape(m, d)
        dh1, grads[f"l{l}_w2"] = loop2_linear_backward(dh2, h1, model.params[f"l{l}_w2"], f"l{l}_w2", cfg, rng, hb + 60, aux_w2)
        dh1_pre = silu_backward(dh1, silu_cache)
        dx_ln2_2d, grads[f"l{l}_w1"] = loop2_linear_backward(dh1_pre, x_ln2_2d, model.params[f"l{l}_w1"], f"l{l}_w1", cfg, rng, hb + 50, aux_w1)
        dx_ln2, grads[f"l{l}_ln2"] = rmsnorm_backward(dx_ln2_2d.reshape(b, t, d), ln2_cache)
        dx_mid = dx + dx_ln2

        do = dx_mid.reshape(m, d)
        dctx, grads[f"l{l}_wo"] = loop2_linear_backward(do, ctx, model.params[f"l{l}_wo"], f"l{l}_wo", cfg, rng, hb + 40, aux_o)
        dctx_h = dctx.reshape(b, t, nh, dh).transpose(0, 2, 1, 3)

        dattn = np.matmul(dctx_h, vh.transpose(0, 1, 3, 2))
        dvh = np.matmul(attn.transpose(0, 1, 3, 2), dctx_h)
        dot_da = np.sum(dattn * attn, axis=-1, keepdims=True)
        dscores = attn * (dattn - dot_da) * np.float32(1.0 / np.sqrt(dh))

        dq = np.matmul(dscores, kh).transpose(0, 2, 1, 3).reshape(m, d)
        dk = np.matmul(dscores.transpose(0, 1, 3, 2), qh).transpose(0, 2, 1, 3).reshape(m, d)
        dv = dvh.transpose(0, 2, 1, 3).reshape(m, d)

        dxq, grads[f"l{l}_wq"] = loop2_linear_backward(dq, x_ln1_2d, model.params[f"l{l}_wq"], f"l{l}_wq", cfg, rng, hb + 10, aux_q)
        dxk, grads[f"l{l}_wk"] = loop2_linear_backward(dk, x_ln1_2d, model.params[f"l{l}_wk"], f"l{l}_wk", cfg, rng, hb + 20, aux_k)
        dxv, grads[f"l{l}_wv"] = loop2_linear_backward(dv, x_ln1_2d, model.params[f"l{l}_wv"], f"l{l}_wv", cfg, rng, hb + 30, aux_v)
        dx_ln1, grads[f"l{l}_ln1"] = rmsnorm_backward((dxq + dxk + dxv).reshape(b, t, d), ln1_cache)
        dx = dx_mid + dx_ln1

    grads["w_pos"] = np.zeros_like(model.params["w_pos"])
    grads["w_pos"][:t] = np.sum(dx, axis=0)
    grads["w_tok"] = np.zeros_like(model.params["w_tok"])
    np.add.at(grads["w_tok"], tokens, dx)
    return loss, grads


def run_long_horizon_ablation(
    steps: int = 600,
    batch_size: int = 8,
    lr: float = 5e-3,
    seed: int = 42,
) -> dict:
    """700-step long-horizon Transformer ablation across Pathways A, B, C, D."""
    train_x, train_y = generate_synthetic_lm_dataset(n_sequences=4096, seq_len=32, vocab_size=64, seed=100)
    val_x, val_y = generate_synthetic_lm_dataset(n_sequences=256, seq_len=32, vocab_size=64, seed=200)

    configs = [
        Loop2Config("FP32 Baseline", "fp32"),
        Loop2Config("BF16 Baseline", "bf16"),
        Loop2Config("L1 Base: MXFP4+FWHT(32)+Bwd-SR", "mxfp4", hadamard_block_size=32, use_hadamard=True),
        Loop2Config("Pathway A: MXFP4+FWHT(64)+Bwd-SR", "mxfp4", hadamard_block_size=64, use_hadamard=True),
        Loop2Config("Pathway A: MXFP4+FWHT(128)+Bwd-SR", "mxfp4", hadamard_block_size=128, use_hadamard=True),
        Loop2Config("Pathway B: MXFP4 2D-W+DualHad", "mxfp4_2d", hadamard_block_size=32, use_hadamard=True),
        Loop2Config("Pathway C: NVFP4(Blk16)+FWHT(32)", "nvfp4", hadamard_block_size=32, use_hadamard=True),
        Loop2Config("Pathway D1: MXFP4 + MXFP8(w2)", "mxfp4", hadamard_block_size=32, use_hadamard=True, mxfp8_layers=("w2",)),
        Loop2Config("Pathway D2: MXFP4 + MXFP8(L1)", "mxfp4", hadamard_block_size=32, use_hadamard=True, mxfp8_layers=("l1_",)),
    ]

    from concurrent.futures import ProcessPoolExecutor
    args_list = [(cfg, train_x, train_y, val_x, val_y, steps, batch_size, lr, seed) for cfg in configs]
    results = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for name, rec in ex.map(_train_single_config, args_list):
            results[name] = rec
            print(
                f"  {name:<36s} | @150={rec['val_150']:.4f} "
                f"| @400={rec['val_400']:.4f} | @600={rec['val_600']:.4f} "
                f"| best={rec['best_val']:.4f} | {rec['elapsed_sec']:.1f}s",
                flush=True,
            )
    return results


def _train_single_config(args):
    cfg, train_x, train_y, val_x, val_y, steps, batch_size, lr, seed = args
    eval_checkpoints = {1, 50, 100, 150, 200, 300, 400, 500, 600}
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

    val_steps, val_losses = [], []
    eval_cfg = Loop2Config("eval", "fp32")

    for step in range(1, steps + 1):
        idx = rng_batch.integers(0, len(train_x), size=batch_size)
        _, grads = forward_backward_loop2(model, train_x[idx], train_y[idx], cfg, rng_quant)

        if step <= 20:
            cur_lr = lr * (step / 20.0)
        else:
            prog = (step - 20) / max(1, steps - 20)
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog)))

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

        if step in eval_checkpoints or step == steps:
            vloss, _ = forward_backward_loop2(model, val_x, val_y, eval_cfg, rng_quant, compute_grads=False)
            val_steps.append(step)
            val_losses.append(vloss)

    elapsed = time.perf_counter() - t0
    v_map = dict(zip(val_steps, val_losses))
    return cfg.name, {
        "val_steps": val_steps,
        "val_losses": val_losses,
        "val_150": v_map.get(150, val_losses[-1]),
        "val_400": v_map.get(400, val_losses[-1]),
        "val_600": v_map.get(600, val_losses[-1]),
        "best_val": float(np.min(val_losses)),
        "elapsed_sec": elapsed,
    }


def plot_loop2_curves(train_results: dict, out_path: Path) -> None:
    """Save 2-panel long-horizon validation loss and late-training zoomed gap plot."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=150)

    styles = {
        "FP32 Baseline": ("#111827", "-", 2.2),
        "BF16 Baseline": ("#6b7280", "--", 1.8),
        "L1 Base: MXFP4+FWHT(32)+Bwd-SR": ("#059669", "-", 2.0),
        "Pathway A: MXFP4+FWHT(64)+Bwd-SR": ("#0284c7", "-.", 1.9),
        "Pathway A: MXFP4+FWHT(128)+Bwd-SR": ("#2563eb", ":", 1.9),
        "Pathway B: MXFP4 2D-W+DualHad": ("#dc2626", "-", 2.1),
        "Pathway C: NVFP4(Blk16)+FWHT(32)": ("#7c3aed", "-", 2.3),
        "Pathway D1: MXFP4 + MXFP8(w2)": ("#d97706", "--", 2.0),
        "Pathway D2: MXFP4 + MXFP8(L1)": ("#ea580c", ":", 1.9),
    }

    fp32_map = dict(zip(train_results["FP32 Baseline"]["val_steps"], train_results["FP32 Baseline"]["val_losses"]))

    for name, res in train_results.items():
        c, ls, lw = styles[name]
        steps = np.array(res["val_steps"])
        vals = np.array(res["val_losses"])
        axes[0].plot(steps, vals, label=name, color=c, linestyle=ls, linewidth=lw, marker="o", markersize=3)

        # Panel 2: Relative gap vs FP32 (%) from step 150 to 700 (phase-transition detector)
        mask = steps >= 150
        s_late = steps[mask]
        gaps = [100.0 * (v - fp32_map[int(s)]) / fp32_map[int(s)] for s, v in zip(s_late, vals[mask])]
        axes[1].plot(s_late, gaps, label=name, color=c, linestyle=ls, linewidth=lw, marker="o", markersize=3.5)

    axes[0].set_title("Long-Horizon Validation Loss (600 Steps)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)

    axes[1].axhline(0.5, color="#dc2626", linestyle=":", linewidth=1.2, alpha=0.7, label="0.5% Parity Gate")
    axes[1].set_title("Late-Training Gap vs FP32 (%) — Phase Transition Check", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Val Loss Gap vs FP32 (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.5, loc="upper left", frameon=True)

    fig.suptitle("Loop 2 Pathways: Decoupled FWHT, 2D Weight Scaling, NVFP4 (Blk16 E4M3), & Selective MXFP8", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    out_dir = Path(__file__).resolve().parent

    print("=== Loop 2 Part 1: Linear-Layer Micro-Benchmark (256x256x256, 64 MC trials) ===")
    lin_res = run_loop2_linear_benchmark(m=256, k=256, n=256, mc_trials=64, seed=2026)
    print(f"1D MXFP4 Fprop/Dgrad weight mismatch rel-MSE: {lin_res['meta_1d_weight_fprop_dgrad_mismatch_rel_mse']:.5f}")
    header = (
        f"{'Pathway / Config':<42s} | {'FwdSQNR':>7s} | {'dX MSE':>8s} | "
        f"{'dW MSE':>8s} | {'dW Bias2':>8s} | {'dW Var':>8s}"
    )
    print(header)
    print("-" * len(header))
    for name, r in lin_res.items():
        if name.startswith("meta_"):
            continue
        print(
            f"{name:<42s} | {r['fprop_sqnr_db']:7.2f} | {r['dgrad_rel_mse']:8.5f} | "
            f"{r['wgrad_rel_mse']:8.5f} | {r['wgrad_rel_bias2']:8.5f} | {r['wgrad_rel_var']:8.5f}"
        )

    print("\n=== Loop 2 Part 2: 600-Step Long-Horizon Transformer Ablation ===")
    train_res = run_long_horizon_ablation(steps=600, batch_size=8, lr=5e-3, seed=42)

    fp32_600 = train_res["FP32 Baseline"]["val_600"]
    bf16_600 = train_res["BF16 Baseline"]["val_600"]
    print("\n--- Step-600 Validation Loss Gap Summary ---")
    for name, r in train_res.items():
        g_fp32 = 100.0 * (r["val_600"] - fp32_600) / fp32_600
        g_bf16 = 100.0 * (r["val_600"] - bf16_600) / bf16_600
        print(f"  {name:<36s} | val@600={r['val_600']:.4f} | vs_FP32={g_fp32:+.2f}% | vs_BF16={g_bf16:+.2f}%")

    plot_loop2_curves(train_res, out_dir / "loop2_pathways.png")

    summary = {
        "linear_benchmark": lin_res,
        "long_horizon_600": {
            k: {
                "val_150": v["val_150"],
                "val_400": v["val_400"],
                "val_600": v["val_600"],
                "best_val": v["best_val"],
                "gap_vs_fp32_600_pct": 100.0 * (v["val_600"] - fp32_600) / fp32_600,
                "gap_vs_bf16_600_pct": 100.0 * (v["val_600"] - bf16_600) / bf16_600,
                "elapsed_sec": v["elapsed_sec"],
            }
            for k, v in train_res.items()
        },
    }
    with open(out_dir / "loop2_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Loop 2 results to {out_dir / 'loop2_results.json'} and {out_dir / 'loop2_pathways.png'}")


if __name__ == "__main__":
    main()
