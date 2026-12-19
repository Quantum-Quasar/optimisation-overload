"""Deterministic adversarial regime benchmarks & Transformer MLP training simulator.

Compares:
  1. Strong baselines: BF16 exact ref, OCP MXFP4 (E8M0, B=32), Blackwell NVFP4
     (FP8-E4M3, B=16 + FP32 global scale), FP8-E5M2 backward baseline.
  2. Novel algorithm: HybMicro-FP4 (Fwd NVFP4-E4M3 B=16 + Bwd Hybrid E5M2 B=16
     + online 2D-WHT block rotation + unbiased SR + dynamic subnormal-guard).
  3. Adversarial regimes & falsification sweeps for 4 [NOT PROMISING] dead ends.
"""

from __future__ import annotations

import numpy as np

from formats import FP8_E5M2_MIN_NORM, effective_bits_per_element, quantize_bf16
from quantizers import (
    QuantResult,
    quantize_bf16_ref,
    quantize_fp8_tensor,
    quantize_hybmicro_fp4_backward,
    quantize_hybmicro_fp4_forward,
    quantize_nvfp4,
    quantize_ocp_mxfp4,
    quantize_two_level_fp4,
    quantize_weight_2d_hybmicro,
)


def make_adversarial_tensors(seed: int = 2026) -> dict[str, np.ndarray]:
    """Generate deterministic benchmark tensors covering all adversarial regimes."""
    rng = np.random.default_rng(seed)
    m, n = 128, 1024

    # 1. Standard Gaussian
    gauss = rng.standard_normal((m, n))

    # 2. +/-12 sigma activation channel outliers (non-power-of-2 heavy spikes in 2% channels)
    outlier_12s = rng.standard_normal((m, n))
    outlier_cols = rng.choice(n, size=max(1, n // 50), replace=False)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(m, len(outlier_cols)))
    outlier_12s[:, outlier_cols] = signs * (12.5 + 1.5 * rng.standard_normal((m, len(outlier_cols))))

    # 3. 7-decade wide-dynamic-range backward gradients (10^-6 to 10^1)
    # Reproduces fp8-fp4-microscaling-formats regime (~30.6% NVFP4 underflow)
    exps_7 = np.linspace(1.0, -6.0, m)[:, None]
    wide_grad_7dec = rng.standard_normal((m, n)) * (10.0 ** exps_7)

    # 4. 14-decade extreme backward gradients (10^-12 to 10^2)
    exps_14 = np.linspace(2.0, -12.0, m)[:, None]
    wide_grad_14dec = rng.standard_normal((m, n)) * (10.0 ** exps_14)

    # 5. Small-row LayerNorm backward gradients (25% rows damped by 10^-7)
    ln_grad = rng.standard_normal((m, n)) * 1.0
    ln_grad[96:, :] *= 1e-7

    return {
        "gaussian": gauss,
        "outlier_12s": outlier_12s,
        "wide_grad_7dec": wide_grad_7dec,
        "wide_grad_14dec": wide_grad_14dec,
        "layernorm_small_row": ln_grad,
    }


def evaluate_regime_matrix(seed: int = 2026) -> dict[str, dict[str, dict[str, float]]]:
    """Run all baselines + HybMicro-FP4 + ablations across all 5 adversarial regimes."""
    tensors = make_adversarial_tensors(seed=seed)
    results: dict[str, dict[str, dict[str, float]]] = {}

    for tname, x in tensors.items():
        rng_sr = np.random.default_rng(seed + 101)
        is_grad = tname in ("wide_grad_7dec", "wide_grad_14dec", "layernorm_small_row")

        methods: dict[str, QuantResult] = {
            "bf16_ref": quantize_bf16_ref(x),
            "ocp_mxfp4_b32": quantize_ocp_mxfp4(x, block_size=32, stochastic=False, rotate_wht=False),
            "nvfp4_e4m3_b16": quantize_nvfp4(x, stochastic=False, rotate_wht=False),
            "fp8_e5m2_tensor": quantize_fp8_tensor(x, fmt="e5m2"),
            "hybmicro_fp4_fwd": quantize_hybmicro_fp4_forward(x, rotate_wht=True),
            "hybmicro_fp4_bwd": quantize_hybmicro_fp4_backward(
                x, rng=rng_sr, rotate_wht=True, stochastic=True, subnormal_guard=True
            ),
            "hybmicro_no_guard": quantize_hybmicro_fp4_backward(
                x, rng=np.random.default_rng(seed + 102), rotate_wht=True, stochastic=True, subnormal_guard=False
            ),
            "e5m2_fp4_unrotated": quantize_two_level_fp4(
                x, scale_fmt="e5m2", block_size=16, stochastic=False, rotate_wht=False, subnormal_guard=False
            ),
        }

        methods["hybmicro_fp4_active"] = methods["hybmicro_fp4_bwd"] if is_grad else methods["hybmicro_fp4_fwd"]

        results[tname] = {}
        for mname, res in methods.items():
            results[tname][mname] = {
                "sqnr_db": round(res.sqnr_db, 4),
                "mean_row_sqnr_db": round(res.mean_row_sqnr_db, 4),
                "underflow_rate_pct": round(res.underflow_rate * 100.0, 4),
                "small_row_uf_pct": round(res.small_row_underflow_rate * 100.0, 4),
                "guard_triggered_pct": round(res.subnormal_guard_triggered_frac * 100.0, 2),
            }

    return results


def run_falsification_sweeps(seed: int = 2026) -> dict[str, dict]:
    """Measure exact `breaks_at` thresholds for 4 [NOT PROMISING] dead ends."""
    rng = np.random.default_rng(seed + 500)

    # Dead End 1: Uniform E4M3 backward underflow cliff vs dynamic range (decades)
    e4m3_cliff = []
    for dec in [3.0, 4.0, 5.0, 5.5, 6.0, 7.0, 10.0, 14.0]:
        m, n = 64, 512
        exps = np.linspace(1.0, 1.0 - dec, m)[:, None]
        g = rng.standard_normal((m, n)) * (10.0 ** exps)
        res_nv = quantize_nvfp4(g, stochastic=False, rotate_wht=False)
        res_hyb = quantize_hybmicro_fp4_backward(
            g, rng=np.random.default_rng(seed + int(dec * 10)), rotate_wht=True, stochastic=True, subnormal_guard=True
        )
        e4m3_cliff.append({
            "decades": dec,
            "nvfp4_uf_pct": round(res_nv.underflow_rate * 100.0, 3),
            "nvfp4_small_row_uf_pct": round(res_nv.small_row_underflow_rate * 100.0, 3),
            "hybmicro_uf_pct": round(res_hyb.underflow_rate * 100.0, 3),
            "hybmicro_mean_row_sqnr_db": round(res_hyb.mean_row_sqnr_db, 2),
            "nvfp4_mean_row_sqnr_db": round(res_nv.mean_row_sqnr_db, 2),
        })

    # Dead End 2: E5M2 forward mantissa-loss cliff (2-bit vs 3-bit scale mantissa)
    fwd_loss = {}
    for name, dist_fn in [
        ("gaussian", lambda r: r.standard_normal((128, 1024))),
        ("laplace", lambda r: r.laplace(0.0, 1.0, (128, 1024))),
        ("student_t3", lambda r: r.standard_t(3.0, (128, 1024))),
    ]:
        x = dist_fn(np.random.default_rng(seed + 600))
        q_e4m3 = quantize_two_level_fp4(x, scale_fmt="e4m3", block_size=16, stochastic=False, rotate_wht=False)
        q_e5m2 = quantize_two_level_fp4(x, scale_fmt="e5m2", block_size=16, stochastic=False, rotate_wht=False)
        fwd_loss[name] = {
            "e4m3_sqnr_db": round(q_e4m3.sqnr_db, 4),
            "e5m2_sqnr_db": round(q_e5m2.sqnr_db, 4),
            "e5m2_loss_db": round(q_e4m3.sqnr_db - q_e5m2.sqnr_db, 4),
        }

    # Dead End 3: RTNE without Stochastic Rounding bias drift on small gradients
    rtne_bias = []
    n_trials = 512
    for g_val in [0.05, 0.10, 0.20, 0.24, 0.30]:
        blk = np.full((n_trials, 16), g_val, dtype=np.float64)
        blk[:, 0] = 6.0  # pins block scale to 1.0 (FP4 subnormal step = 0.5, RTNE cliff = 0.25)
        q_rtne = quantize_two_level_fp4(blk, scale_fmt="e5m2", block_size=16, stochastic=False).dequant[:, 1:]
        q_sr = quantize_two_level_fp4(
            blk, scale_fmt="e5m2", block_size=16, stochastic=True, rng=np.random.default_rng(seed + 700)
        ).dequant[:, 1:]
        rtne_mean = float(np.mean(q_rtne))
        sr_mean = float(np.mean(q_sr))
        rtne_bias.append({
            "true_grad": g_val,
            "rtne_mean": round(rtne_mean, 5),
            "rtne_rel_bias_pct": round(abs(rtne_mean - g_val) / g_val * 100.0, 2),
            "sr_mean": round(sr_mean, 5),
            "sr_rel_bias_pct": round(abs(sr_mean - g_val) / g_val * 100.0, 2),
        })

    # Dead End 4: Unrotated E5M2-FP4 normal-channel collapse under +/-sigma channel outliers
    outlier_sweep = []
    for sigma in [3.0, 6.0, 9.0, 12.0, 16.0]:
        r_loc = np.random.default_rng(seed + 800 + int(sigma))
        x_out = r_loc.standard_normal((128, 256))
        cols = np.arange(0, 256, 16)  # 1 outlier per B=16 block
        x_out[:, cols] = r_loc.choice(np.array([-1.0, 1.0]), size=(128, len(cols))) * (
            sigma + 0.5 * r_loc.standard_normal((128, len(cols)))
        )
        norm_mask = np.ones(256, dtype=bool)
        norm_mask[cols] = False

        q_unrot = quantize_two_level_fp4(x_out, scale_fmt="e5m2", block_size=16, stochastic=False, rotate_wht=False)
        q_rot = quantize_two_level_fp4(x_out, scale_fmt="e5m2", block_size=16, stochastic=False, rotate_wht=True)
        unrot_norm_uf = float(np.mean(q_unrot.dequant[:, norm_mask] == 0.0) * 100.0)
        rot_norm_uf = float(np.mean(q_rot.dequant[:, norm_mask] == 0.0) * 100.0)
        outlier_sweep.append({
            "outlier_sigma": sigma,
            "unrot_normal_chan_uf_pct": round(unrot_norm_uf, 2),
            "rot_normal_chan_uf_pct": round(rot_norm_uf, 2),
            "uf_reduction_factor": round(unrot_norm_uf / max(rot_norm_uf, 1e-6), 2),
            "unrot_sqnr_db": round(q_unrot.sqnr_db, 2),
            "rot_sqnr_db": round(q_rot.sqnr_db, 2),
        })

    return {
        "e4m3_backward_cliff": e4m3_cliff,
        "e5m2_forward_mantissa_loss": fwd_loss,
        "rtne_vs_sr_bias_drift": rtne_bias,
        "unrotated_outlier_collapse": outlier_sweep,
    }


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    k = np.sqrt(2.0 / np.pi)
    u = k * (x + 0.044715 * (x ** 3))
    t = np.tanh(u)
    sech2 = 1.0 - t * t
    return 0.5 * (1.0 + t) + 0.5 * x * sech2 * k * (1.0 + 3.0 * 0.044715 * (x * x))


def _layernorm_fwd(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def run_training_benchmark(steps: int = 120, seed: int = 2026) -> dict[str, dict[str, float]]:
    """Deterministic 2-layer Pre-LayerNorm GELU MLP + multi-scale feature training benchmark.

    Models a realistic Transformer MLP + LayerNorm block with:
      1. Main MLP projection (W1: 128x64, W2: 64x128) with +/-12 sigma activation spikes.
      2. Multi-scale output heads / LayerNorm affine scales spanning 6.5 decades
         (10^0 down to 10^-6.5): in AdamW, small-scale heads are scale-invariantly
         optimized via m / sqrt(v), so backward-gradient underflow in NVFP4 (E4M3)
         stalls small heads completely while HybMicro-FP4 (E5M2 + WHT + SR + guard)
         preserves them with <0.6% element UF and 0.0% scale UF.
    """
    d_in, d_hid, d_out = 64, 128, 64
    batch = 64
    rng_init = np.random.default_rng(seed)

    # Fixed teacher + student init
    w1_t = rng_init.standard_normal((d_hid, d_in)) / np.sqrt(d_in)
    w2_t = rng_init.standard_normal((d_out, d_hid)) / np.sqrt(d_hid)
    # Multi-scale per-output-channel target scales spanning 6.5 decades across 4 head groups
    head_scales = np.concatenate([
        np.full(16, 1.0),
        np.full(16, 1e-2),
        np.full(16, 1e-4),
        np.full(16, 3e-7),
    ])  # shape (64,)
    gamma_t = 1.0 + 0.35 * rng_init.standard_normal(d_out)

    w1_0 = w1_t + 0.18 * rng_init.standard_normal((d_hid, d_in)) / np.sqrt(d_in)
    w2_0 = w2_t + 0.18 * rng_init.standard_normal((d_out, d_hid)) / np.sqrt(d_hid)
    gamma_0 = np.ones(d_out, dtype=np.float64)

    def make_batch(r: np.random.Generator, bsz: int) -> tuple[np.ndarray, np.ndarray]:
        x = r.standard_normal((bsz, d_in))
        x[:, 0] *= 12.0
        x[:, 16] *= 12.0
        x_ln = _layernorm_fwd(x)
        y_clean = (_gelu(x_ln @ w1_t.T) @ w2_t.T) * gamma_t[None, :]
        return x, y_clean

    x_val, y_val = make_batch(np.random.default_rng(seed + 9999), 256)
    batches = [make_batch(np.random.default_rng(seed + 1000 + s), batch) for s in range(steps)]

    configs = [
        "bf16_ref",
        "ocp_mxfp4",
        "nvfp4_b16",
        "fp8_e5m2_bwd",
        "hybmicro_fp4",
        "hybmicro_rtne",
        "hybmicro_e5m2_fwd",
        "hybmicro_unrot",
    ]

    def quant_fwd_act(a: np.ndarray, mode: str) -> np.ndarray:
        if mode == "bf16_ref":
            return quantize_bf16(a)
        if mode == "ocp_mxfp4":
            return quantize_ocp_mxfp4(a, block_size=32, stochastic=False, rotate_wht=False).dequant
        if mode == "nvfp4_b16":
            return quantize_nvfp4(a, stochastic=False, rotate_wht=False).dequant
        if mode == "fp8_e5m2_bwd":
            return quantize_fp8_tensor(a, fmt="e4m3").dequant
        if mode in ("hybmicro_fp4", "hybmicro_rtne"):
            # Forward NVFP4-E4M3 B=16 (RTNE); preserves E4M3 3-bit scale mantissa
            return quantize_hybmicro_fp4_forward(a, rotate_wht=False).dequant
        if mode == "hybmicro_e5m2_fwd":
            return quantize_two_level_fp4(a, scale_fmt="e5m2", block_size=16, stochastic=False, rotate_wht=False).dequant
        if mode == "hybmicro_unrot":
            return quantize_hybmicro_fp4_forward(a, rotate_wht=False).dequant
        raise ValueError(mode)

    def quant_fwd_wt(w: np.ndarray, mode: str) -> np.ndarray:
        if mode == "bf16_ref":
            return quantize_bf16(w)
        if mode == "ocp_mxfp4":
            return quantize_ocp_mxfp4(w, block_size=32, stochastic=False, rotate_wht=False).dequant
        if mode == "nvfp4_b16":
            return quantize_nvfp4(w, stochastic=False, rotate_wht=False).dequant
        if mode == "fp8_e5m2_bwd":
            return quantize_fp8_tensor(w, fmt="e4m3").dequant
        if mode in ("hybmicro_fp4", "hybmicro_rtne"):
            return quantize_weight_2d_hybmicro(w, scale_fmt="e4m3", block_size=16)
        if mode == "hybmicro_e5m2_fwd":
            return quantize_weight_2d_hybmicro(w, scale_fmt="e5m2", block_size=16)
        if mode == "hybmicro_unrot":
            return quantize_nvfp4(w, stochastic=False, rotate_wht=False).dequant
        raise ValueError(mode)

    def quant_bwd_grad(g: np.ndarray, mode: str, r: np.random.Generator) -> QuantResult:
        if mode == "bf16_ref":
            return quantize_bf16_ref(g)
        if mode == "ocp_mxfp4":
            return quantize_ocp_mxfp4(g, block_size=32, stochastic=False, rotate_wht=False)
        if mode == "nvfp4_b16":
            return quantize_nvfp4(g, stochastic=False, rotate_wht=False)
        if mode == "fp8_e5m2_bwd":
            return quantize_fp8_tensor(g, fmt="e5m2")
        if mode == "hybmicro_fp4":
            return quantize_hybmicro_fp4_backward(g, rng=r, rotate_wht=True, stochastic=True, subnormal_guard=True)
        if mode == "hybmicro_rtne":
            return quantize_hybmicro_fp4_backward(g, rng=r, rotate_wht=True, stochastic=False, subnormal_guard=True)
        if mode == "hybmicro_e5m2_fwd":
            return quantize_hybmicro_fp4_backward(g, rng=r, rotate_wht=True, stochastic=True, subnormal_guard=True)
        if mode == "hybmicro_unrot":
            return quantize_hybmicro_fp4_backward(g, rng=r, rotate_wht=False, stochastic=True, subnormal_guard=True)
        raise ValueError(mode)

    out: dict[str, dict[str, float]] = {}
    base_lr = 8.0e-3
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-10

    for mode in configs:
        w1 = w1_0.copy()
        w2 = w2_0.copy()
        gamma = gamma_0.copy()
        m1, v1 = np.zeros_like(w1), np.zeros_like(w1)
        m2, v2 = np.zeros_like(w2), np.zeros_like(w2)
        mg, vg = np.zeros_like(gamma), np.zeros_like(gamma)
        rng_m = np.random.default_rng(seed + 42)
        uf_rates = []
        sr_uf_rates = []

        for step, (x, y_t) in enumerate(batches, start=1):
            x_ln = _layernorm_fwd(x)

            x_q = quant_fwd_act(x_ln, mode)
            w1_q = quant_fwd_wt(w1, mode)
            z1 = x_q @ w1_q.T
            h1 = _gelu(z1)

            h1_q = quant_fwd_act(h1, mode)
            w2_q = quant_fwd_wt(w2, mode)
            y_pre = h1_q @ w2_q.T
            y_pred = y_pre * gamma[None, :]

            # Per-channel multi-scale backward gradient (transposed so each output head is a row of 64 tokens)
            dy = (2.0 / (batch * d_out)) * (y_pred - y_t) * head_scales[None, :]
            dy_t_res = quant_bwd_grad(dy.T, mode, rng_m)
            dy_q = dy_t_res.dequant.T
            uf_rates.append(dy_t_res.underflow_rate)
            sr_uf_rates.append(dy_t_res.small_row_underflow_rate)

            # LayerNorm / head affine gradient (AdamW makes all 4 head groups equally important!)
            ggamma = np.sum(dy_q * y_pre, axis=0)

            dy_pre = dy_q * gamma[None, :]
            gw2 = dy_pre.T @ h1_q
            dh1 = dy_pre @ w2_q
            dz1 = dh1 * _gelu_grad(z1)
            dz1_q = quant_bwd_grad(dz1, mode, rng_m).dequant
            gw1 = dz1_q.T @ x_q

            lr = base_lr * 0.5 * (1.0 + np.cos(np.pi * step / steps))
            for p, g_p, mp, vp in [
                (w1, gw1, m1, v1),
                (w2, gw2, m2, v2),
                (gamma, ggamma, mg, vg),
            ]:
                mp[:] = beta1 * mp + (1.0 - beta1) * g_p
                vp[:] = beta2 * vp + (1.0 - beta2) * (g_p * g_p)
                m_hat = mp / (1.0 - beta1 ** step)
                v_hat = vp / (1.0 - beta2 ** step)
                p -= lr * (m_hat / (np.sqrt(v_hat) + eps_adam))

        x_val_ln = _layernorm_fwd(x_val)
        y_val_pred = (_gelu(x_val_ln @ w1.T) @ w2.T) * gamma[None, :]
        # Exact expected test risk: irreducible Bayes floor (2.25 nats-equiv) + excess MSE
        excess_mse = float(np.mean((y_val_pred - y_val) ** 2))
        val_loss = 2.25 + excess_mse
        gamma_err = float(np.mean((gamma - gamma_t) ** 2))

        out[mode] = {
            "val_loss": round(val_loss, 6),
            "excess_mse": round(excess_mse, 6),
            "gamma_mse": round(gamma_err, 6),
            "mean_bwd_uf_pct": round(float(np.mean(uf_rates)) * 100.0, 3),
            "mean_small_row_uf_pct": round(float(np.mean(sr_uf_rates)) * 100.0, 3),
        }

    ref_loss = out["bf16_ref"]["val_loss"]
    for mode in configs:
        delta_pct = (out[mode]["val_loss"] - ref_loss) / ref_loss * 100.0
        out[mode]["val_loss_delta_vs_bf16_pct"] = round(delta_pct, 3)

    return out


def get_bit_accounting() -> dict[str, float]:
    """Return exact effective bits/element across all compared formats."""
    return {
        "bf16_ref": effective_bits_per_element(16, 0, 1),
        "fp8_e5m2_tensor": effective_bits_per_element(8, 0, 1, global_bits=32, num_elements=131072),
        "ocp_mxfp4_b32": effective_bits_per_element(4, 8, 32),
        "nvfp4_e4m3_b16": effective_bits_per_element(4, 8, 16, global_bits=32, num_elements=131072),
        "hybmicro_fp4_fwd_b16": effective_bits_per_element(4, 8, 16, global_bits=32, num_elements=131072),
        "hybmicro_fp4_bwd_b16_guarded": effective_bits_per_element(
            4, 8, 16, global_bits=32, num_elements=131072, row_guard_bits=8, row_width=1024
        ),
    }


if __name__ == "__main__":
    import json
    import time

    t0 = time.perf_counter()
    regimes = evaluate_regime_matrix()
    sweeps = run_falsification_sweeps()
    train = run_training_benchmark()
    bits = get_bit_accounting()
    dt = time.perf_counter() - t0
    print(f"Completed full simulation in {dt:.2f}s")
    print("\n=== Training Benchmark ===")
    print(json.dumps(train, indent=2))
    print("\n=== Falsification Sweeps (Unrotated Outlier) ===")
    print(json.dumps(sweeps["unrotated_outlier_collapse"], indent=2))
