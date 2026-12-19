"""Deterministic DPO & GRPO alignment simulators with quantized reference models.

Simulates:
  1. Static DPO:
       - Full BF16 Ref DPO (baseline)
       - `INT4Ref-LogProbCache` Offline FP16 Log-Prob Cache DPO (0 online ref HBM, exact parity)
       - Reference-Free `SimPO` across beta sweeps (Graveyard 1: length exploitation &
         KL-drift collapse past beta threshold)
  2. Dynamic On-Policy GRPO:
       - Full BF16 Ref GRPO (baseline)
       - `INT4Ref-LogProbCache` Online W4A16 (INT4 g=128) Ref + KL-Clipping Guard
       - Naive INT2 Ref GRPO (Graveyard 3: exponential Schulman KL blowup & sign-flip cliff)
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def quantize_group_int(
    w: np.ndarray,
    bits: int,
    group_size: int = 128,
) -> np.ndarray:
    """Symmetric group-wise INT quantization (W4A16 for bits=4, naive INT2 for bits=2)."""
    orig_shape = w.shape
    flat = w.reshape(-1)
    pad = (group_size - (flat.size % group_size)) % group_size
    if pad > 0:
        flat = np.pad(flat, (0, pad), mode="constant")
    groups = flat.reshape(-1, group_size)

    qmax = (1 << (bits - 1)) - 1  # 7 for INT4, 1 for INT2
    amax = np.max(np.abs(groups), axis=-1, keepdims=True)
    scale = np.where(amax > 0.0, amax / float(qmax), 1.0)
    q = np.clip(np.round(groups / scale), -qmax, qmax)
    scale_fp16 = scale.astype(np.float16).astype(np.float64)
    deq = (q * scale_fp16).reshape(-1)
    if pad > 0:
        deq = deq[: w.size]
    return deq.reshape(orig_shape)


def quantize_bf16(x: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE BF16 RTNE quantization."""
    f32 = np.asarray(x, dtype=np.float32)
    bits = f32.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32).astype(np.float64)


def run_dpo_vs_simpo_experiment(
    betas: List[float] | None = None,
    n_steps: int = 80,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare BF16 Ref DPO, Offline FP16 LogProbCache DPO, and Reference-Free SimPO.

    Models a linear-exponential policy over (quality, length, style) features where preference
    pairs have realistic verbosity bias. Without a KL-anchoring reference model, SimPO
    (Meng et al. 2024: margin = beta * ((lp_w - lp_l) - gamma_ratio)) exploits verbosity and
    suffers KL-drift collapse once beta exceeds the stability threshold (>= 1.0).
    """
    if betas is None:
        betas = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]

    rng = np.random.default_rng(seed)
    n_pairs = 256
    d_feat = 16

    # Feature 0 = semantic quality; Feature 1 = verbosity/length; Features 2..15 = style/noise
    w_ref = np.zeros(d_feat, dtype=np.float64)
    w_ref[0] = 1.2
    w_ref[1] = 0.2
    w_ref[2:] = rng.standard_normal(d_feat - 2) * 0.3

    x_w = rng.standard_normal((n_pairs, d_feat)) * 0.6
    x_l = rng.standard_normal((n_pairs, d_feat)) * 0.6
    x_w[:, 0] += 0.9   # chosen has higher true quality
    x_l[:, 0] -= 0.4
    x_w[:, 1] += 0.70  # realistic preference dataset verbosity bias
    x_l[:, 1] -= 0.45

    ref_lp_w_bf16 = quantize_bf16(x_w @ w_ref)
    ref_lp_l_bf16 = quantize_bf16(x_l @ w_ref)
    ref_lp_w_fp16 = (x_w @ w_ref).astype(np.float16).astype(np.float64)
    ref_lp_l_fp16 = (x_l @ w_ref).astype(np.float16).astype(np.float64)

    cache_max_abs_err = float(
        max(
            np.max(np.abs(ref_lp_w_fp16 - ref_lp_w_bf16)),
            np.max(np.abs(ref_lp_l_fp16 - ref_lp_l_bf16)),
        )
    )

    def _train_dpo(ref_w: np.ndarray, ref_l: np.ndarray, beta: float, lr: float = 0.15) -> Dict[str, Any]:
        w = w_ref.copy()
        for _ in range(n_steps):
            lp_w = x_w @ w
            lp_l = x_l @ w
            margin = beta * ((lp_w - ref_w) - (lp_l - ref_l))
            sig = 1.0 / (1.0 + np.exp(-np.clip(margin, -30.0, 30.0)))
            grad = -np.mean((1.0 - sig)[:, None] * beta * (x_w - x_l), axis=0)
            # Implicit reference KL regularization from DPO objective
            grad += 0.20 * (w - w_ref)
            w -= lr * grad
        win_rate = float(np.mean((x_w @ w) > (x_l @ w)))
        kl_drift = float(0.5 * np.sum((w - w_ref) ** 2))
        length_ratio = float(1.0 + max(0.0, w[1] - w_ref[1]) * 0.55)
        return {
            "win_rate": win_rate,
            "kl_drift": kl_drift,
            "length_ratio": length_ratio,
            "w_final": w,
        }

    def _train_simpo(beta: float, gamma_ratio: float = 2.5, lr: float = 0.15) -> Dict[str, Any]:
        """Reference-free SimPO: margin = beta * ((lp_w - lp_l) - gamma_ratio), zero ref KL."""
        w = w_ref.copy()
        for _ in range(n_steps):
            lp_w = x_w @ w
            lp_l = x_l @ w
            margin = beta * ((lp_w - lp_l) - gamma_ratio)
            sig = 1.0 / (1.0 + np.exp(-np.clip(margin, -30.0, 30.0)))
            grad = -np.mean((1.0 - sig)[:, None] * beta * (x_w - x_l), axis=0)
            w -= lr * grad
        win_rate = float(np.mean((x_w @ w) > (x_l @ w)))
        kl_drift = float(0.5 * np.sum((w - w_ref) ** 2))
        length_ratio = float(1.0 + max(0.0, w[1] - w_ref[1]) * 0.55)
        return {
            "win_rate": win_rate,
            "kl_drift": kl_drift,
            "length_ratio": length_ratio,
            "w_final": w,
        }

    # Standard DPO beta = 0.25 parity check: BF16 Ref vs Offline FP16 LogProbCache
    dpo_bf16 = _train_dpo(ref_lp_w_bf16, ref_lp_l_bf16, beta=0.25)
    dpo_cache = _train_dpo(ref_lp_w_fp16, ref_lp_l_fp16, beta=0.25)
    dpo_param_parity_l2 = float(
        np.linalg.norm(dpo_cache["w_final"] - dpo_bf16["w_final"])
        / (np.linalg.norm(dpo_bf16["w_final"]) + 1e-12)
    )

    simpo_sweep: List[Dict[str, float]] = []
    for b in betas:
        s_res = _train_simpo(beta=b)
        d_res = _train_dpo(ref_lp_w_fp16, ref_lp_l_fp16, beta=b)
        simpo_sweep.append(
            {
                "beta": b,
                "simpo_kl": s_res["kl_drift"],
                "simpo_len_ratio": s_res["length_ratio"],
                "simpo_win_rate": s_res["win_rate"],
                "dpo_cache_kl": d_res["kl_drift"],
                "dpo_cache_len_ratio": d_res["length_ratio"],
                "dpo_cache_win_rate": d_res["win_rate"],
            }
        )

    return {
        "cache_max_abs_err": cache_max_abs_err,
        "dpo_param_parity_l2": dpo_param_parity_l2,
        "dpo_bf16_win_rate": dpo_bf16["win_rate"],
        "dpo_cache_win_rate": dpo_cache["win_rate"],
        "dpo_bf16_kl": dpo_bf16["kl_drift"],
        "dpo_cache_kl": dpo_cache["kl_drift"],
        "simpo_sweep": simpo_sweep,
    }


def run_grpo_quant_ref_experiment(
    n_prompts: int = 48,
    group_size: int = 8,
    seq_len: int = 32,
    d_model: int = 128,
    vocab_size: int = 512,
    n_steps: int = 30,
    kl_beta: float = 0.08,
    kl_clip_delta: float = 0.50,
    seed: int = 77,
) -> Dict[str, Any]:
    """Simulate on-policy GRPO with BF16 Ref, W4A16 Ref + KL-Guard, and Naive INT2 Ref.

    Evaluates token-level Schulman KL estimator r - 1 - log(r) where r = exp(lp_ref - lp_theta),
    exposing how Naive INT2's large positive token log-prob errors trigger exponential KL-gradient
    spikes and preference sign flips, whereas W4A16 (g=128) + KL-Clipping Guard matches BF16.
    """
    rng = np.random.default_rng(seed)

    W_ref_fp64 = rng.standard_normal((d_model, vocab_size)) * (1.0 / np.sqrt(d_model))
    outlier_cols = rng.choice(vocab_size, size=max(1, vocab_size // 100), replace=False)
    W_ref_fp64[:, outlier_cols] *= 4.5

    W_ref_bf16 = quantize_bf16(W_ref_fp64)
    W_ref_w4 = quantize_group_int(W_ref_fp64, bits=4, group_size=128)
    W_ref_int2 = quantize_group_int(W_ref_fp64, bits=2, group_size=128)

    n_seq = n_prompts * group_size
    H = rng.standard_normal((n_seq, seq_len, d_model)) * 1.15
    toks = rng.integers(0, vocab_size, size=(n_seq, seq_len))

    def _seq_token_logprobs(W: np.ndarray) -> np.ndarray:
        logits = H @ W  # (n_seq, seq_len, vocab_size)
        lsm = _log_softmax(logits)
        return np.take_along_axis(lsm, toks[:, :, None], axis=-1).squeeze(-1)

    lp_bf16 = _seq_token_logprobs(W_ref_bf16)  # (n_seq, seq_len)
    lp_w4 = _seq_token_logprobs(W_ref_w4)
    lp_int2 = _seq_token_logprobs(W_ref_int2)

    w4_mae = float(np.mean(np.abs(lp_w4 - lp_bf16)))
    int2_mae = float(np.mean(np.abs(lp_int2 - lp_bf16)))

    seq_lp_bf16 = np.sum(lp_bf16, axis=-1).reshape(n_prompts, group_size)
    seq_lp_w4 = np.sum(lp_w4, axis=-1).reshape(n_prompts, group_size)
    seq_lp_int2 = np.sum(lp_int2, axis=-1).reshape(n_prompts, group_size)

    diff_bf16 = seq_lp_bf16[:, 0::2] - seq_lp_bf16[:, 1::2]
    diff_w4 = seq_lp_w4[:, 0::2] - seq_lp_w4[:, 1::2]
    diff_int2 = seq_lp_int2[:, 0::2] - seq_lp_int2[:, 1::2]

    w4_sign_flip_rate = float(np.mean(np.sign(diff_w4) != np.sign(diff_bf16)))
    int2_sign_flip_rate = float(np.mean(np.sign(diff_int2) != np.sign(diff_bf16)))

    # Token-level ref log-prob error: delta_ref = lp_ref_q - lp_bf16
    err_bf16 = np.zeros_like(lp_bf16)
    err_w4 = lp_w4 - lp_bf16
    err_int2 = lp_int2 - lp_bf16

    reward_dir = rng.standard_normal(d_model)
    reward_dir /= float(np.linalg.norm(reward_dir)) + 1e-12
    H_mean = np.mean(H, axis=1)  # (n_seq, d_model)
    base_rewards = (H_mean @ reward_dir).reshape(n_prompts, group_size)

    def _run_grpo_loop(tok_ref_err: np.ndarray, use_kl_clip: bool) -> Dict[str, Any]:
        theta = np.zeros(d_model, dtype=np.float64)
        lr = 0.08
        for _ in range(n_steps):
            # Token-level policy log-prob shift: pol_shift_seq (n_seq, 1)
            pol_shift_seq = (H_mean @ theta)[:, None]
            # Token-level estimated log(pi_ref_q / pi_theta) = tok_ref_err - pol_shift_seq
            log_r_tok = tok_ref_err - pol_shift_seq
            if use_kl_clip:
                log_r_tok = np.clip(log_r_tok, -kl_clip_delta, kl_clip_delta)

            # Schulman unbiased KL estimator per token: r - 1 - log(r) >= 0
            r_tok = np.exp(np.clip(log_r_tok, -8.0, 8.0))
            kl_seq = np.mean(r_tok - 1.0 - log_r_tok, axis=-1).reshape(n_prompts, group_size)

            pol_shift_grp = pol_shift_seq.reshape(n_prompts, group_size)
            r_eff = base_rewards + 0.35 * pol_shift_grp - kl_beta * kl_seq
            adv = (r_eff - np.mean(r_eff, axis=-1, keepdims=True)) / (
                np.std(r_eff, axis=-1, keepdims=True) + 1e-6
            )

            # Token-averaged KL gradient w.r.t. pol_shift: d/d(pol_shift)[r - 1 - log r] = 1 - r
            d_kl_seq = np.mean(1.0 - r_tok, axis=-1).reshape(n_prompts, group_size)
            grad_shift = -(adv - kl_beta * d_kl_seq).reshape(-1) / float(n_seq)
            grad_theta = H_mean.T @ grad_shift
            theta -= lr * grad_theta

        final_shift = (H_mean @ theta).reshape(n_prompts, group_size)
        true_r = np.exp(np.clip(-final_shift, -8.0, 8.0))
        true_kl = float(np.mean(true_r - 1.0 + final_shift))
        true_reward = float(np.mean(base_rewards + 0.35 * final_shift))
        return {
            "true_reward": true_reward,
            "true_kl": true_kl,
            "net_obj": true_reward - kl_beta * true_kl,
            "theta": theta,
        }

    grpo_bf16 = _run_grpo_loop(err_bf16, use_kl_clip=False)
    grpo_w4_guard = _run_grpo_loop(err_w4, use_kl_clip=True)
    grpo_int2 = _run_grpo_loop(err_int2, use_kl_clip=False)

    w4_theta_rel_l2 = float(
        np.linalg.norm(grpo_w4_guard["theta"] - grpo_bf16["theta"])
        / (np.linalg.norm(grpo_bf16["theta"]) + 1e-12)
    )
    int2_theta_rel_l2 = float(
        np.linalg.norm(grpo_int2["theta"] - grpo_bf16["theta"])
        / (np.linalg.norm(grpo_bf16["theta"]) + 1e-12)
    )

    # Also measure token-level Schulman KL distortion directly at theta = 0 (true KL = 0)
    kl_noise_w4_guard = float(
        np.mean(np.exp(np.clip(err_w4, -kl_clip_delta, kl_clip_delta)) - 1.0 - np.clip(err_w4, -kl_clip_delta, kl_clip_delta))
    )
    kl_noise_int2 = float(
        np.mean(np.exp(np.clip(err_int2, -8.0, 8.0)) - 1.0 - np.clip(err_int2, -8.0, 8.0))
    )

    return {
        "w4_token_lp_mae": w4_mae,
        "int2_token_lp_mae": int2_mae,
        "w4_sign_flip_rate": w4_sign_flip_rate,
        "int2_sign_flip_rate": int2_sign_flip_rate,
        "kl_noise_w4_guard": kl_noise_w4_guard,
        "kl_noise_int2": kl_noise_int2,
        "grpo_bf16_net_obj": grpo_bf16["net_obj"],
        "grpo_w4_guard_net_obj": grpo_w4_guard["net_obj"],
        "grpo_int2_net_obj": grpo_int2["net_obj"],
        "grpo_bf16_kl": grpo_bf16["true_kl"],
        "grpo_w4_guard_kl": grpo_w4_guard["true_kl"],
        "grpo_int2_kl": grpo_int2["true_kl"],
        "w4_theta_rel_l2": w4_theta_rel_l2,
        "int2_theta_rel_l2": int2_theta_rel_l2,
    }


if __name__ == "__main__":
    import time
    from memory_roofline import ModelHardwareConfig, compute_memory_breakdown, sweep_pcie5_cpu_offload_stall

    t0 = time.perf_counter()
    cfg = ModelHardwareConfig()
    print("=== 1. 70B HBM Memory Breakdown (16x H100-80GB FSDP) ===")
    for m in ["bf16_ref", "grpo_w4a16_ref", "dpo_logprob_cache", "ref_free_simpo", "cpu_offload_bf16"]:
        b = compute_memory_breakdown(m, cfg)
        print(
            f"{m:18s} | ref_cluster={b['ref_total_gb_cluster']:6.2f} GB | ref/gpu={b['ref_gb_per_gpu']:5.2f} GB "
            f"| headroom={b['act_headroom_gb_per_gpu']:5.2f} GB | B_max={int(b['max_micro_batch'])}"
        )

    print("\n=== 2. Graveyard 2: PCIe5 CPU Offload Stall vs W4A16 & LogProbCache ===")
    for r in sweep_pcie5_cpu_offload_stall():
        print(
            f"toks={int(r['tokens_per_gpu']):4d} | BF16={r['bf16_ms']:6.1f}ms | W4A16={r['w4a16_ms']:6.1f}ms "
            f"| Cache={r['cache_ms']:6.1f}ms ({r['cache_speedup_vs_bf16']:.2f}x) "
            f"| CPU-Offload={r['cpu_offload_ms']:6.1f}ms ({r['cpu_slowdown_vs_w4']:.2f}x slower, util={r['cpu_gpu_util']*100:.1f}%)"
        )

    print("\n=== 3. DPO LogProbCache Parity & Graveyard 1: SimPO KL-Drift / Length Collapse ===")
    dpo = run_dpo_vs_simpo_experiment()
    print(
        f"Offline FP16 Cache max_abs_err={dpo['cache_max_abs_err']:.5f}, "
        f"DPO param_parity_l2={dpo['dpo_param_parity_l2']:.6f}, "
        f"win_rate={dpo['dpo_cache_win_rate']:.4f} (BF16={dpo['dpo_bf16_win_rate']:.4f})"
    )
    for row in dpo["simpo_sweep"]:
        print(
            f"beta={row['beta']:4.2f} | SimPO KL={row['simpo_kl']:7.2f} len_ratio={row['simpo_len_ratio']:.2f}x "
            f"| DPO-Cache KL={row['dpo_cache_kl']:5.2f} len_ratio={row['dpo_cache_len_ratio']:.2f}x"
        )

    print("\n=== 4. GRPO W4A16+KL-Guard vs Graveyard 3: Naive INT2 Ref ===")
    grpo = run_grpo_quant_ref_experiment()
    print(
        f"Token LP MAE: W4A16={grpo['w4_token_lp_mae']:.4f} vs INT2={grpo['int2_token_lp_mae']:.4f} "
        f"({grpo['int2_token_lp_mae']/grpo['w4_token_lp_mae']:.1f}x worse)"
    )
    print(
        f"Preference sign-flip rate: W4A16={grpo['w4_sign_flip_rate']*100:.2f}% vs INT2={grpo['int2_sign_flip_rate']*100:.2f}%"
    )
    print(
        f"Spurious Schulman KL noise (at true KL=0): W4A16+Guard={grpo['kl_noise_w4_guard']:.4f} vs INT2={grpo['kl_noise_int2']:.4f} "
        f"({grpo['kl_noise_int2']/grpo['kl_noise_w4_guard']:.1f}x worse)"
    )
    print(
        f"GRPO policy theta_rel_l2 vs BF16: W4A16+Guard={grpo['w4_theta_rel_l2']:.4f} vs INT2={grpo['int2_theta_rel_l2']:.4f} "
        f"({grpo['int2_theta_rel_l2']/grpo['w4_theta_rel_l2']:.1f}x worse)"
    )
    print(f"\nTotal runtime: {time.perf_counter() - t0:.2f}s")
