"""
Simulator for `npu-mobile-int4-kv-offload/`:
Smartphone/Edge NPU + LPDDR5X heterogeneous prefill/decode splitting with
thermal-envelope DVFS throttling control.

Hardware & Model Regime:
- 7B INT4-W4A8 LLM (32 layers, GQA 8 KV heads, 128 head_dim, 3584 MB weights)
- Mobile Flagship SoC (warm sustained session):
  - NPU: 80 TOPS INT4 / 40 TOPS INT8, 16 MB on-chip SRAM
  - Mobile CPU (big cores): 1.6 TFLOPS FP16
  - LPDDR5X-8533: 68.0 GB/s peak bandwidth, 8192 MB unified RAM budget
  - Thermal envelope: 2-node RC thermal model (die + skin), T_die_crit = 85.0 C,
    T_skin_crit = 43.0 C, 5.5 W sustained TDP.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class MobileSoCConfig:
    # Model specs (7B GQA-8)
    n_layers: int = 32
    n_kv_heads: int = 8
    head_dim: int = 128
    hidden_dim: int = 4096
    weights_mb_int4: float = 3584.0       # 7B * 0.5 bytes/param + scales
    weights_mb_fp16: float = 14336.0      # 7B * 2 bytes/param (exceeds 8GB!)
    group_size: int = 64                  # INT4 KV group size

    # Compute & memory specs
    npu_tops_int4: float = 80.0           # 80 TOPS INT4
    cpu_tflops_fp16: float = 1.6          # 1.6 TFLOPS mobile CPU
    lpddr5x_bw_gbps: float = 68.0         # 68 GB/s LPDDR5X-8533
    npu_sram_mb: float = 16.0             # 16 MB on-chip SRAM
    unified_ram_mb: float = 8192.0        # 8 GB unified RAM budget

    # Thermal 2-node RC model (die + skin, warm handheld session)
    t_ambient_c: float = 25.0
    t_die_init_c: float = 66.0
    t_skin_init_c: float = 38.5
    t_die_crit_c: float = 85.0
    t_skin_crit_c: float = 43.0
    p_static_w: float = 1.2               # leakage + DRAM idle
    p_dyn_max_w: float = 10.5             # peak dynamic power at f=1.0
    c_die_j_per_c: float = 1.8            # die thermal capacitance (J/C)
    c_skin_j_per_c: float = 22.0          # chassis/skin thermal capacitance (J/C)
    r_die_to_skin: float = 5.5            # C/W
    r_skin_to_amb: float = 3.0            # C/W


@dataclass
class RunMetrics:
    policy: str
    prefill_ttft_ms: float
    mean_tpot_ms: float
    p99_tpot_ms: float
    max_tpot_ms: float
    sustained_tok_per_s: float
    peak_die_temp_c: float
    peak_skin_temp_c: float
    thermal_violations: int
    mean_power_w: float
    ram_footprint_mb: float
    fits_unified_ram: bool
    kv_bytes_per_token: int


def kv_bytes_per_token_fp16(cfg: MobileSoCConfig) -> int:
    # 2 (K and V) * n_layers * n_kv_heads * head_dim * 2 bytes
    return 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * 2


def kv_bytes_per_token_int4(cfg: MobileSoCConfig) -> int:
    # Symmetric+offset group-64 INT4: 0.5 bytes/elem + 4 bytes (FP16 scale + zero-point) per 64 elems
    elems_per_tok = 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim
    groups = elems_per_tok // cfg.group_size
    return (elems_per_tok // 2) + groups * 4


def quantize_dequantize_kv_int4(
    kv_fp64: np.ndarray, group_size: int = 64
) -> Tuple[np.ndarray, float, float]:
    """
    Exact symmetric+offset group-64 INT4 KV quantization and dequantization.
    Returns (reconstructed_fp64, max_abs_err, mean_cosine_sim).
    """
    orig_shape = kv_fp64.shape
    flat = kv_fp64.reshape(-1, group_size)
    mins = flat.min(axis=1, keepdims=True)
    maxs = flat.max(axis=1, keepdims=True)
    scales = np.maximum((maxs - mins) / 15.0, 1e-12)
    q = np.clip(np.round((flat - mins) / scales), 0, 15).astype(np.uint8)
    deq = (q.astype(np.float64) * scales + mins).reshape(orig_shape)

    max_abs_err = float(np.max(np.abs(kv_fp64 - deq)))
    num = np.sum(kv_fp64 * deq, axis=-1)
    den = np.linalg.norm(kv_fp64, axis=-1) * np.linalg.norm(deq, axis=-1) + 1e-12
    mean_cos = float(np.mean(num / den))
    return deq, max_abs_err, mean_cos


def verify_int4_kv_numerical_parity(
    n_tokens: int = 128, head_dim: int = 128, seed: int = 42
) -> Dict[str, float]:
    """Verify INT4 KV quantization accuracy and attention output fidelity."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((1, head_dim)) * 0.5
    k = rng.standard_normal((n_tokens, head_dim)) * 0.5
    v = rng.standard_normal((n_tokens, head_dim)) * 0.5

    k_deq, k_max_err, k_cos = quantize_dequantize_kv_int4(k, group_size=64)
    v_deq, v_max_err, v_cos = quantize_dequantize_kv_int4(v, group_size=64)

    scale = 1.0 / math.sqrt(head_dim)
    logits_ref = (q @ k.T) * scale
    logits_ref -= np.max(logits_ref, axis=-1, keepdims=True)
    attn_ref = np.exp(logits_ref) / np.sum(np.exp(logits_ref), axis=-1, keepdims=True)
    out_ref = attn_ref @ v

    logits_q = (q @ k_deq.T) * scale
    logits_q -= np.max(logits_q, axis=-1, keepdims=True)
    attn_q = np.exp(logits_q) / np.sum(np.exp(logits_q), axis=-1, keepdims=True)
    out_q = attn_q @ v_deq

    attn_l1_err = float(np.sum(np.abs(attn_ref - attn_q)))
    out_cos = float(
        np.dot(out_ref.ravel(), out_q.ravel())
        / (np.linalg.norm(out_ref) * np.linalg.norm(out_q) + 1e-12)
    )
    return {
        "k_cos_sim": k_cos,
        "v_cos_sim": v_cos,
        "k_max_abs_err": k_max_err,
        "v_max_abs_err": v_max_err,
        "attn_l1_err": attn_l1_err,
        "attn_out_cos_sim": out_cos,
    }


def compute_sram_tile_budget(cfg: MobileSoCConfig) -> Dict[str, float]:
    """Verify double-buffered weight + KV tile fits in 16 MB NPU SRAM."""
    weight_tile_mb = 4.5
    kv_page_mb = 1.0
    act_tile_mb = 0.5
    double_buf_mb = 2.0 * (weight_tile_mb + kv_page_mb + act_tile_mb)
    return {
        "double_buf_sram_mb": double_buf_mb,
        "npu_sram_cap_mb": cfg.npu_sram_mb,
        "fits_sram": float(double_buf_mb <= cfg.npu_sram_mb),
    }


def _step_thermal(
    t_die: float, t_skin: float, freq: float, dt_s: float, cfg: MobileSoCConfig
) -> Tuple[float, float, float]:
    """2-node RC thermal update with cubic dynamic power P(f) = P_static + P_dyn * f^3."""
    power = cfg.p_static_w + cfg.p_dyn_max_w * (freq ** 3)
    n_sub = 10
    h = dt_s / n_sub
    for _ in range(n_sub):
        q_die_skin = (t_die - t_skin) / cfg.r_die_to_skin
        q_skin_amb = (t_skin - cfg.t_ambient_c) / cfg.r_skin_to_amb
        t_die += h * (power - q_die_skin) / cfg.c_die_j_per_c
        t_skin += h * (q_die_skin - q_skin_amb) / cfg.c_skin_j_per_c
    return t_die, t_skin, power


def _predict_temp_horizon(
    t_die: float, t_skin: float, freq: float, horizon_s: float, cfg: MobileSoCConfig
) -> Tuple[float, float]:
    """Predict die and skin temperatures over a short lookahead horizon."""
    td, ts, _ = _step_thermal(t_die, t_skin, freq, horizon_s, cfg)
    return td, ts


def simulate_policy(
    policy: str,
    prefill_len: int = 2048,
    decode_steps: int = 240,
    cfg: MobileSoCConfig | None = None,
) -> RunMetrics:
    """
    Simulate one end-to-end mobile prefill + sustained decode session.
    Policies:
      - 'hetero_mpc'   : Novel Algos 1+2 (NPU prefill + INT4 double-buffered KV + ThermalMPC-DVFS)
      - 'f1_cpu_fp16'  : F1 All-CPU LPDDR5X FP16 KV (no NPU offload, FP16 KV)
      - 'f2_reactive'  : F2 NPU + INT4 KV with Reactive Thermal-Trip DVFS (100% -> 35% clamp)
      - 'f3_sync_fp16' : F3 NPU + Naive Sync FP16 KV Offload (no double buffering, no INT4 KV)
    """
    if cfg is None:
        cfg = MobileSoCConfig()

    # 1. Prefill TTFT (7B model ~ 14e9 FLOPs/token)
    prefill_flops = 2.0 * 7.0e9 * prefill_len
    if policy == "f1_cpu_fp16":
        prefill_ttft_ms = (prefill_flops / (cfg.cpu_tflops_fp16 * 0.70 * 1e12)) * 1000.0
    else:
        prefill_ttft_ms = (prefill_flops / (cfg.npu_tops_int4 * 0.72 * 1e12)) * 1000.0

    # KV bytes per token & RAM footprint
    if policy in ("hetero_mpc", "f2_reactive"):
        kv_bpt = kv_bytes_per_token_int4(cfg)
    else:
        kv_bpt = kv_bytes_per_token_fp16(cfg)

    total_ctx = prefill_len + decode_steps
    kv_total_mb = (total_ctx * kv_bpt) / (1024.0 * 1024.0)
    act_mb = 256.0
    weights_mb = cfg.weights_mb_int4
    ram_mb = weights_mb + kv_total_mb + act_mb

    # Thermal initial state after prefill burst
    t_die = cfg.t_die_init_c
    t_skin = cfg.t_skin_init_c
    t_die, t_skin, _ = _step_thermal(t_die, t_skin, 1.0, min(prefill_ttft_ms / 1000.0, 2.0), cfg)

    tpots_ms: List[float] = []
    powers_w: List[float] = []
    thermal_violations = 0
    peak_die = t_die
    peak_skin = t_skin

    # Reactive thermal clamp state (for F2)
    clamped = False
    clamp_cooldown = 0

    # Discrete OPP frequencies for ThermalMPC-DVFS
    opp_freqs = [1.00, 0.92, 0.84, 0.78, 0.72, 0.66, 0.60]

    for step in range(decode_steps):
        cur_ctx = prefill_len + step + 1
        kv_bytes = cur_ctx * kv_bpt
        weight_bytes = weights_mb * 1024.0 * 1024.0

        # Frequency selection by DVFS governor
        if policy in ("hetero_mpc", "f3_sync_fp16"):
            chosen_f = opp_freqs[-1]
            for f in opp_freqs:
                td_pred, ts_pred = _predict_temp_horizon(t_die, t_skin, f, 2.0, cfg)
                if td_pred <= cfg.t_die_crit_c - 1.5 and ts_pred <= cfg.t_skin_crit_c - 0.5:
                    chosen_f = f
                    break
            freq = chosen_f
        elif policy == "f2_reactive":
            if clamped:
                clamp_cooldown -= 1
                if t_die <= cfg.t_die_crit_c - 10.0 and clamp_cooldown <= 0:
                    clamped = False
            else:
                if t_die >= cfg.t_die_crit_c or t_skin >= cfg.t_skin_crit_c:
                    clamped = True
                    clamp_cooldown = 28
            freq = 0.35 if clamped else 1.00
        else:
            freq = 0.82

        # Effective LPDDR5X bandwidth scales sub-linearly with SoC OPP frequency
        eff_bw_bps = cfg.lpddr5x_bw_gbps * (0.25 + 0.75 * freq) * 1e9
        t_weight_s = weight_bytes / eff_bw_bps
        t_kv_s = kv_bytes / eff_bw_bps

        if policy in ("hetero_mpc", "f2_reactive"):
            t_compute_s = (2.0 * 7.0e9) / (cfg.npu_tops_int4 * freq * 0.50 * 1e12)
            t_dma_s = max(t_weight_s, t_kv_s) + 0.0012
            t_tok_s = max(t_dma_s, t_compute_s)
        elif policy == "f3_sync_fp16":
            t_layer_sync_s = cfg.n_layers * 0.00045
            t_tok_s = t_weight_s + t_kv_s + t_layer_sync_s
        else:
            # F1 All-CPU FP16: serialized weight + FP16 KV + memory/dequant-bound CPU GEMV
            t_compute_s = (2.0 * 7.0e9) / (cfg.cpu_tflops_fp16 * freq * 0.16 * 1e12)
            t_tok_s = t_weight_s + t_kv_s + t_compute_s

        t_die, t_skin, power = _step_thermal(t_die, t_skin, freq, t_tok_s, cfg)
        peak_die = max(peak_die, t_die)
        peak_skin = max(peak_skin, t_skin)
        if t_die > cfg.t_die_crit_c or t_skin > cfg.t_skin_crit_c:
            thermal_violations += 1

        tpots_ms.append(t_tok_s * 1000.0)
        powers_w.append(power)

    arr = np.array(tpots_ms, dtype=np.float64)
    mean_tpot = float(np.mean(arr))
    p99_tpot = float(np.percentile(arr, 99))
    max_tpot = float(np.max(arr))
    sustained_tps = 1000.0 / mean_tpot

    return RunMetrics(
        policy=policy,
        prefill_ttft_ms=round(prefill_ttft_ms, 3),
        mean_tpot_ms=round(mean_tpot, 3),
        p99_tpot_ms=round(p99_tpot, 3),
        max_tpot_ms=round(max_tpot, 3),
        sustained_tok_per_s=round(sustained_tps, 3),
        peak_die_temp_c=round(peak_die, 3),
        peak_skin_temp_c=round(peak_skin, 3),
        thermal_violations=thermal_violations,
        mean_power_w=round(float(np.mean(powers_w)), 3),
        ram_footprint_mb=round(ram_mb, 3),
        fits_unified_ram=(ram_mb <= cfg.unified_ram_mb),
        kv_bytes_per_token=kv_bpt,
    )


def run_all_policies(
    prefill_len: int = 2048, decode_steps: int = 240
) -> Dict[str, RunMetrics]:
    cfg = MobileSoCConfig()
    return {
        p: simulate_policy(p, prefill_len=prefill_len, decode_steps=decode_steps, cfg=cfg)
        for p in ("hetero_mpc", "f1_cpu_fp16", "f2_reactive", "f3_sync_fp16")
    }


if __name__ == "__main__":
    results = run_all_policies()
    for name, m in results.items():
        print(
            f"{name:14s} | TTFT={m.prefill_ttft_ms:8.2f} ms | "
            f"mean_TPOT={m.mean_tpot_ms:6.2f} ms | p99={m.p99_tpot_ms:6.2f} ms | "
            f"tok/s={m.sustained_tok_per_s:5.2f} | peak_die={m.peak_die_temp_c:5.2f}C | "
            f"peak_skin={m.peak_skin_temp_c:5.2f}C | viol={m.thermal_violations:3d} | "
            f"P={m.mean_power_w:4.2f}W | RAM={m.ram_footprint_mb:6.1f} MB"
        )
