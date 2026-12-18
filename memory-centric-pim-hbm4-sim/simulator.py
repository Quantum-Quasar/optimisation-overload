"""Deterministic sweep runner for HBM4-PIM vs GPU Tensor Core crossover experiments."""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from algorithms import (
    StepEvalResult,
    bank_local_int4_dequant_gemv,
    bank_tile_stream_attention,
    closed_form_ai_crossover,
    closed_form_dense_batch_crossover,
    evaluate_policy,
    evaluate_prefill_policy,
    exact_reference_attention,
    find_empirical_batch_crossover,
    find_empirical_context_crossover,
    naive_fp16_softmax_attention,
    quantize_int4_groupwise,
)
from hardware import (
    B200_SXM,
    RUBIN_HBM4_GPU,
    RUBIN_HBM4_PIM_DEFAULT,
    make_rubin_hbm4_pim,
)
from models import DEEPSEEK_671B_MOE, LLAMA3_70B_DENSE


def run_full_benchmark() -> Dict[str, object]:
    """Run deterministic analytical + numerical benchmarks and return structured results."""
    gpu = RUBIN_HBM4_GPU
    pim = RUBIN_HBM4_PIM_DEFAULT

    results: Dict[str, object] = {}

    # 1. Closed-form crossovers (Rubin-HBM4-PIM 6x-int, 20W/stack vs Rubin GPU)
    i_star_fp16 = closed_form_ai_crossover(gpu, pim, "fp16")
    i_star_int4 = closed_form_ai_crossover(gpu, pim, "int4")
    b_star_dense_fp16 = closed_form_dense_batch_crossover(gpu, pim, "fp16")
    b_star_dense_int4 = closed_form_dense_batch_crossover(gpu, pim, "int4")

    results["closed_form"] = {
        "I_star_fp16": i_star_fp16,
        "I_star_int4": i_star_int4,
        "B_star_dense_fp16": b_star_dense_fp16,
        "B_star_dense_int4": b_star_dense_int4,
        "thermal_bw_cap_ai1_tbps": pim.thermal_feasible_bw_tbps(1.0, "fp16"),
        "thermal_bw_cap_ai8_tbps": pim.thermal_feasible_bw_tbps(8.0, "fp16"),
    }

    # 2. Empirical batch crossovers B*(L) across 70B Dense & 671B-MoE
    batch_crossovers: Dict[str, object] = {}
    for model_key, model in [("70b_dense", LLAMA3_70B_DENSE), ("671b_moe", DEEPSEEK_671B_MOE)]:
        for prec in ["fp16", "int4"]:
            for ctx in [1024, 8192, 32768, 131072]:
                b_star = find_empirical_batch_crossover(
                    model, ctx, gpu, pim, weight_precision=prec, compare_policy="pure_pim_gated"
                )
                batch_crossovers[f"{model_key}_{prec}_L{ctx}"] = b_star
    results["batch_crossovers_pure_pim_vs_rubin"] = batch_crossovers

    # 3. Empirical context-length crossovers L*(B) where Pure-PIM catches Pure-GPU
    ctx_crossovers: Dict[str, object] = {}
    for b in [8, 16, 24, 32, 48]:
        ctx_crossovers[f"70b_dense_fp16_B{b}"] = find_empirical_context_crossover(
            LLAMA3_70B_DENSE, b, gpu, pim, weight_precision="fp16", compare_policy="pure_pim_gated"
        )
    results["context_crossovers_pure_pim_vs_rubin"] = ctx_crossovers

    # 4. Main comparison grid across B and L for 70B Dense & 671B-MoE
    grid_rows: List[Dict[str, object]] = []
    policies = [
        "pure_gpu",
        "pure_pim_gated",
        "roofline_dispatch_pim",
        "dead_end_ungated_thermal",
        "dead_end_unaligned_pin",
        "dead_end_naive_fp16_softmax",
    ]
    for model in [LLAMA3_70B_DENSE, DEEPSEEK_671B_MOE]:
        for prec in ["fp16", "int4"]:
            for b, ctx in [(1, 8192), (1, 131072), (32, 1024), (32, 32768), (64, 1024), (64, 131072)]:
                row: Dict[str, object] = {
                    "model": model.name,
                    "precision": prec,
                    "B": b,
                    "L": ctx,
                }
                b200_res = evaluate_policy("pure_gpu", model, b, ctx, B200_SXM, pim, prec)
                row["b200_gpu"] = b200_res
                for pol in policies:
                    row[pol] = evaluate_policy(pol, model, b, ctx, gpu, pim, prec)
                grid_rows.append(row)
    results["grid"] = grid_rows

    # 5. Prefill Dead End (L_prefill = 2048 on 70B Dense FP16)
    prefill_gpu = evaluate_prefill_policy("pure_gpu", LLAMA3_70B_DENSE, 2048, gpu, pim, "fp16")
    prefill_pim = evaluate_prefill_policy("pure_pim_gated", LLAMA3_70B_DENSE, 2048, gpu, pim, "fp16")
    prefill_hybrid = evaluate_prefill_policy("roofline_dispatch_pim", LLAMA3_70B_DENSE, 2048, gpu, pim, "fp16")
    results["prefill_2048"] = {
        "gpu_ms": prefill_gpu.tpot_ms,
        "pim_ms": prefill_pim.tpot_ms,
        "hybrid_ms": prefill_hybrid.tpot_ms,
        "pim_slowdown_vs_gpu": prefill_pim.tpot_ms / prefill_gpu.tpot_ms,
        "hybrid_pim_ops": prefill_hybrid.pim_ops,
    }

    # 6. Thermal TDP & Internal BW Multiplier Sensitivity Sweep (70B Dense FP16, B=1, L=32768)
    sensitivity = []
    for alpha in [4.0, 6.0, 8.0]:
        for tdp in [15.0, 20.0, 25.0]:
            p_var = make_rubin_hbm4_pim(internal_bw_multiplier=alpha, tdp_per_stack_watts=tdp)
            r_gpu = evaluate_policy("pure_gpu", LLAMA3_70B_DENSE, 1, 32768, gpu, p_var, "fp16")
            r_hyb = evaluate_policy("roofline_dispatch_pim", LLAMA3_70B_DENSE, 1, 32768, gpu, p_var, "fp16")
            r_ung = evaluate_policy("dead_end_ungated_thermal", LLAMA3_70B_DENSE, 1, 32768, gpu, p_var, "fp16")
            sensitivity.append(
                {
                    "alpha_int": alpha,
                    "tdp_w": tdp,
                    "hybrid_speedup_vs_rubin": r_gpu.tpot_ms / r_hyb.tpot_ms,
                    "ungated_speedup_vs_rubin": r_gpu.tpot_ms / r_ung.tpot_ms,
                    "ungated_slowdown_vs_hybrid": r_ung.tpot_ms / r_hyb.tpot_ms,
                    "ungated_max_tj_c": r_ung.max_junction_temp_c,
                    "hybrid_max_tj_c": r_hyb.max_junction_temp_c,
                }
            )
    results["sensitivity"] = sensitivity

    # 7. Runnable Numerical Kernel Parity (BankTileStream-PIM & INT4 Dequant GEMV)
    rng = np.random.default_rng(42)
    d_head = 128
    seq_len = 16384
    q = rng.standard_normal(d_head)
    k = rng.standard_normal((seq_len, d_head))
    v = rng.standard_normal((seq_len, d_head))
    # Inject +/-12 sigma outlier logits (realistic attention sinks / needle-in-haystack)
    k[1234] = q * (12.0 / math.sqrt(d_head)) * 12.0

    ref_out = exact_reference_attention(q, k, v)
    stream_out, stream_pin_words = bank_tile_stream_attention(q, k, v, num_stacks=8, banks_per_stack=16)
    naive_out, naive_pin_words = naive_fp16_softmax_attention(q, k, v)

    stream_max_err = float(np.max(np.abs(stream_out - ref_out)))
    naive_has_nan_or_inf = bool(not np.all(np.isfinite(naive_out)))

    m_dim, k_dim = 512, 1024
    w_fp = rng.standard_normal((m_dim, k_dim)) * 0.1
    x_vec = rng.standard_normal(k_dim)
    qw, sc, zp = quantize_int4_groupwise(w_fp, group_size=128)
    w_deq_ref = (qw.astype(np.float64) * sc[:, :, None] + zp[:, :, None]).reshape(m_dim, k_dim)
    y_ref = w_deq_ref @ x_vec
    y_pim = bank_local_int4_dequant_gemv(x_vec, qw, sc, zp, num_stacks=8)
    int4_max_err = float(np.max(np.abs(y_pim - y_ref)))

    results["numerical_parity"] = {
        "bank_tile_stream_max_abs_err": stream_max_err,
        "bank_tile_stream_pin_words": stream_pin_words,
        "naive_fp16_pin_words": naive_pin_words,
        "pin_traffic_reduction_x": naive_pin_words / stream_pin_words,
        "naive_fp16_has_nan_or_inf": naive_has_nan_or_inf,
        "int4_dequant_gemv_max_abs_err": int4_max_err,
    }
    return results


def _print_summary(res: Dict[str, object]) -> None:
    cf = res["closed_form"]
    print("=== Closed-Form Crossovers (Rubin-HBM4-PIM 6x-int, 20W/stack vs Rubin GPU) ===")
    print(f"  I*_fp16 = {cf['I_star_fp16']:.2f} FLOP/B  -> B*_dense_fp16 = {cf['B_star_dense_fp16']:.2f}")
    print(f"  I*_int4 = {cf['I_star_int4']:.2f} FLOP/B  -> B*_dense_int4 = {cf['B_star_dense_int4']:.2f}")
    print(f"  Thermally feasible BW @ AI=1: {cf['thermal_bw_cap_ai1_tbps']:.2f} TB/s (vs 96.0 TB/s raw, 16.0 TB/s pin)")
    print(f"  Thermally feasible BW @ AI=8: {cf['thermal_bw_cap_ai8_tbps']:.2f} TB/s")

    print("\n=== Empirical Batch Crossovers B*(L) (Pure-PIM vs Rubin GPU) ===")
    for k, v in res["batch_crossovers_pure_pim_vs_rubin"].items():
        print(f"  {k}: B* = {v}")

    print("\n=== Empirical Context Crossovers L*(B) (Pure-PIM vs Rubin GPU, 70B Dense FP16) ===")
    for k, v in res["context_crossovers_pure_pim_vs_rubin"].items():
        print(f"  {k}: L* = {v}")

    print("\n=== Key Decode Grid Points (TPOT ms, Speedup vs Rubin GPU, Energy mJ/tok) ===")
    for row in res["grid"]:
        g: StepEvalResult = row["pure_gpu"]
        b2: StepEvalResult = row["b200_gpu"]
        p: StepEvalResult = row["pure_pim_gated"]
        h: StepEvalResult = row["roofline_dispatch_pim"]
        u: StepEvalResult = row["dead_end_ungated_thermal"]
        ua: StepEvalResult = row["dead_end_unaligned_pin"]
        ns: StepEvalResult = row["dead_end_naive_fp16_softmax"]
        print(
            f"{row['model']} [{row['precision']}] B={row['B']:>2} L={row['L']:>6} | "
            f"B200={b2.tpot_ms:6.2f}ms Rubin={g.tpot_ms:6.2f}ms "
            f"PurePIM={p.tpot_ms:6.2f}ms ({g.tpot_ms/p.tpot_ms:4.2f}x) "
            f"Hybrid={h.tpot_ms:6.2f}ms ({g.tpot_ms/h.tpot_ms:4.2f}x, vsB200={b2.tpot_ms/h.tpot_ms:4.2f}x) | "
            f"E_gpu={g.energy_mj_per_token:6.1f} vs E_hyb={h.energy_mj_per_token:6.1f} mJ/tok ({g.energy_mj_per_token/h.energy_mj_per_token:4.2f}x) | "
            f"DeadEnds[Ung={u.tpot_ms:6.2f} Unal={ua.tpot_ms:6.2f} NaiveS={ns.tpot_ms:6.2f}] "
            f"PIMops={h.pim_ops}"
        )

    pf = res["prefill_2048"]
    print(
        f"\n=== Prefill Dead End (70B Dense FP16, L_prefill=2048) ===\n"
        f"  Rubin GPU: {pf['gpu_ms']:.2f} ms | Pure-PIM: {pf['pim_ms']:.2f} ms "
        f"({pf['pim_slowdown_vs_gpu']:.2f}x SLOWER!) | Hybrid: {pf['hybrid_ms']:.2f} ms (PIMops={pf['hybrid_pim_ops']})"
    )

    print("\n=== Sensitivity Sweep (70B Dense FP16, B=1, L=32768) ===")
    for s in res["sensitivity"]:
        print(
            f"  alpha={s['alpha_int']:.0f}x TDP={s['tdp_w']:.0f}W | "
            f"Hybrid={s['hybrid_speedup_vs_rubin']:.2f}x (Tj={s['hybrid_max_tj_c']:.1f}C) | "
            f"Ungated={s['ungated_speedup_vs_rubin']:.2f}x (Tj={s['ungated_max_tj_c']:.1f}C, "
            f"{s['ungated_slowdown_vs_hybrid']:.2f}x slower than Hybrid)"
        )

    np_res = res["numerical_parity"]
    print(
        f"\n=== Numerical Kernel Parity (L=16384, +/-12 sigma outlier) ===\n"
        f"  BankTileStream-PIM max_err = {np_res['bank_tile_stream_max_abs_err']:.3e} | "
        f"pin_words = {np_res['bank_tile_stream_pin_words']} vs {np_res['naive_fp16_pin_words']} "
        f"({np_res['pin_traffic_reduction_x']:.1f}x reduction)\n"
        f"  Naive FP16 Softmax NaN/Inf = {np_res['naive_fp16_has_nan_or_inf']}\n"
        f"  Bank-Local INT4 Dequant GEMV max_err = {np_res['int4_dequant_gemv_max_abs_err']:.3e}"
    )


if __name__ == "__main__":
    _print_summary(run_full_benchmark())
