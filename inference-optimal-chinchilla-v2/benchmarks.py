"""
Deterministic Benchmark & Falsification Suite for `inference-optimal-chinchilla-v2`.

Runs:
1. Algorithm 1 (`QuantAware-LifeOpt-Scale`) KKT exactness & regime sweep across
   lifetime demand I_inf in [1e12, 1e15], bitwidths {2, 3, 4, 6, 8, 16}, PTQ vs QAT,
   across USD, Energy (kWh), and compute-equivalent FLOPs.
2. Algorithm 2 (`Pareto-Regime-Router`) joint (b*, mode*, rho*) frontier & exact
   crossover boundaries (4-bit over-training vs. 8-bit Chinchilla, PTQ->QAT reversal,
   and MoE vs. dense batch-size crossover).
3. Dead End 1 Falsification: Classical Chinchilla (D/N=20) on 1e14-1e15 token workloads.
4. Dead End 2 Falsification: Extreme over-training (D/N > 1,000) + post-hoc 2-bit/3-bit PTQ
   vs. iso-byte-budget 4-bit models.
5. Dead End 3 Falsification: KV-cache-blind N* sizing at long context (32K-128K).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from scaling_model import HardwareEconomics, ScalingParams
from solvers import (
    chinchilla_baseline_config,
    find_demand_crossover_4bit_vs_8bit_chinchilla,
    find_quant_reversal_crossover_4bit_ptq_vs_8bit_lifeopt,
    pareto_regime_router,
    quant_aware_lifeopt_scale,
)


def run_all_benchmarks() -> Dict[str, Any]:
    scaling = ScalingParams()
    econ = HardwareEconomics(decode_batch_size=32, context_length=4096)

    # Target loss corresponding to a strong production LLM (~1.95 nats)
    l_target = 1.95

    # ------------------------------------------------------------------
    # 1. Demand Sweep: Chinchilla (D/N=20, 8-bit/16-bit) vs QuantAware-LifeOpt-Scale
    # ------------------------------------------------------------------
    demand_sweep: List[Dict[str, Any]] = []
    max_kkt = 0.0
    for log10_i in [12, 13, 14, 15]:
        i_inf = 10.0 ** log10_i
        chin8 = chinchilla_baseline_config(
            l_target, i_inf, bitwidth=8, rho=1.0, mode="PTQ", fixed_dn_ratio=20.0, scaling=scaling, econ=econ
        )
        chin16 = chinchilla_baseline_config(
            l_target, i_inf, bitwidth=16, rho=1.0, mode="PTQ", fixed_dn_ratio=20.0, scaling=scaling, econ=econ
        )
        opt8 = quant_aware_lifeopt_scale(
            l_target, i_inf, bitwidth=8, rho=1.0, mode="PTQ", scaling=scaling, econ=econ
        )
        opt4_ptq = quant_aware_lifeopt_scale(
            l_target, i_inf, bitwidth=4, rho=1.0, mode="PTQ", scaling=scaling, econ=econ
        )
        opt4_qat = quant_aware_lifeopt_scale(
            l_target, i_inf, bitwidth=4, rho=1.0, mode="QAT", scaling=scaling, econ=econ
        )
        router_dense = pareto_regime_router(
            l_target, i_inf, bitwidths=(2, 3, 4, 6, 8, 16), rhos=(1.0,), scaling=scaling, econ=econ
        )
        router_full = pareto_regime_router(
            l_target, i_inf, bitwidths=(2, 3, 4, 6, 8, 16), rhos=(1.0, 0.5, 0.25, 0.125), scaling=scaling, econ=econ
        )

        # Energy (kWh) and FLOPs verification at I_inf = 1e14
        chin8_kwh = chinchilla_baseline_config(
            l_target, i_inf, bitwidth=8, rho=1.0, mode="PTQ", fixed_dn_ratio=20.0, scaling=scaling, econ=econ, unit="kwh"
        )
        best_full_kwh = quant_aware_lifeopt_scale(
            l_target, i_inf, bitwidth=router_full.best.bitwidth, rho=router_full.best.rho,
            mode=router_full.best.mode, scaling=scaling, econ=econ, unit="kwh"
        )

        for cfg in (opt8, opt4_ptq, opt4_qat, router_dense.best, router_full.best, best_full_kwh):
            max_kkt = max(max_kkt, cfg.kkt_residual)

        demand_sweep.append(
            {
                "log10_I_inf": log10_i,
                "I_inf": i_inf,
                "chinchilla_8b_usd": chin8.total_cost,
                "chinchilla_16b_usd": chin16.total_cost,
                "chinchilla_8b_kwh": chin8_kwh.total_cost,
                "chinchilla_8b_N_B": chin8.n_act / 1e9,
                "chinchilla_8b_D_T": chin8.d_tokens / 1e12,
                "lifeopt_8b_usd": opt8.total_cost,
                "lifeopt_8b_N_B": opt8.n_act / 1e9,
                "lifeopt_8b_D_over_N": opt8.d_over_n_act,
                "lifeopt_4b_ptq_usd": opt4_ptq.total_cost,
                "lifeopt_4b_ptq_N_B": opt4_ptq.n_act / 1e9,
                "lifeopt_4b_ptq_D_over_N": opt4_ptq.d_over_n_act,
                "lifeopt_4b_ptq_quant_pen": opt4_ptq.quant_penalty,
                "lifeopt_4b_qat_usd": opt4_qat.total_cost,
                "lifeopt_4b_qat_N_B": opt4_qat.n_act / 1e9,
                "lifeopt_4b_qat_D_over_N": opt4_qat.d_over_n_act,
                "best_dense_cfg": f"b={router_dense.best.bitwidth},{router_dense.best.mode}",
                "best_dense_usd": router_dense.best.total_cost,
                "best_full_cfg": f"b={router_full.best.bitwidth},{router_full.best.mode},rho={router_full.best.rho}",
                "best_full_usd": router_full.best.total_cost,
                "best_full_kwh": best_full_kwh.total_cost,
                "waste_chin8_vs_lifeopt4_ptq_x": chin8.total_cost / opt4_ptq.total_cost,
                "waste_chin8_vs_lifeopt4_qat_x": chin8.total_cost / opt4_qat.total_cost,
                "waste_chin8_vs_best_dense_x": chin8.total_cost / router_dense.best.total_cost,
                "waste_chin8_vs_best_full_x": chin8.total_cost / router_full.best.total_cost,
                "waste_chin8_vs_best_full_kwh_x": chin8_kwh.total_cost / best_full_kwh.total_cost,
                "waste_chin16_vs_best_dense_x": chin16.total_cost / router_dense.best.total_cost,
            }
        )

    # ------------------------------------------------------------------
    # 2. Exact Crossover Boundaries & Quantization Reversal Regime
    # ------------------------------------------------------------------
    i_cross_4ptq_vs_chin8 = find_demand_crossover_4bit_vs_8bit_chinchilla(
        l_target, mode_4bit="PTQ", rho=1.0, scaling=scaling, econ=econ
    )
    i_cross_4qat_vs_chin8 = find_demand_crossover_4bit_vs_8bit_chinchilla(
        l_target, mode_4bit="QAT", rho=1.0, scaling=scaling, econ=econ
    )
    i_cross_4ptq_vs_4qat = find_quant_reversal_crossover_4bit_ptq_vs_8bit_lifeopt(
        l_target, rho=1.0, scaling=scaling, econ=econ
    )

    # Quantization Reversal Demonstration at I_inf = 1e15:
    i_high = 1e15
    reversal_rows = []
    for b in [16, 8, 6, 4, 3, 2]:
        cfg = quant_aware_lifeopt_scale(
            l_target, i_high, bitwidth=b, rho=1.0, mode="PTQ", scaling=scaling, econ=econ
        )
        max_kkt = max(max_kkt, cfg.kkt_residual)
        reversal_rows.append(
            {
                "bitwidth": b,
                "N_opt_B": cfg.n_act / 1e9,
                "D_opt_T": cfg.d_tokens / 1e12,
                "D_over_N": cfg.d_over_n_act,
                "quant_penalty": cfg.quant_penalty,
                "total_usd": cfg.total_cost,
                "n_min_feasible_B": cfg.n_min_feasible / 1e9,
                "kkt_residual": cfg.kkt_residual,
            }
        )

    # ------------------------------------------------------------------
    # 3. Dead End 2: Extreme Over-Training (D/N > 1,000) + 2-bit/3-bit PTQ
    #    vs Iso-Byte-Budget 4-bit Model
    # ------------------------------------------------------------------
    weight_budget_bytes = 4.0e9  # 4 GB weights
    n_2bit = weight_budget_bytes * 8.0 / 2.0   # 16B
    n_3bit = weight_budget_bytes * 8.0 / 3.0   # 10.67B
    n_4bit = weight_budget_bytes * 8.0 / 4.0   # 8B

    d_extreme_2b = 1200.0 * n_2bit  # 19.2T tokens (D/N = 1200)
    loss_2bit_extreme = scaling.loss(n_2bit, d_extreme_2b, bitwidth=2, rho=1.0, mode="PTQ")
    dq_2bit_extreme = scaling.quant_penalty(n_2bit, d_extreme_2b, bitwidth=2, mode="PTQ")

    d_extreme_3b = 1200.0 * n_3bit  # 12.8T tokens (D/N = 1200)
    loss_3bit_extreme = scaling.loss(n_3bit, d_extreme_3b, bitwidth=3, rho=1.0, mode="PTQ")
    dq_3bit_extreme = scaling.quant_penalty(n_3bit, d_extreme_3b, bitwidth=3, mode="PTQ")

    # Iso-byte 4-bit model (8B params, 4 GB weights) trained at moderate D/N = 300 (8x fewer train FLOPs than 2-bit)
    d_4bit_mod = 300.0 * n_4bit  # 2.4T tokens
    loss_4bit_iso_byte = scaling.loss(n_4bit, d_4bit_mod, bitwidth=4, rho=1.0, mode="PTQ")
    dq_4bit_iso_byte = scaling.quant_penalty(n_4bit, d_4bit_mod, bitwidth=4, mode="PTQ")

    opt2_1e14 = quant_aware_lifeopt_scale(l_target, 1e14, bitwidth=2, rho=1.0, mode="PTQ", scaling=scaling, econ=econ)
    opt3_1e14 = quant_aware_lifeopt_scale(l_target, 1e14, bitwidth=3, rho=1.0, mode="PTQ", scaling=scaling, econ=econ)
    opt4_1e14 = quant_aware_lifeopt_scale(l_target, 1e14, bitwidth=4, rho=1.0, mode="PTQ", scaling=scaling, econ=econ)

    dead_end_2 = {
        "weight_budget_gb": weight_budget_bytes / 1e9,
        "2bit_N_B": n_2bit / 1e9,
        "2bit_D_over_N": 1200.0,
        "2bit_quant_penalty_nats": dq_2bit_extreme,
        "2bit_total_loss_nats": loss_2bit_extreme,
        "3bit_N_B": n_3bit / 1e9,
        "3bit_D_over_N": 1200.0,
        "3bit_quant_penalty_nats": dq_3bit_extreme,
        "3bit_total_loss_nats": loss_3bit_extreme,
        "iso_byte_4bit_N_B": n_4bit / 1e9,
        "iso_byte_4bit_D_over_N": 300.0,
        "iso_byte_4bit_quant_penalty_nats": dq_4bit_iso_byte,
        "iso_byte_4bit_total_loss_nats": loss_4bit_iso_byte,
        "iso_loss_1e14_2bit_over_4bit_cost_x": opt2_1e14.total_cost / opt4_1e14.total_cost,
        "iso_loss_1e14_3bit_over_4bit_cost_x": opt3_1e14.total_cost / opt4_1e14.total_cost,
        "iso_loss_1e14_2bit_N_B": opt2_1e14.n_act / 1e9,
        "iso_loss_1e14_3bit_N_B": opt3_1e14.n_act / 1e9,
        "iso_loss_1e14_4bit_N_B": opt4_1e14.n_act / 1e9,
    }

    # ------------------------------------------------------------------
    # 4. Dead End 3: KV-Cache-Blind Sizing at Long Context (4K, 32K, 128K)
    #    Evaluated at b=8 (unpinned from quantization floor) and I_inf = 1e13
    # ------------------------------------------------------------------
    kv_results = []
    for ctx_len in [4096, 32768, 131072]:
        econ_ctx = HardwareEconomics(decode_batch_size=32, context_length=ctx_len)
        i_ctx = 1e13
        aware = quant_aware_lifeopt_scale(
            l_target, i_ctx, bitwidth=8, rho=1.0, mode="PTQ", scaling=scaling, econ=econ_ctx, include_kv_cache=True
        )
        blind = quant_aware_lifeopt_scale(
            l_target, i_ctx, bitwidth=8, rho=1.0, mode="PTQ", scaling=scaling, econ=econ_ctx, include_kv_cache=False
        )
        true_blind_bd = econ_ctx.lifetime_cost_breakdown(
            blind.n_act, blind.d_tokens, i_ctx, bitwidth=8, rho=1.0, mode="PTQ", scaling=scaling, include_kv_cache=True
        )
        kv_results.append(
            {
                "context_length": ctx_len,
                "bitwidth": 8,
                "I_inf": i_ctx,
                "aware_N_B": aware.n_act / 1e9,
                "aware_D_over_N": aware.d_over_n_act,
                "aware_true_usd": aware.total_cost,
                "aware_kv_share_pct": 100.0 * aware.inf_kv_cost / aware.total_cost,
                "blind_N_B": blind.n_act / 1e9,
                "blind_D_over_N": blind.d_over_n_act,
                "blind_predicted_usd": blind.total_cost,
                "blind_true_usd": true_blind_bd["total_cost"],
                "blind_cost_underestimation_x": true_blind_bd["total_cost"] / blind.total_cost,
                "blind_excess_cost_pct": 100.0 * (true_blind_bd["total_cost"] / aware.total_cost - 1.0),
                "blind_oversize_N_x": blind.n_act / aware.n_act,
            }
        )

    # ------------------------------------------------------------------
    # 5. MoE Sparsity vs. Dense Batch-Size Crossover (Coupon-Collector Trough)
    # ------------------------------------------------------------------
    moe_batch_sweep = []
    for b_dec in [1, 4, 16, 64, 256]:
        econ_b = HardwareEconomics(decode_batch_size=b_dec, context_length=4096)
        dense = quant_aware_lifeopt_scale(
            l_target, 1e14, bitwidth=4, rho=1.0, mode="QAT", scaling=scaling, econ=econ_b
        )
        moe4 = quant_aware_lifeopt_scale(
            l_target, 1e14, bitwidth=4, rho=0.25, mode="QAT", scaling=scaling, econ=econ_b
        )
        moe8 = quant_aware_lifeopt_scale(
            l_target, 1e14, bitwidth=4, rho=0.125, mode="QAT", scaling=scaling, econ=econ_b
        )
        moe_batch_sweep.append(
            {
                "decode_batch_size": b_dec,
                "dense_usd": dense.total_cost,
                "moe_rho025_usd": moe4.total_cost,
                "moe_rho0125_usd": moe8.total_cost,
                "best_moe_over_dense_ratio": min(moe4.total_cost, moe8.total_cost) / dense.total_cost,
                "moe_rho0125_min_gpus_hbm": moe8.min_gpus_hbm,
                "dense_min_gpus_hbm": dense.min_gpus_hbm,
            }
        )

    return {
        "l_target": l_target,
        "max_kkt_residual": max_kkt,
        "demand_sweep": demand_sweep,
        "crossovers": {
            "I_star_4bit_ptq_vs_8bit_chinchilla": i_cross_4ptq_vs_chin8,
            "I_star_4bit_qat_vs_8bit_chinchilla": i_cross_4qat_vs_chin8,
            "I_star_4bit_ptq_to_qat_reversal": i_cross_4ptq_vs_4qat,
        },
        "quant_reversal_at_1e15": reversal_rows,
        "dead_end_2_lowbit_extreme_overtrain": dead_end_2,
        "dead_end_3_kv_cache_blind": kv_results,
        "moe_batch_crossover": moe_batch_sweep,
    }


if __name__ == "__main__":
    results = run_all_benchmarks()
    print(json.dumps(results, indent=2))
