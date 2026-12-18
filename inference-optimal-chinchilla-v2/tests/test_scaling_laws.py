"""
Comprehensive unit, mathematical-parity, KKT-exactness, and falsification tests
for `inference-optimal-chinchilla-v2`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from benchmarks import run_all_benchmarks
from scaling_model import HardwareEconomics, ScalingParams
from solvers import (
    chinchilla_baseline_config,
    find_demand_crossover_4bit_vs_8bit_chinchilla,
    min_feasible_n_eff,
    min_loss_for_n_eff,
    pareto_regime_router,
    quant_aware_lifeopt_scale,
)


def test_quant_penalty_monotonicity_and_4x_bitwidth_scaling():
    s = ScalingParams()
    n_eff = 10e9
    p_r20 = s.quant_penalty(n_eff, 20.0 * n_eff, bitwidth=4, mode="PTQ")
    p_r200 = s.quant_penalty(n_eff, 200.0 * n_eff, bitwidth=4, mode="PTQ")
    p_r1000 = s.quant_penalty(n_eff, 1000.0 * n_eff, bitwidth=4, mode="PTQ")
    assert 0.0 < p_r20 < p_r200 < p_r1000

    # Exact 4x reduction per additional bit (2^(2*(b+1)) = 4 * 2^(2*b))
    for b in (2, 3, 4, 6):
        p_b = s.quant_penalty(n_eff, 200.0 * n_eff, bitwidth=b, mode="PTQ")
        p_b1 = s.quant_penalty(n_eff, 200.0 * n_eff, bitwidth=b + 1, mode="PTQ")
        assert math.isclose(p_b / p_b1, 4.0, rel_tol=1e-12)

    # 16x reduction from 2-bit to 4-bit
    p_2 = s.quant_penalty(n_eff, 500.0 * n_eff, bitwidth=2, mode="PTQ")
    p_4 = s.quant_penalty(n_eff, 500.0 * n_eff, bitwidth=4, mode="PTQ")
    assert math.isclose(p_2 / p_4, 16.0, rel_tol=1e-12)


def test_kkt_optimality_and_iso_loss_exactness():
    s = ScalingParams()
    e = HardwareEconomics(decode_batch_size=32, context_length=4096)
    l_target = 1.95

    for i_inf in (1e12, 1e13, 1e14, 1e15):
        for b in (4, 6, 8, 16):
            for rho in (1.0, 0.25):
                cfg = quant_aware_lifeopt_scale(
                    l_target=l_target, i_inf=i_inf, bitwidth=b, rho=rho, mode="PTQ", scaling=s, econ=e
                )
                assert cfg.feasible
                assert abs(cfg.loss - l_target) < 1e-10
                assert cfg.kkt_residual < 1e-7

                # Perturbation check: moving N_eff +/- 1% along iso-loss curve strictly increases cost
                for mult in (0.99, 1.01):
                    ne_pert = cfg.n_eff * mult
                    if ne_pert <= cfg.n_min_feasible * 1.0001:
                        continue
                    l_min, _ = min_loss_for_n_eff(ne_pert, b, "PTQ", s)
                    if l_min >= l_target:
                        continue
                    from solvers import solve_d_for_iso_loss

                    d_pert = solve_d_for_iso_loss(ne_pert, l_target, b, "PTQ", s)
                    n_act_pert = s.n_act_from_n_eff(ne_pert, rho)
                    bd = e.lifetime_cost_breakdown(n_act_pert, d_pert, i_inf, b, rho, "PTQ", s)
                    assert bd["total_cost"] >= cfg.total_cost * (1.0 - 1e-12)


def test_chinchilla_recovery_at_zero_inference_demand():
    s = ScalingParams()
    e = HardwareEconomics()
    # At I_inf = 0 and b = 16 (unquantized), QuantAware-LifeOpt-Scale recovers classical Chinchilla (~20 D/N)
    cfg = quant_aware_lifeopt_scale(l_target=1.95, i_inf=0.0, bitwidth=16, rho=1.0, scaling=s, econ=e)
    assert cfg.kkt_residual < 1e-12
    # Exact Chinchilla Approach-3 KKT balance: alpha * A * N^(-alpha) == beta * B * D^(-beta)
    lhs = s.alpha * s.A * (cfg.n_act ** (-s.alpha))
    rhs = s.beta * s.B * (cfg.d_tokens ** (-s.beta))
    assert math.isclose(lhs, rhs, rel_tol=1e-11)


def test_dead_end_1_chinchilla_wastes_3x_to_8x_on_prod_serving():
    res = run_all_benchmarks()
    row_1e14 = [r for r in res["demand_sweep"] if r["log10_I_inf"] == 14][0]
    row_1e15 = [r for r in res["demand_sweep"] if r["log10_I_inf"] == 15][0]

    # At 1e14 tokens: Chinchilla 8-bit wastes >6x vs best dense and >8x vs best MoE (both USD and kWh)
    assert row_1e14["waste_chin8_vs_best_dense_x"] > 6.0
    assert row_1e14["waste_chin8_vs_best_full_x"] > 8.0
    assert row_1e14["waste_chin8_vs_best_full_kwh_x"] > 8.0

    # At 1e15 tokens: Chinchilla 8-bit wastes >9x vs best dense and >10x vs best MoE
    assert row_1e15["waste_chin8_vs_best_dense_x"] > 9.0
    assert row_1e15["waste_chin8_vs_best_full_x"] > 10.0


def test_quantization_reversal_flips_optimal_n_upward():
    res = run_all_benchmarks()
    by_b = {r["bitwidth"]: r for r in res["quant_reversal_at_1e15"]}

    # Lower PTQ bitwidth strictly increases optimal N* due to rising quantization-overtraining floor
    assert by_b[16]["N_opt_B"] < by_b[8]["N_opt_B"] < by_b[6]["N_opt_B"] < by_b[4]["N_opt_B"]
    assert by_b[4]["N_opt_B"] < by_b[3]["N_opt_B"] < by_b[2]["N_opt_B"]
    # 4-bit PTQ forces N* > 7x larger than 8-bit PTQ at I_inf = 1e15
    assert by_b[4]["N_opt_B"] / by_b[8]["N_opt_B"] > 7.0


def test_dead_end_2_extreme_overtrain_lowbit_ptq_loses_to_iso_byte_4bit():
    res = run_all_benchmarks()
    de2 = res["dead_end_2_lowbit_extreme_overtrain"]

    # At identical 4 GB weight budget, 4-bit (8B, D/N=300) strictly beats 2-bit (16B, D/N=1200) and 3-bit (10.67B, D/N=1200)
    assert de2["iso_byte_4bit_total_loss_nats"] + 2.0 < de2["2bit_total_loss_nats"]
    assert de2["iso_byte_4bit_total_loss_nats"] + 0.4 < de2["3bit_total_loss_nats"]
    assert de2["2bit_quant_penalty_nats"] > 2.0
    assert de2["3bit_quant_penalty_nats"] > 0.5
    # At iso-loss L=1.95, I=1e14, 2-bit PTQ costs >8x and 3-bit PTQ costs >2.4x more than 4-bit PTQ
    assert de2["iso_loss_1e14_2bit_over_4bit_cost_x"] > 8.0
    assert de2["iso_loss_1e14_3bit_over_4bit_cost_x"] > 2.4


def test_dead_end_3_kv_cache_blind_sizing_oversizes_and_wastes_cost():
    res = run_all_benchmarks()
    by_ctx = {r["context_length"]: r for r in res["dead_end_3_kv_cache_blind"]}

    # At 128K context (b=8, I=1e13), KV-blind oversizes N* by >1.7x, underestimates cost by >12x,
    # and wastes >25% excess lifetime dollars
    r128 = by_ctx[131072]
    assert r128["blind_oversize_N_x"] > 1.70
    assert r128["blind_cost_underestimation_x"] > 12.0
    assert r128["blind_excess_cost_pct"] > 25.0
    assert r128["aware_kv_share_pct"] > 80.0


def test_crossover_4bit_overtrain_vs_8bit_chinchilla_and_pareto_router():
    s = ScalingParams()
    e = HardwareEconomics(decode_batch_size=32, context_length=4096)
    i_cross = find_demand_crossover_4bit_vs_8bit_chinchilla(1.95, mode_4bit="PTQ", scaling=s, econ=e)
    assert 1e11 < i_cross < 1e12

    # Below crossover: 8-bit Chinchilla beats 4-bit PTQ LifeOpt; above crossover: 4-bit PTQ wins
    c4_lo = quant_aware_lifeopt_scale(1.95, i_cross * 0.5, bitwidth=4, mode="PTQ", scaling=s, econ=e)
    c8_lo = chinchilla_baseline_config(1.95, i_cross * 0.5, bitwidth=8, fixed_dn_ratio=20.0, scaling=s, econ=e)
    assert c4_lo.total_cost > c8_lo.total_cost

    c4_hi = quant_aware_lifeopt_scale(1.95, i_cross * 2.0, bitwidth=4, mode="PTQ", scaling=s, econ=e)
    c8_hi = chinchilla_baseline_config(1.95, i_cross * 2.0, bitwidth=8, fixed_dn_ratio=20.0, scaling=s, econ=e)
    assert c4_hi.total_cost < c8_hi.total_cost

    # Pareto-Regime-Router respects HBM GPU limit
    router = pareto_regime_router(1.95, 1e14, max_gpus_hbm=1, scaling=s, econ=e)
    assert router.best.min_gpus_hbm <= 1
    assert all(c.min_gpus_hbm <= 1 for c in router.hbm_feasible_candidates)


def test_moe_mid_batch_coupon_collector_trough():
    res = run_all_benchmarks()
    by_b = {r["decode_batch_size"]: r for r in res["moe_batch_crossover"]}
    # MoE wins at B=1 and B=64/256, but suffers coupon-collector trough (>1.0x dense) at B=16
    assert by_b[1]["best_moe_over_dense_ratio"] < 0.35
    assert by_b[16]["best_moe_over_dense_ratio"] > 1.00
    assert by_b[64]["best_moe_over_dense_ratio"] < 0.70
    assert by_b[256]["best_moe_over_dense_ratio"] < 0.50


def test_energy_and_flops_unit_consistency():
    s = ScalingParams()
    e = HardwareEconomics()
    c_usd = quant_aware_lifeopt_scale(1.95, 1e14, bitwidth=6, mode="QAT", scaling=s, econ=e, unit="usd")
    c_kwh = quant_aware_lifeopt_scale(1.95, 1e14, bitwidth=6, mode="QAT", scaling=s, econ=e, unit="kwh")
    c_flp = quant_aware_lifeopt_scale(1.95, 1e14, bitwidth=6, mode="QAT", scaling=s, econ=e, unit="flops")
    # Since USD, kWh, and compute-equivalent FLOPs are positive scalar multiples of GPU-seconds,
    # the optimal (N*, D*) MUST be identical across all three units!
    assert math.isclose(c_usd.n_act, c_kwh.n_act, rel_tol=1e-10)
    assert math.isclose(c_usd.n_act, c_flp.n_act, rel_tol=1e-10)
    assert math.isclose(c_usd.d_tokens, c_kwh.d_tokens, rel_tol=1e-10)
    assert math.isclose(c_usd.d_tokens, c_flp.d_tokens, rel_tol=1e-10)
