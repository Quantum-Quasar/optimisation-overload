"""Run full analytical & 30-day Monte-Carlo benchmark suite for async-checkpoint-recovery."""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import numpy as np

from analytical_model import (
    ClusterConfig,
    architecture_analytical_metrics,
    ettr_exact,
    ettr_young_daly_approx,
    optimal_hot_spare_fraction,
    optimal_tau_daly,
    optimal_tau_lambert_w,
    optimal_tau_young,
)
from simulator import (
    simulate_elastic_shrink_convergence,
    simulate_training_run,
    simulate_weight_tearing,
)

CLUSTER_SIZES = [1_000, 8_000, 16_000, 32_000, 100_000]
ARCHS = ["sync_pfs", "async_2stage", "inmem_p2p", "elastic_hot_spare"]


def run_all(n_seeds: int = 8) -> Dict:
    t0 = time.perf_counter()
    results: Dict = {
        "analytical_sweep": {},
        "young_daly_vs_exact": {},
        "optimal_spare_sweep": {},
        "mc_30day_sweep": {},
        "weibull_stress_32k_100k": {},
        "dead_ends": {},
    }

    # 1. Analytical Sweep & Optimal Hot-Spare Fraction
    for n_gpu in CLUSTER_SIZES:
        cfg = ClusterConfig(n_gpus=n_gpu)
        rho_star, best_elastic = optimal_hot_spare_fraction(cfg)
        results["optimal_spare_sweep"][str(n_gpu)] = {
            "rho_star": rho_star,
            "spare_gpus": int(round(rho_star * n_gpu)),
            "effective_ettr": best_elastic["effective_ettr"],
            "p_spare_exhausted": best_elastic["p_spare_exhausted"],
        }

        arch_map = {}
        for arch in ARCHS:
            m = architecture_analytical_metrics(
                cfg, arch, hot_spare_frac=rho_star if arch == "elastic_hot_spare" else 0.0
            )
            arch_map[arch] = m
        results["analytical_sweep"][str(n_gpu)] = arch_map

        # Young-Daly vs Exact Renewal-Reward comparison (for Sync PFS)
        lam = cfg.lambda_cluster
        delta = cfg.t_pfs_write_s()
        rec = cfg.t_cold_nccl_restart_s() + cfg.t_pfs_read_s()
        tau_ex = optimal_tau_lambert_w(delta, lam)
        tau_y = optimal_tau_young(delta, lam)
        tau_d = optimal_tau_daly(delta, lam)
        ettr_ex = ettr_exact(tau_ex, delta, rec, lam, nested_recovery_failures=True)
        ettr_yd_approx = ettr_young_daly_approx(tau_d, delta, rec, lam)
        results["young_daly_vs_exact"][str(n_gpu)] = {
            "cluster_mtbf_min": cfg.cluster_mtbf_s / 60.0,
            "delta_sync_s": delta,
            "rec_cold_s": rec,
            "tau_exact_s": tau_ex,
            "tau_young_s": tau_y,
            "tau_daly_s": tau_d,
            "ettr_exact": ettr_ex,
            "ettr_young_daly_approx": ettr_yd_approx,
            "yd_overestimate_abs": ettr_yd_approx - ettr_ex,
        }

    # 2. 30-Day Monte-Carlo Sweep across N_GPU and 4 architectures
    for n_gpu in CLUSTER_SIZES:
        cfg = ClusterConfig(n_gpus=n_gpu)
        rho_star = results["optimal_spare_sweep"][str(n_gpu)]["rho_star"]
        mc_map = {}
        for arch in ARCHS:
            eff_list = []
            raw_list = []
            rec_list = []
            roll_list = []
            strag_list = []
            fault_list = []
            for s in range(n_seeds):
                r = simulate_training_run(
                    cfg,
                    arch,
                    duration_days=30.0,
                    seed=1000 + s * 17 + n_gpu % 97,
                    weibull_beta=1.0,
                    hot_spare_frac=rho_star if arch == "elastic_hot_spare" else 0.0,
                )
                d = r.to_dict()
                eff_list.append(d["effective_ettr"])
                raw_list.append(d["raw_ettr"])
                rec_list.append(d["recovery_frac"])
                roll_list.append(d["rollback_frac"])
                strag_list.append(d["straggler_frac"])
                fault_list.append(d["n_hard_faults"])
            mc_map[arch] = {
                "effective_ettr_mean": float(np.mean(eff_list)),
                "effective_ettr_std": float(np.std(eff_list)),
                "raw_ettr_mean": float(np.mean(raw_list)),
                "recovery_frac_mean": float(np.mean(rec_list)),
                "rollback_frac_mean": float(np.mean(roll_list)),
                "straggler_frac_mean": float(np.mean(strag_list)),
                "hard_faults_30d_mean": float(np.mean(fault_list)),
            }
        results["mc_30day_sweep"][str(n_gpu)] = mc_map

    # 3. Weibull Stress Tests (infant mortality beta=0.7, exponential beta=1.0, wear-out beta=1.3)
    for n_gpu in [16_000, 32_000, 100_000]:
        cfg = ClusterConfig(n_gpus=n_gpu)
        rho_star = results["optimal_spare_sweep"][str(n_gpu)]["rho_star"]
        w_map = {}
        for beta in [0.7, 1.0, 1.3]:
            b_map = {}
            for arch in ["sync_pfs", "async_2stage", "inmem_p2p", "elastic_hot_spare"]:
                effs = [
                    simulate_training_run(
                        cfg,
                        arch,
                        duration_days=30.0,
                        seed=2000 + s * 31,
                        weibull_beta=beta,
                        hot_spare_frac=rho_star if arch == "elastic_hot_spare" else 0.0,
                    ).effective_ettr
                    for s in range(n_seeds)
                ]
                b_map[arch] = float(np.mean(effs))
            w_map[f"beta_{beta:.1f}"] = b_map
        results["weibull_stress_32k_100k"][str(n_gpu)] = w_map

    # 4. Dead-End Stress Tests
    # D1: Every-step PFS checkpointing (backpressure wall) at 16K & 100K GPUs
    d1_map = {}
    for n_gpu in [16_000, 100_000]:
        cfg = ClusterConfig(n_gpus=n_gpu)
        r_ev = simulate_training_run(cfg, "every_step_pfs", duration_days=30.0, seed=42)
        r_opt = simulate_training_run(cfg, "async_2stage", duration_days=30.0, seed=42)
        d1_map[str(n_gpu)] = {
            "every_step_ettr": r_ev.effective_ettr,
            "every_step_backpressure_frac": r_ev.backpressure_stall_s / r_ev.total_wall_s,
            "async_opt_ettr": r_opt.effective_ettr,
            "slowdown_factor": r_opt.effective_ettr / max(1e-9, r_ev.effective_ettr),
        }
    results["dead_ends"]["every_step_pfs_backpressure"] = d1_map

    # D2: In-Memory P2P WITHOUT cold PFS tier (catastrophic reset on correlated rack faults)
    d2_map = {}
    for n_gpu in [16_000, 32_000, 100_000]:
        cfg = ClusterConfig(n_gpus=n_gpu)
        r_nopfs = [
            simulate_training_run(
                cfg,
                "inmem_p2p",
                duration_days=30.0,
                seed=300 + s,
                enable_cold_pfs_tier=False,
            )
            for s in range(n_seeds)
        ]
        r_withpfs = [
            simulate_training_run(
                cfg,
                "inmem_p2p",
                duration_days=30.0,
                seed=300 + s,
                enable_cold_pfs_tier=True,
            )
            for s in range(n_seeds)
        ]
        d2_map[str(n_gpu)] = {
            "no_pfs_ettr_mean": float(np.mean([r.effective_ettr for r in r_nopfs])),
            "no_pfs_catastrophic_resets_mean": float(np.mean([r.n_catastrophic_resets for r in r_nopfs])),
            "with_pfs_ettr_mean": float(np.mean([r.effective_ettr for r in r_withpfs])),
        }
    results["dead_ends"]["inmem_p2p_no_cold_pfs"] = d2_map

    # D3: Naive Async D2H weight tearing without CoW / double-buffering
    results["dead_ends"]["naive_async_weight_tearing"] = simulate_weight_tearing()

    # D4: Zero hot-spare elastic shrinking without LR/batch rescaling
    results["dead_ends"]["elastic_shrink_no_rescale"] = simulate_elastic_shrink_convergence()

    # D5: Elastic with 0% hot spares (falls back to cold restart on every fault) at 32K & 100K
    d5_map = {}
    for n_gpu in [32_000, 100_000]:
        cfg = ClusterConfig(n_gpus=n_gpu)
        rho_star = results["optimal_spare_sweep"][str(n_gpu)]["rho_star"]
        r0 = float(
            np.mean(
                [
                    simulate_training_run(
                        cfg, "elastic_hot_spare", duration_days=30.0, seed=500 + s, hot_spare_frac=0.0
                    ).effective_ettr
                    for s in range(n_seeds)
                ]
            )
        )
        r_star = float(
            np.mean(
                [
                    simulate_training_run(
                        cfg,
                        "elastic_hot_spare",
                        duration_days=30.0,
                        seed=500 + s,
                        hot_spare_frac=rho_star,
                    ).effective_ettr
                    for s in range(n_seeds)
                ]
            )
        )
        d5_map[str(n_gpu)] = {
            "zero_spare_ettr": r0,
            "optimal_spare_ettr": r_star,
            "rho_star": rho_star,
            "gain_abs": r_star - r0,
        }
    results["dead_ends"]["zero_hot_spare_thrashing"] = d5_map

    results["runtime_s"] = round(time.perf_counter() - t0, 3)
    return results


def print_summary(res: Dict) -> None:
    print("=== 30-Day Monte-Carlo Effective Goodput (ETTR, % of cluster-GPU-hours) ===")
    header = f"{'N_GPU':>8} | {'MTBF':>8} | {'Sync PFS':>10} | {'Async 2-Stg':>11} | {'InMem P2P':>10} | {'Elastic+Hot':>11} | {'rho*':>6}"
    print(header)
    print("-" * len(header))
    for n_gpu in CLUSTER_SIZES:
        k = str(n_gpu)
        mtbf_m = res["young_daly_vs_exact"][k]["cluster_mtbf_min"]
        mc = res["mc_30day_sweep"][k]
        rho = res["optimal_spare_sweep"][k]["rho_star"]
        print(
            f"{n_gpu:>8,d} | {mtbf_m:>6.1f}m | "
            f"{100*mc['sync_pfs']['effective_ettr_mean']:>9.2f}% | "
            f"{100*mc['async_2stage']['effective_ettr_mean']:>10.2f}% | "
            f"{100*mc['inmem_p2p']['effective_ettr_mean']:>9.2f}% | "
            f"{100*mc['elastic_hot_spare']['effective_ettr_mean']:>10.2f}% | "
            f"{100*rho:>5.2f}%"
        )

    print("\n=== Young-Daly 1st-Order vs Exact Renewal-Reward (Sync PFS, no stragglers) ===")
    for n_gpu in CLUSTER_SIZES:
        y = res["young_daly_vs_exact"][str(n_gpu)]
        print(
            f"N={n_gpu:>7,d}: tau*_exact={y['tau_exact_s']:6.1f}s (Young={y['tau_young_s']:6.1f}s), "
            f"ETTR_exact={100*y['ettr_exact']:5.2f}% vs YD_approx={100*y['ettr_young_daly_approx']:5.2f}% "
            f"(YD overestimate: +{100*y['yd_overestimate_abs']:.2f} pp)"
        )

    print("\n=== Dead-End Verification Highlights ===")
    d1 = res["dead_ends"]["every_step_pfs_backpressure"]
    print(
        f"Every-step PFS @16K: ETTR={100*d1['16000']['every_step_ettr']:.2f}% "
        f"(backpressure={100*d1['16000']['every_step_backpressure_frac']:.2f}%, "
        f"{d1['16000']['slowdown_factor']:.1f}x worse than optimal Async)"
    )
    d2 = res["dead_ends"]["inmem_p2p_no_cold_pfs"]
    print(
        f"InMem P2P w/o Cold PFS @32K: ETTR={100*d2['32000']['no_pfs_ettr_mean']:.2f}% "
        f"vs {100*d2['32000']['with_pfs_ettr_mean']:.2f}% with PFS "
        f"({d2['32000']['no_pfs_catastrophic_resets_mean']:.1f} catastrophic resets/30d)"
    )
    d3 = res["dead_ends"]["naive_async_weight_tearing"]
    print(
        f"Naive Async D2H Tearing: {d3['naive_corrupted_layers']}/{d3['n_layers']} layers torn "
        f"(max_err={d3['naive_max_abs_err_vs_step_t']:.4f} vs CoW={d3['cow_max_abs_err']:.1e})"
    )
    d4 = res["dead_ends"]["elastic_shrink_no_rescale"]
    print(
        f"Zero-Spare Naive Shrink: loss={d4['loss_naive_shrink']:.4f} vs exact={d4['loss_exact_batch']:.4f} "
        f"({d4['naive_loss_ratio']:.2f}x worse; rescaled={d4['loss_rescaled_shrink']:.4f})"
    )
    print(f"\nTotal benchmark runtime: {res['runtime_s']:.3f}s")


if __name__ == "__main__":
    out = run_all(n_seeds=8)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print_summary(out)
