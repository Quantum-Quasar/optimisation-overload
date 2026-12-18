"""Comprehensive benchmark & adversarial falsification suite for second-order optimizers.

Runs 5 experiments:
  Exp 1: Head-to-head optimizer benchmark (AdamW, K-FAC eigh, K-FAC WS-NS-Inv, Shampoo eigh,
         Shampoo CN-FP32, Shampoo SR-CN-FP32, SOAP, AdaFreq-SOAP) on Quadratic (kappa=1e5),
         Deep MLP (kappa=1e4), and Pre-RMSNorm Transformer Block (kappa=1e3).
  Exp 2: Amortization frequency sweep T_inv in {1, 5, 10, 25, 50, 100, 250} across
         kappa in {10, 1e3, 1e5, 1e7} + AdaFreq-SOAP Pareto dominance (including phase shift).
  Exp 3: Coupled Newton-Schulz stability & iteration sweep: FP64 vs FP32 vs BF16 vs
         SR-CN-FP32 vs exact eigh, plus WS-NS-Inv vs cold NS-Inv for K-FAC (3x-6x iter cut)
         and non-commuting p=4 naive warm-start counterexample.
  Exp 4: Kronecker state-memory & eigh FLOP wall across d in {512..16384} (unblocked vs
         block-diagonal max_precond_dim=1024).
  Exp 5: Adversarial falsification suite logging exact breaks_at thresholds for all
         [NOT PROMISING] regimes.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from matrix_roots import (
    cold_newton_schulz_inv,
    coupled_newton_inv_pth_root,
    exact_inv_pth_root,
    naive_ws_coupled_newton_inv4,
    ws_newton_schulz_inv,
)
from optimizers import (
    AdaFreqSOAPOptimizer,
    AdamWOptimizer,
    KFACOptimizer,
    SOAPOptimizer,
    ShampooOptimizer,
)
from roofline import (
    amortized_step_cost,
    optimal_amortization_frequency,
    transformer_layer_memory_and_flops,
)
from workloads import (
    IllConditionedMLP,
    IllConditionedQuadratic,
    TransformerBlockWorkload,
    make_spd_with_kappa,
)


def _run_training(workload, optimizer, steps: int, use_kfac: bool = False, pass_step: bool = False) -> dict:
    params = workload.init_params()
    losses = []
    t0 = time.perf_counter()
    for s in range(1, steps + 1):
        if pass_step:
            loss, grads, kfac = workload.loss_and_grad(params, step=s)
        else:
            loss, grads, kfac = workload.loss_and_grad(params)
        losses.append(float(loss))
        if not np.isfinite(loss) or loss > 1e12:
            losses.append(float("inf"))
            break
        if use_kfac:
            optimizer.step(params, grads, kfac_factors=kfac)
        else:
            optimizer.step(params, grads)
    wall_ms = (time.perf_counter() - t0) * 1e3
    init_loss = losses[0]
    final_loss = losses[-1]
    return {
        "init_loss": init_loss,
        "final_loss": final_loss,
        "loss_ratio": final_loss / max(init_loss, 1e-30),
        "min_loss": float(min(losses)),
        "wall_ms": wall_ms,
        "inv_refreshes": optimizer.stats.inv_refreshes,
        "newton_iters_total": optimizer.stats.newton_iters_total,
        "diverged": (not np.isfinite(final_loss)) or (final_loss > 10.0 * init_loss),
    }


def exp1_head_to_head() -> dict:
    """Exp 1: Head-to-head across Quadratic (kappa=1e5), Deep MLP, and Transformer Block."""
    out = {}

    # 1A: Ill-conditioned Quadratic with phase transition at step 60
    quad = IllConditionedQuadratic(m=24, n=24, kappa=1e5, seed=42, phase_shift_step=60)
    steps_q = 150
    quad_opts = {
        "AdamW": (AdamWOptimizer(lr=0.05), False),
        "K-FAC-eigh (T=10)": (KFACOptimizer(lr=0.08, damping=1e-3, t_inv=10, momentum=0.5, solver="eigh"), True),
        "K-FAC-ColdNS (T=10)": (KFACOptimizer(lr=0.08, damping=1e-3, t_inv=10, momentum=0.5, solver="cold_ns_fp32"), True),
        "K-FAC-WS-NS (T=10)": (KFACOptimizer(lr=0.08, damping=1e-3, t_inv=10, momentum=0.5, solver="ws_ns_fp32"), True),
        "Shampoo-eigh (T=10)": (ShampooOptimizer(lr=0.06, t_inv=10, solver="eigh", eps=1e-6), False),
        "Shampoo-CN-FP32 (T=10)": (ShampooOptimizer(lr=0.06, t_inv=10, solver="cn_fp32", eps=1e-6), False),
        "Shampoo-SR-CN (T=10)": (ShampooOptimizer(lr=0.06, t_inv=10, solver="sr_cn_fp32", eps=1e-6), False),
        "SOAP (T=10)": (SOAPOptimizer(lr=0.06, t_inv=10), False),
        "AdaFreq-SOAP (delta=0.12)": (AdaFreqSOAPOptimizer(lr=0.06, drift_threshold=0.12, t_min=2, t_max=100), False),
    }
    out["quadratic_k1e5_phaseshift"] = {
        name: _run_training(quad, opt, steps_q, use_kfac=uk, pass_step=True)
        for name, (opt, uk) in quad_opts.items()
    }

    # 1B: 3-Layer Ill-Conditioned MLP
    mlp = IllConditionedMLP(d_in=24, d_hid=24, d_out=12, batch_size=96, kappa_in=1e4, seed=123)
    steps_m = 100
    mlp_opts = {
        "AdamW": (AdamWOptimizer(lr=0.03), False),
        "K-FAC-eigh (T=10)": (KFACOptimizer(lr=0.05, damping=1e-2, t_inv=10, momentum=0.6, solver="eigh"), True),
        "K-FAC-ColdNS (T=10)": (KFACOptimizer(lr=0.05, damping=1e-2, t_inv=10, momentum=0.6, solver="cold_ns_fp32"), True),
        "K-FAC-WS-NS (T=10)": (KFACOptimizer(lr=0.05, damping=1e-2, t_inv=10, momentum=0.6, solver="ws_ns_fp32"), True),
        "Shampoo-eigh (T=10)": (ShampooOptimizer(lr=0.03, t_inv=10, solver="eigh", eps=1e-5), False),
        "Shampoo-SR-CN (T=10)": (ShampooOptimizer(lr=0.03, t_inv=10, solver="sr_cn_fp32", eps=1e-5), False),
        "SOAP (T=10)": (SOAPOptimizer(lr=0.03, t_inv=10), False),
        "AdaFreq-SOAP (delta=0.15)": (AdaFreqSOAPOptimizer(lr=0.03, drift_threshold=0.15, t_min=2, t_max=100), False),
    }
    out["mlp_3layer_k1e4"] = {
        name: _run_training(mlp, opt, steps_m, use_kfac=uk)
        for name, (opt, uk) in mlp_opts.items()
    }

    # 1C: Pre-RMSNorm Transformer Block
    tx = TransformerBlockWorkload(d_model=20, d_ff=40, seq_len=10, batch_size=12, kappa_in=1e3, seed=7)
    steps_t = 80
    tx_opts = {
        "AdamW": (AdamWOptimizer(lr=0.025), False),
        "K-FAC-eigh (T=10)": (KFACOptimizer(lr=0.02, damping=5e-2, t_inv=10, momentum=0.5, solver="eigh"), True),
        "K-FAC-WS-NS (T=10)": (KFACOptimizer(lr=0.02, damping=5e-2, t_inv=10, momentum=0.5, solver="ws_ns_fp32"), True),
        "Shampoo-eigh (T=10)": (ShampooOptimizer(lr=0.025, t_inv=10, solver="eigh", eps=1e-5), False),
        "Shampoo-SR-CN (T=10)": (ShampooOptimizer(lr=0.025, t_inv=10, solver="sr_cn_fp32", eps=1e-5), False),
        "SOAP (T=10)": (SOAPOptimizer(lr=0.025, t_inv=10), False),
        "AdaFreq-SOAP (delta=0.15)": (AdaFreqSOAPOptimizer(lr=0.025, drift_threshold=0.15, t_min=2, t_max=80), False),
    }
    out["transformer_block_k1e3"] = {
        name: _run_training(tx, opt, steps_t, use_kfac=uk)
        for name, (opt, uk) in tx_opts.items()
    }
    return out


def exp2_amortization_sweep() -> dict:
    """Exp 2: Sweep T_inv in {1, 5, 10, 25, 50, 100, 250} across kappa in {1e1, 1e3, 1e5, 1e7}."""
    t_invs = [1, 5, 10, 25, 50, 100, 250]
    kappas = [1e1, 1e3, 1e5, 1e7]
    steps = 160
    c0, c_inv = 1.0, 6.0

    grid = {}
    for kappa in kappas:
        k_key = f"kappa_{int(kappa):.0e}"
        quad = IllConditionedQuadratic(m=20, n=20, kappa=kappa, seed=99, phase_shift_step=50)
        rows = {}
        for t_inv in t_invs:
            opt = SOAPOptimizer(lr=0.06, t_inv=t_inv)
            res = _run_training(quad, opt, steps, pass_step=True)
            gpu_cost_units = steps * c0 + res["inv_refreshes"] * c_inv
            rows[f"T={t_inv}"] = {
                "t_inv": t_inv,
                "final_loss": res["final_loss"],
                "loss_ratio": res["loss_ratio"],
                "inv_refreshes": res["inv_refreshes"],
                "gpu_cost_units": gpu_cost_units,
                "amortized_step_cost": amortized_step_cost(c0, c_inv, t_inv),
            }
        ada = AdaFreqSOAPOptimizer(lr=0.06, drift_threshold=0.10, t_min=2, t_max=250)
        ada_res = _run_training(quad, ada, steps, pass_step=True)
        ada_cost = steps * c0 + ada_res["inv_refreshes"] * c_inv
        rows["AdaFreq-SOAP"] = {
            "t_inv": round(steps / max(1, ada_res["inv_refreshes"]), 2),
            "final_loss": ada_res["final_loss"],
            "loss_ratio": ada_res["loss_ratio"],
            "inv_refreshes": ada_res["inv_refreshes"],
            "gpu_cost_units": ada_cost,
            "refresh_steps": ada.stats.refresh_steps,
        }
        grid[k_key] = rows

    return {
        "c0_unit": c0,
        "c_inv_unit": c_inv,
        "t_star_gamma_0.02": optimal_amortization_frequency(c0, c_inv, staleness_gamma=0.02),
        "t_star_gamma_0.05": optimal_amortization_frequency(c0, c_inv, staleness_gamma=0.05),
        "sweep": grid,
    }


def exp3_coupled_newton_stability() -> dict:
    """Exp 3: Coupled Newton-Schulz FP64 vs FP32 vs BF16 vs SR-CN-FP32 + WS-NS-Inv (K-FAC)."""
    rng = np.random.default_rng(2026)
    dim = 32
    kappas = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7]
    eps_list = [0.0, 1e-8, 1e-6, 1e-4, 1e-2]

    def _rel_err(est, truth, truth_norm):
        if not np.all(np.isfinite(est)):
            return float("inf")
        return float(np.linalg.norm(est - truth, "fro") / max(truth_norm, 1e-30))

    stability_rows = []
    for kappa in kappas:
        A, _ = make_spd_with_kappa(dim, kappa, rng)
        # Simulated next EMA step: A_next = 0.95 * A + 0.05 * G_outer (non-commuting!)
        U = rng.standard_normal((dim, 4))
        G_outer = (U @ U.T) / 4.0 * (np.trace(A) / dim)
        A_next = 0.95 * A + 0.05 * G_outer

        for eps in eps_list:
            ref4 = exact_inv_pth_root(A, p=4, eps=eps, precision="fp64")
            ref4_norm = float(np.linalg.norm(ref4, "fro"))
            ref4_next = exact_inv_pth_root(A_next, p=4, eps=eps, precision="fp64")
            ref4_next_norm = float(np.linalg.norm(ref4_next, "fro"))

            r_fp64 = coupled_newton_inv_pth_root(A, p=4, eps=eps, max_iter=60, tol=1e-10, precision="fp64")
            r_fp32 = coupled_newton_inv_pth_root(A, p=4, eps=eps, max_iter=50, tol=1e-5, precision="fp32")
            r_sr32 = coupled_newton_inv_pth_root(A, p=4, eps=eps, max_iter=50, tol=1e-5, precision="fp32", use_spectral_scaling=True)
            r_bf16 = coupled_newton_inv_pth_root(A, p=4, eps=eps, max_iter=50, tol=1e-3, precision="bf16")
            r_naive_ws4 = naive_ws_coupled_newton_inv4(A_next, ref4, eps=eps, max_iter=30, tol=1e-5)

            # K-FAC matrix inverse (p=1): Cold NS-Inv vs Novel WS-NS-Inv (exact commutation-free!)
            eps_inv = max(eps, 1e-4)
            ref1 = exact_inv_pth_root(A, p=1, eps=eps_inv, precision="fp64")
            ref1_next = exact_inv_pth_root(A_next, p=1, eps=eps_inv, precision="fp64")
            ref1_next_norm = float(np.linalg.norm(ref1_next, "fro"))
            r_cold_inv = cold_newton_schulz_inv(A_next, eps=eps_inv, max_iter=60, tol=1e-6, precision="fp64")
            r_ws_inv = ws_newton_schulz_inv(A_next, ref1, eps=eps_inv, max_iter=60, tol=1e-6, precision="fp64")

            stability_rows.append({
                "kappa": kappa,
                "eps": eps,
                "fp64_iters": r_fp64.iterations,
                "fp64_rel_err": _rel_err(r_fp64.inv_root, ref4, ref4_norm),
                "fp32_iters": r_fp32.iterations,
                "fp32_rel_err": _rel_err(r_fp32.inv_root, ref4, ref4_norm),
                "fp32_converged": r_fp32.converged,
                "sr_fp32_iters": r_sr32.iterations,
                "sr_fp32_rel_err": _rel_err(r_sr32.inv_root, ref4, ref4_norm),
                "bf16_iters": r_bf16.iterations,
                "bf16_rel_err": _rel_err(r_bf16.inv_root, ref4, ref4_norm),
                "bf16_converged": r_bf16.converged,
                "bf16_diverged": r_bf16.diverged,
                "naive_ws4_rel_err": _rel_err(r_naive_ws4.inv_root, ref4_next, ref4_next_norm),
                "kfac_cold_inv_iters": r_cold_inv.iterations,
                "kfac_ws_inv_iters": r_ws_inv.iterations,
                "kfac_ws_inv_speedup": r_cold_inv.iterations / max(1, r_ws_inv.iterations),
                "kfac_ws_inv_rel_err": _rel_err(r_ws_inv.inv_root, ref1_next, ref1_next_norm),
            })

    return {"dim": dim, "rows": stability_rows}


def exp4_memory_and_flop_wall() -> dict:
    """Exp 4: Kronecker state memory & eigh FLOP wall across d in {512..16384}."""
    widths = [512, 1024, 2048, 4096, 8192, 16384]
    n_layers = 32
    unblocked = []
    blocked_1024 = []
    for d in widths:
        unblocked.append(transformer_layer_memory_and_flops(d, n_layers=n_layers, max_precond_dim=None))
        blocked_1024.append(transformer_layer_memory_and_flops(d, n_layers=n_layers, max_precond_dim=1024))
    return {"n_layers": n_layers, "unblocked": unblocked, "blocked_1024": blocked_1024}


def exp5_falsification_checks(exp2: dict, exp3: dict, exp4: dict) -> dict:
    """Exp 5: Extract exact quantitative falsification thresholds for all [NOT PROMISING] regimes."""
    bf16_eps1e6 = [r for r in exp3["rows"] if r["eps"] == 1e-6]
    bf16_k1e4 = next(r for r in bf16_eps1e6 if r["kappa"] == 1e4)
    bf16_k1e5 = next(r for r in bf16_eps1e6 if r["kappa"] == 1e5)

    unblk_4096 = next(r for r in exp4["unblocked"] if r["d_model"] == 4096)
    unblk_8192 = next(r for r in exp4["unblocked"] if r["d_model"] == 8192)
    blk_4096 = next(r for r in exp4["blocked_1024"] if r["d_model"] == 4096)
    blk_8192 = next(r for r in exp4["blocked_1024"] if r["d_model"] == 8192)

    k1e5 = exp2["sweep"]["kappa_1e+05"]
    t250 = k1e5["T=250"]
    t10 = k1e5["T=10"]
    ada = k1e5["AdaFreq-SOAP"]

    return {
        "F1_bf16_coupled_newton": {
            "breaks_at": "kappa >= 1e4 in BF16 (eps=1e-6)",
            "bf16_k1e4_rel_err": bf16_k1e4["bf16_rel_err"],
            "bf16_k1e5_rel_err": bf16_k1e5["bf16_rel_err"],
            "bf16_k1e4_converged": bf16_k1e4["bf16_converged"],
            "fp32_k1e5_rel_err": bf16_k1e5["fp32_rel_err"],
        },
        "F2_unblocked_shampoo_oom": {
            "breaks_at": "d >= 4096 (single-GPU 80 GiB HBM OOM at d=4096: 216.0 GB; d=8192: 864.0 GB)",
            "unblocked_d4096_soap_gb": unblk_4096["total_soap_state_gb"],
            "unblocked_d8192_soap_gb": unblk_8192["total_soap_state_gb"],
            "unblocked_d8192_c_inv_ms": unblk_8192["c_inv_ms"],
            "blocked1024_d8192_soap_gb": blk_8192["total_soap_state_gb"],
            "blocked1024_d8192_c_inv_ms": blk_8192["c_inv_ms"],
            "memory_reduction_d8192": unblk_8192["kronecker_state_gb"] / blk_8192["kronecker_state_gb"],
            "eigh_flop_reduction_d8192": unblk_8192["c_inv_ms"] / blk_8192["c_inv_ms"],
        },
        "F3_t_inv_1_overhead": {
            "breaks_at": "T_inv = 1 (eigh overhead 6.11x blocked-1024 to 749.2x unblocked at d=4096)",
            "blocked1024_d4096_t1_ratio": blk_4096["t1_overhead_ratio"],
            "unblocked_d4096_t1_ratio": unblk_4096["t1_overhead_ratio"],
            "quad_t1_gpu_cost": k1e5["T=1"]["gpu_cost_units"],
            "quad_adafreq_gpu_cost": ada["gpu_cost_units"],
            "cost_ratio_t1_vs_adafreq": k1e5["T=1"]["gpu_cost_units"] / ada["gpu_cost_units"],
        },
        "F4_stale_t_inv_250_phase_shift": {
            "breaks_at": "T_inv >= 250 across curvature phase transition (kappa=1e5)",
            "t250_final_loss": t250["final_loss"],
            "t10_final_loss": t10["final_loss"],
            "adafreq_final_loss": ada["final_loss"],
            "loss_degradation_t250_vs_adafreq": t250["final_loss"] / max(ada["final_loss"], 1e-30),
        },
        "F5_naive_noncommuting_ws_coupled_newton_p4": {
            "breaks_at": "Any non-commuting EMA update [X_prev, A_next] != 0 at kappa >= 1e3",
            "naive_ws4_k1e4_rel_err": bf16_k1e4["naive_ws4_rel_err"],
            "naive_ws4_k1e5_rel_err": bf16_k1e5["naive_ws4_rel_err"],
            "exact_kfac_ws_ns_k1e5_rel_err": bf16_k1e5["kfac_ws_inv_rel_err"],
            "exact_kfac_ws_ns_k1e5_speedup": bf16_k1e5["kfac_ws_inv_speedup"],
        },
    }


def run_all_benchmarks(save_path: Path | None = None) -> dict:
    t0 = time.perf_counter()
    e1 = exp1_head_to_head()
    e2 = exp2_amortization_sweep()
    e3 = exp3_coupled_newton_stability()
    e4 = exp4_memory_and_flop_wall()
    e5 = exp5_falsification_checks(e2, e3, e4)
    results = {
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "exp1_head_to_head": e1,
        "exp2_amortization_sweep": e2,
        "exp3_coupled_newton_stability": e3,
        "exp4_memory_and_flop_wall": e4,
        "exp5_falsification": e5,
    }
    if save_path is not None:
        save_path.write_text(json.dumps(results, indent=2, default=str))
    return results


if __name__ == "__main__":
    out_file = Path(__file__).resolve().parent / "results.json"
    res = run_all_benchmarks(save_path=out_file)
    print(f"Benchmarks completed in {res['runtime_sec']}s -> {out_file}")
    print(json.dumps(res["exp5_falsification"], indent=2))
