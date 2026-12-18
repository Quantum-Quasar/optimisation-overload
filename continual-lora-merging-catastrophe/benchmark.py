"""
Benchmark runner for Online Continual LoRA / MoE Adapter Merging.

Sweeps K in {2, 4, 8, 16, 32, 64} sequential tasks across all methods,
runs dedicated dead-end falsification experiments (linear 1/K dilution,
unscaled sum spectral blowup + base destruction, DARE p >= 0.9 low-rank
signal collapse, and single-matrix orthogonal saturation past K*r > d),
and prints structured summaries.
"""

from __future__ import annotations

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from merging_algorithms import (
    EvalMetrics,
    OrthoMoELoRAMerger,
    dare_sparsify,
    eval_accuracy,
    evaluate_method_trajectory,
    generate_continual_benchmark,
    unscaled_sum_merge,
)


def run_k_sweep(
    K_values: List[int] = [2, 4, 8, 16, 32, 64],
    methods: List[str] = [
        "linear_avg",
        "unscaled_sum",
        "ties",
        "dare_p50",
        "dare_p90",
        "ortho_single",
        "ortho_moe",
    ],
    seed: int = 42,
) -> Dict[int, Dict[str, EvalMetrics]]:
    """Run fast O(K_max) continual merging sweep across K in {2, 4, 8, 16, 32, 64}."""
    suite = generate_continual_benchmark(K=max(K_values), d=128, rank=8, seed=seed)
    results: Dict[int, Dict[str, EvalMetrics]] = {K: {} for K in K_values}
    for m in methods:
        traj = evaluate_method_trajectory(
            suite, method=m, horizons=K_values, gamma=0.75, tau_retain=0.75, seed=seed
        )
        for K in K_values:
            results[K][m] = traj[K]
    return results


def run_dare_rank8_collapse_audit(seed: int = 42) -> List[Dict[str, float]]:
    """
    Dead-end 3 audit: DARE drop rate sweep p in {0.0, 0.5, 0.8, 0.9, 0.95}
    on rank-r=8 LoRA adapters (d=128) and rank-1 signal preservation.
    Measures variance-to-signal ratio p/(1-p), effective rank blowup,
    top-8 singular subspace energy retention, and rank-1 cosine fidelity.
    """
    suite = generate_continual_benchmark(K=8, d=128, rank=8, seed=seed)
    task = suite.tasks[0]
    dw = task.delta_w
    dw_norm_sq = float(np.linalg.norm(dw, "fro") ** 2)
    U_ref, s_ref, Vt_ref = np.linalg.svd(dw, full_matrices=False)
    U_r, Vt_r = U_ref[:, :8], Vt_ref[:8, :]
    # Pure rank-1 component u1 * s1 * v1^T
    dw_rank1 = np.outer(U_ref[:, 0] * s_ref[0], Vt_ref[0, :])
    r1_norm = float(np.linalg.norm(dw_rank1, "fro"))

    rows = []
    for p in [0.0, 0.5, 0.8, 0.9, 0.95]:
        rng = np.random.default_rng(seed + int(p * 1000))
        n_trials = 25
        rel_errs = []
        eff_ranks = []
        subspace_snrs = []
        r1_cos_vals = []
        for _ in range(n_trials):
            dw_d = dare_sparsify(dw, p, rng)
            err_sq = float(np.linalg.norm(dw_d - dw, "fro") ** 2)
            rel_errs.append(err_sq / dw_norm_sq)

            s = np.linalg.svd(dw_d, compute_uv=False)
            s_sq = s ** 2
            s_prob = s_sq / max(float(np.sum(s_sq)), 1e-12)
            ent = -float(np.sum(s_prob * np.log(np.maximum(s_prob, 1e-15))))
            eff_ranks.append(float(np.exp(ent)))

            proj_energy = float(np.linalg.norm(U_r.T @ dw_d @ Vt_r.T, "fro") ** 2)
            tot_energy = max(float(np.linalg.norm(dw_d, "fro") ** 2), 1e-12)
            subspace_snrs.append(proj_energy / tot_energy)

            # Rank-1 adapter DARE cosine similarity
            r1_d = dare_sparsify(dw_rank1, p, rng)
            r1_d_norm = max(float(np.linalg.norm(r1_d, "fro")), 1e-12)
            r1_cos_vals.append(float(np.sum(dw_rank1 * r1_d) / (r1_norm * r1_d_norm)))

        theo_var_ratio = p / (1.0 - p) if p < 1.0 else float("inf")
        rows.append(
            {
                "drop_rate": p,
                "theo_var_ratio": theo_var_ratio,
                "emp_mse_ratio": float(np.mean(rel_errs)),
                "eff_rank": float(np.mean(eff_ranks)),
                "subspace_energy_frac": float(np.mean(subspace_snrs)),
                "rank1_cosine": float(np.mean(r1_cos_vals)),
            }
        )
    return rows


def run_unscaled_sum_base_destruction_audit(seed: int = 42) -> List[Dict[str, float]]:
    """
    Dead-end 2 audit: When continual adapters perturb a shared base feature
    direction (e.g. unregularized LoRA fine-tuning on natural language tokens
    sharing the base embedding space), unscaled sum sum_{t=1}^K Delta W_t
    blows up spectral norm linearly/sublinearly and destroys base pretraining
    accuracy, whereas OrthoMoE-LoRA with base-subspace protection preserves
    100.0% base accuracy with <1e-14 FP64 drift.
    """
    suite = generate_continual_benchmark(K=64, d=128, rank=8, seed=seed)
    rng = np.random.default_rng(seed + 777)
    U_base = suite.base_task.subspace_basis
    W0 = suite.W0

    # Shared realistic domain-shift direction onto base readout subspace (e.g.,
    # instruction-tuning style shift shared across continual tasks).
    shift_out = (W0 @ U_base) @ rng.standard_normal((suite.rank, suite.rank))
    shift_out = shift_out / np.linalg.norm(shift_out, "fro")

    bleed_deltas = []
    for t in suite.tasks:
        dw = t.delta_w.copy()
        # Each adapter has a small 8% aligned drift + 10% random perturbation on U_base
        rand_part = (W0 @ U_base) @ rng.standard_normal((suite.rank, suite.rank))
        rand_part = rand_part / np.linalg.norm(rand_part, "fro")
        dw_norm = float(np.linalg.norm(dw, "fro"))
        bleed = (0.08 * shift_out + 0.10 * rand_part) @ U_base.T * dw_norm
        bleed_deltas.append(dw + bleed)

    rows = []
    for K in [2, 4, 8, 16, 32, 64]:
        dw_sum = unscaled_sum_merge(bleed_deltas[:K])
        acc_sum_base = eval_accuracy(
            W0 + dw_sum, suite.base_task.head, suite.base_task.X_test, suite.base_task.y_test
        )
        spec_sum = float(np.linalg.norm(dw_sum, 2))
        max_single = max(float(np.linalg.norm(d, 2)) for d in bleed_deltas[:K])

        moe = OrthoMoELoRAMerger(
            d=suite.d, rank=suite.rank, gamma=0.75, tau_retain=0.75, base_basis=U_base
        )
        for idx in range(K):
            moe.merge_adapter(bleed_deltas[idx], suite.tasks[idx].subspace_basis, idx + 1)
        acc_moe_base = float(
            np.mean(
                [
                    eval_accuracy(
                        W0 + b.delta_w,
                        suite.base_task.head,
                        suite.base_task.X_test,
                        suite.base_task.y_test,
                    )
                    for b in moe.banks
                ]
            )
        )
        max_base_drift = max(
            float(np.max(np.abs(suite.base_task.X_test @ b.delta_w.T))) for b in moe.banks
        )

        rows.append(
            {
                "K": K,
                "unscaled_sum_base_acc": acc_sum_base,
                "unscaled_sum_spec_ratio": spec_sum / max_single,
                "ortho_moe_base_acc": acc_moe_base,
                "ortho_moe_max_base_drift": max_base_drift,
                "ortho_moe_experts": moe.num_experts,
            }
        )
    return rows


def main() -> None:
    print("=== 1. Continual Merging Sweep (d=128, r=8, K in {2,4,8,16,32,64}) ===")
    results = run_k_sweep()
    header = (
        f"{'K':>3} | {'Method':<14} | {'AvgAcc':>7} | {'BaseAcc':>7} | "
        f"{'BWT':>8} | {'MaxFgt':>7} | {'FWT':>7} | {'CosInt':>7} | "
        f"{'FuncInt':>7} | {'SpecR':>6} | {'M':>2} | {'RtrAcc':>6}"
    )
    print(header)
    print("-" * len(header))
    for K, mdict in results.items():
        for m, r in mdict.items():
            print(
                f"{K:>3} | {m:<14} | {r.avg_acc*100:6.2f}% | {r.base_acc*100:6.2f}% | "
                f"{r.bwt*100:+7.2f}% | {r.max_forgetting*100:6.2f}% | {r.fwt*100:+6.2f}% | "
                f"{r.mean_cos_interference:7.4f} | {r.functional_interference:7.3f} | "
                f"{r.spectral_norm_ratio:6.2f} | {r.num_experts:>2} | {r.router_acc*100:5.1f}%"
            )
        print("-" * len(header))

    print("\n=== 2. Dead-End 3: DARE Drop-Rate Sweep on Rank-8 & Rank-1 Adapters ===")
    dare_rows = run_dare_rank8_collapse_audit()
    for row in dare_rows:
        print(
            f"p={row['drop_rate']:.2f} | theo_var={row['theo_var_ratio']:5.2f}x | "
            f"emp_mse={row['emp_mse_ratio']:5.2f}x | eff_rank={row['eff_rank']:5.1f} | "
            f"top8_subspace_energy={row['subspace_energy_frac']*100:5.2f}% | "
            f"rank1_cos={row['rank1_cosine']:.4f}"
        )

    print("\n=== 3. Dead-End 2: Unscaled Sum Spectral Blowup & Base Pretraining Destruction ===")
    base_rows = run_unscaled_sum_base_destruction_audit()
    for row in base_rows:
        print(
            f"K={row['K']:>2} | sum_base_acc={row['unscaled_sum_base_acc']*100:6.2f}% | "
            f"sum_spec_ratio={row['unscaled_sum_spec_ratio']:5.2f}x | "
            f"ortho_moe_base_acc={row['ortho_moe_base_acc']*100:6.2f}% | "
            f"max_base_drift={row['ortho_moe_max_base_drift']:.2e} | M={row['ortho_moe_experts']}"
        )


if __name__ == "__main__":
    main()
