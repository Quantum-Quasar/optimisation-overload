"""Full empirical benchmark suite for Frontier #4:
Scale-Invariant Second-Order + 2:4 Sparse Co-Design (AdaFreq-SOAP x DD-T24).

Benchmarks:
1. Ill-Conditioned Matrix Quadratic with Transition Curvature Shift (kappa=1e5, 32x32)
2. Ill-Conditioned 3-Layer MLP (kappa=1e4, 32->32->32->16)
3. Ill-Conditioned Pre-RMSNorm Transformer Block (kappa=1e3, d=24, d_ff=48)
4. Falsification F2: Rotated-basis 2:4 pruning destroys physical 2:4 layout
5. Falsification F3: BF16 Coupled Newton p=4 on masked ill-conditioned blocks
6. 70B+ Horizon H100-SXM5 / B200-SXM Memory & Wall-Clock Roofline
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from optimizers import (
    bf16_coupled_newton_masked_falsification,
    offdiag_drift_direct,
    offdiag_drift_fast,
    run_optimization,
    steps_to_target,
)
from roofline_70b import run_70b_roofline_suite
from t24_masks import test_rotated_basis_destroys_t24
from workloads import (
    IllConditionedMLP,
    IllConditionedQuadratic,
    IllConditionedTransformerBlock,
)

METHODS = [
    "adamw_dense",
    "adamw_t24",
    "sparsity_aware_adasoap_t24",
    "naive_soap_t24",
    "stale_soap_t24",
]


def _summarize_run(
    res: dict, target_loss: float | None = None, sparse_start_step: int = 1
) -> dict:
    out = {
        "method": res["method"],
        "initial_loss": round(res["initial_loss"], 6),
        "final_loss": round(res["final_loss"], 6),
        "min_loss": round(res["min_loss"], 6),
        "mean_flip_rate_pct": round(100.0 * res["mean_flip_rate"], 4),
        "late_flip_rate_pct": round(100.0 * res["late_flip_rate"], 4),
        "total_eigh_refreshes": res["total_eigh_refreshes"],
        "sparse_phase_eigh_refreshes": res["sparse_phase_eigh_refreshes"],
        "lock_phase_eigh_refreshes": res["lock_phase_eigh_refreshes"],
        "valid_t24_step_frac": round(res["valid_t24_step_frac"], 4),
    }
    if target_loss is not None:
        out["sparse_steps_to_target"] = steps_to_target(
            res["loss_history"], target_loss, start_step=sparse_start_step
        )
    return out


def run_all_benchmarks(save_path: str | Path | None = None) -> dict:
    t0 = time.perf_counter()

    # 0. Exact O(d^2) drift parity check
    rng = np.random.default_rng(1234)
    A_sym = rng.standard_normal((32, 32))
    A_sym = A_sym @ A_sym.T
    drift_fast = offdiag_drift_fast(A_sym)
    drift_dir = offdiag_drift_direct(A_sym)
    drift_parity_err = abs(drift_fast - drift_dir)

    # 1. Ill-Conditioned Matrix Quadratic with dense->sparse curvature rotation (kappa=1e5)
    quad_steps = 200
    quad_warm = int(round(quad_steps * 0.20))
    quad = IllConditionedQuadratic(dim=32, kappa=1e5, seed=101, shift_step=quad_warm)
    quad_runs = {}
    for m in METHODS:
        lr = 2.0e-2 if m.startswith("adamw") else 1.8e-2
        quad_runs[m] = run_optimization(
            quad,
            method=m,
            steps=quad_steps,
            lr=lr,
            weight_decay=1e-4,
            warmup_frac=0.20,
            lock_frac=0.35,
            hyst_tau=0.08,
            drift_thresh=0.22,
            t_min=15,
            sr_ste_decay=1e-2,
            ste_damp=0.30,
        )
    quad_target = quad_runs["adamw_t24"]["final_loss"]
    quad_summary = {
        m: _summarize_run(quad_runs[m], target_loss=quad_target, sparse_start_step=quad_warm + 1)
        for m in METHODS
    }

    # 2. Ill-Conditioned 3-Layer MLP (kappa=1e4)
    mlp_steps = 200
    mlp_warm = int(round(mlp_steps * 0.20))
    mlp = IllConditionedMLP(kappa=1e4, n_samples=128, seed=202)
    mlp_runs = {}
    for m in METHODS:
        lr = 1.5e-2 if m.startswith("adamw") else 1.2e-2
        mlp_runs[m] = run_optimization(
            mlp,
            method=m,
            steps=mlp_steps,
            lr=lr,
            weight_decay=1e-4,
            warmup_frac=0.20,
            lock_frac=0.35,
            hyst_tau=0.08,
            drift_thresh=0.22,
            t_min=15,
            sr_ste_decay=1e-2,
            ste_damp=0.30,
        )
    mlp_target = mlp_runs["adamw_t24"]["final_loss"]
    mlp_summary = {
        m: _summarize_run(mlp_runs[m], target_loss=mlp_target, sparse_start_step=mlp_warm + 1)
        for m in METHODS
    }

    # 3. Ill-Conditioned Pre-RMSNorm Transformer Block (kappa=1e3)
    tf_steps = 160
    tf_warm = int(round(tf_steps * 0.20))
    tf = IllConditionedTransformerBlock(kappa=1e3, batch=8, seq=12, d=24, seed=303)
    tf_runs = {}
    for m in METHODS:
        lr = 1.5e-2 if m.startswith("adamw") else 1.2e-2
        tf_runs[m] = run_optimization(
            tf,
            method=m,
            steps=tf_steps,
            lr=lr,
            weight_decay=1e-4,
            warmup_frac=0.20,
            lock_frac=0.35,
            hyst_tau=0.08,
            drift_thresh=0.22,
            t_min=15,
            sr_ste_decay=1e-2,
            ste_damp=0.30,
        )
    tf_target = tf_runs["adamw_t24"]["final_loss"]
    tf_summary = {
        m: _summarize_run(tf_runs[m], target_loss=tf_target, sparse_start_step=tf_warm + 1)
        for m in METHODS
    }

    # 4. Dead End F2: Rotated-basis 2:4 pruning destroys physical 2:4 layout
    f2_rotated_basis = test_rotated_basis_destroys_t24(seed=42, dim=32)

    # 5. Dead End F3: BF16 Coupled Newton p=4 on masked ill-conditioned blocks
    f3_bf16_masked = bf16_coupled_newton_masked_falsification(
        kappas=(1e1, 1e2, 1e3, 1e4, 1e5), dim=32, eps=1e-6, seed=77
    )

    # 6. 70B+ Horizon H100/B200 analytical memory & wall-clock roofline
    roofline = run_70b_roofline_suite()

    elapsed_s = round(time.perf_counter() - t0, 3)

    results = {
        "elapsed_s": elapsed_s,
        "drift_parity_err": float(drift_parity_err),
        "quadratic_k1e5_shift": {
            "target_loss_adamw_t24": round(quad_target, 6),
            "runs": quad_summary,
        },
        "mlp_k1e4": {
            "target_loss_adamw_t24": round(mlp_target, 6),
            "runs": mlp_summary,
        },
        "transformer_k1e3": {
            "target_loss_adamw_t24": round(tf_target, 6),
            "runs": tf_summary,
        },
        "falsification_f2_rotated_basis": f2_rotated_basis,
        "falsification_f3_bf16_masked_cn4": f3_bf16_masked,
        "roofline_70b": roofline,
    }

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")

    return results


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    res = run_all_benchmarks(save_path=here / "results.json")
    print(f"Benchmark completed in {res['elapsed_s']:.2f}s | drift_parity_err={res['drift_parity_err']:.3e}")
    for wl in ("quadratic_k1e5_shift", "mlp_k1e4", "transformer_k1e3"):
        print(f"\n=== {wl} (target={res[wl]['target_loss_adamw_t24']:.6f}) ===")
        for m, row in res[wl]["runs"].items():
            print(
                f"  {m:28s} | final={row['final_loss']:.6f} | flips={row['mean_flip_rate_pct']:.3f}% "
                f"(late={row['late_flip_rate_pct']:.3f}%) | eigh={row['total_eigh_refreshes']:3d} "
                f"(lock={row['lock_phase_eigh_refreshes']:2d}) | sp_steps_to_t={row['sparse_steps_to_target']}"
            )
    print("\n=== F2 Rotated-Basis 2:4 ===")
    print(" ", res["falsification_f2_rotated_basis"])
    print("\n=== F3 BF16 Masked CN4 ===")
    for r in res["falsification_f3_bf16_masked_cn4"]:
        print(f"  kappa={r['kappa']:.0e} | FP32 err={r['fp32_rel_err']:.2e} ({r['fp32_iters']} it) | BF16 err={r['bf16_rel_err']:.3e} (div={r['bf16_diverged']})")
    print("\n=== 70B Roofline (H100 & B200) ===")
    for k in ("llama_70b_h100_64gpu", "llama_70b_b200_64gpu"):
        d = res["roofline_70b"][k]
        print(
            f"  {k}: kron_red={d['memory_gb']['kronecker_mem_reduction_x']}x "
            f"({d['memory_gb']['unblocked_soap_kronecker_only']}GB -> {d['memory_gb']['block1024_soap_kronecker_only']}GB), "
            f"eigh_red={d['eigh_compute']['eigh_flop_reduction_x']}x, "
            f"amort_eigh={d['eigh_compute']['amortized_eigh_overhead_pct']}%, "
            f"hw_spd={d['step_wallclock_s']['hw_speedup_codesign_vs_dense']}x, "
            f"ttq_vs_dense={d['composition']['net_ttq_speedup_vs_adamw_dense']}x"
        )
