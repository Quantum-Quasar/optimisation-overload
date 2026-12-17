"""
bench_pathway_a.py — Pathway A: Newton-Schulz Polynomial Optimization.

Derives and benchmarks:
  - Classic cubic NS (5-step, 10-step)
  - Jordan et al. fixed quintic NS (3-step, 4-step, 5-step)
  - Un-damped raw Remez minimax odd quintics (3-step, 5-step) -> exposes BF16 instability!
  - BF16-safe Polar-Express minimax odd quintics (3-step, 4-step, 5-step)

Measures:
  1. Relative spectral polar error: ||X_k - U V^T||_F / sqrt(min(m, n))
  2. Max singular-value deviation: max_i |sigma_i(X_k) - 1|
  3. Orthogonality error: ||X_k X_k^T - I||_F / sqrt(m)
  4. Condition-number convergence across kappa in {10, 100, 1000, 10000}
  5. FP32 vs. exact simulated BF16 numerical stability
  6. Wall-clock latency & FLOPs across shapes (128x128, 256x256, 256x1024)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from polar_poly import (
    exact_polar_factor,
    get_schedule,
    newton_schulz_polar,
    polar_step_flops,
)


def make_conditioned_matrix(m: int, n: int, kappa: float, rng: np.random.Generator) -> np.ndarray:
    """Create an m x n matrix with log-spaced singular values in [1/kappa, 1]."""
    r = min(m, n)
    A = rng.standard_normal((m, r))
    B = rng.standard_normal((n, r))
    U, _ = np.linalg.qr(A)
    V, _ = np.linalg.qr(B)
    sigmas = np.geomspace(1.0, 1.0 / kappa, r)
    G = (U * sigmas[None, :]) @ V.T
    return G.astype(np.float32)


def measure_polar_errors(X: np.ndarray, P_exact: np.ndarray) -> dict[str, float]:
    r = min(X.shape)
    if not np.all(np.isfinite(X)):
        return {
            "rel_frob_err": float("inf"),
            "max_sv_dev": float("inf"),
            "ortho_err": float("inf"),
            "mean_sv": float("nan"),
        }
    rel_frob = float(np.linalg.norm(X - P_exact) / np.sqrt(r))
    svs = np.linalg.svd(X.astype(np.float64), compute_uv=False)
    max_sv_dev = float(np.max(np.abs(svs - 1.0)))
    mean_sv = float(np.mean(svs))
    gram = (X @ X.T) if X.shape[0] <= X.shape[1] else (X.T @ X)
    ortho_err = float(np.linalg.norm(gram - np.eye(r, dtype=np.float32)) / np.sqrt(r))
    return {
        "rel_frob_err": rel_frob,
        "max_sv_dev": max_sv_dev,
        "ortho_err": ortho_err,
        "mean_sv": mean_sv,
    }


def main() -> None:
    rng = np.random.default_rng(42)
    schedule_names = [
        "cubic_5",
        "cubic_10",
        "jordan_3",
        "jordan_4",
        "jordan_5",
        "remez_raw_3",
        "remez_raw_5",
        "polar_express_3",
        "polar_express_4",
        "polar_express_5",
    ]

    schedules = {name: get_schedule(name) for name in schedule_names}

    print("=== Derived Schedules ===")
    for name in ["jordan_5", "remez_raw_3", "polar_express_3", "polar_express_4", "polar_express_5"]:
        print(f"\n[{name}]")
        for idx, (a, b, c) in enumerate(schedules[name], 1):
            print(f"  step {idx}: a={a:10.4f}, b={b:10.4f}, c={c:10.4f}")

    # 1. Condition-number sweep on 128x128 in FP32 and BF16 (averaged over 5 seeds)
    kappas = [10.0, 100.0, 1000.0, 10000.0]
    n_trials = 5
    cond_results: dict[str, dict] = {}

    for precision in ["fp32", "bf16"]:
        use_bf16 = precision == "bf16"
        cond_results[precision] = {}
        for kappa in kappas:
            k_key = str(int(kappa))
            cond_results[precision][k_key] = {}
            mats = [make_conditioned_matrix(128, 128, kappa, rng) for _ in range(n_trials)]
            exacts = [exact_polar_factor(G) for G in mats]
            for name in schedule_names:
                errs = []
                for G, P in zip(mats, exacts):
                    X = newton_schulz_polar(G, schedules[name], use_bf16=use_bf16)
                    errs.append(measure_polar_errors(X, P))
                # Aggregate (if any inf, report inf)
                frob = [e["rel_frob_err"] for e in errs]
                sv_dev = [e["max_sv_dev"] for e in errs]
                ortho = [e["ortho_err"] for e in errs]
                cond_results[precision][k_key][name] = {
                    "rel_frob_err": float(np.mean(frob)) if all(np.isfinite(frob)) else float("inf"),
                    "max_sv_dev": float(np.mean(sv_dev)) if all(np.isfinite(sv_dev)) else float("inf"),
                    "ortho_err": float(np.mean(ortho)) if all(np.isfinite(ortho)) else float("inf"),
                }

    print("\n=== Relative Frobenius Error ||X_k - UV^T||_F / sqrt(r) on 128x128 ===")
    for precision in ["fp32", "bf16"]:
        print(f"\n--- Precision: {precision.upper()} ---")
        header = f"{'Schedule':<18} | " + " | ".join(f"kappa={int(k):>5}" for k in kappas)
        print(header)
        print("-" * len(header))
        for name in schedule_names:
            vals = [cond_results[precision][str(int(k))][name]["rel_frob_err"] for k in kappas]
            row = " | ".join(f"{v:11.4f}" if np.isfinite(v) else f"{'DIVERGED':>11}" for v in vals)
            print(f"{name:<18} | {row}")

    # 2. Wall-clock timing and FLOPs on realistic shapes
    shapes = [(128, 128), (256, 256), (256, 1024)]
    timing_results: dict[str, dict] = {}
    print("\n=== Wall-Clock Speed (FP32, ms per call) & FLOPs ===")
    for m, n in shapes:
        s_key = f"{m}x{n}"
        timing_results[s_key] = {}
        G = make_conditioned_matrix(m, n, 100.0, rng)
        # Warmup
        _ = newton_schulz_polar(G, schedules["jordan_5"], use_bf16=False)
        reps = 30 if m <= 256 and n <= 256 else 15
        for name in ["jordan_3", "jordan_4", "jordan_5", "polar_express_3", "polar_express_4", "polar_express_5"]:
            t0 = time.perf_counter()
            for _ in range(reps):
                _ = newton_schulz_polar(G, schedules[name], use_bf16=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0 / reps
            flops = polar_step_flops(m, n, schedules[name])
            timing_results[s_key][name] = {
                "ms_per_call": round(dt_ms, 4),
                "flops": flops,
                "gflops_per_s": round(flops / (dt_ms * 1e6), 2) if dt_ms > 0 else 0.0,
            }
        # Exact SVD reference timing
        t0 = time.perf_counter()
        for _ in range(max(5, reps // 3)):
            _ = exact_polar_factor(G)
        svd_ms = (time.perf_counter() - t0) * 1000.0 / max(5, reps // 3)
        timing_results[s_key]["exact_svd"] = {"ms_per_call": round(svd_ms, 4)}
        print(
            f"Shape {s_key:>9}: "
            f"jordan_5={timing_results[s_key]['jordan_5']['ms_per_call']:.3f}ms, "
            f"PE_3={timing_results[s_key]['polar_express_3']['ms_per_call']:.3f}ms "
            f"({timing_results[s_key]['jordan_5']['ms_per_call']/timing_results[s_key]['polar_express_3']['ms_per_call']:.2f}x faster), "
            f"PE_4={timing_results[s_key]['polar_express_4']['ms_per_call']:.3f}ms, "
            f"SVD={svd_ms:.3f}ms ({svd_ms/timing_results[s_key]['polar_express_3']['ms_per_call']:.1f}x slower than PE_3)"
        )

    out = {
        "schedules": {k: [list(t) for t in v] for k, v in schedules.items()},
        "condition_sweep": cond_results,
        "timing": timing_results,
    }
    out_path = Path(__file__).parent / "pathway_a_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
