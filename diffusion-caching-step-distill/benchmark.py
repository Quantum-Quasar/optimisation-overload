"""Full Pareto & Stress-Test Benchmark for DiT / Flow-Matching Caching vs. Step Distillation.

Runs all pathways deterministically on a held-out test batch (N=512, D=32) and
prints exact quantitative tables for:
  1. Exact ODE Solvers (RK4-200 ground truth, Euler-50, Heun-25/50, DPM-Solver++ 2M-50)
  2. Trajectory Curvature Profile (Early vs. Interior vs. Late HF)
  3. Training-Free Caching Pareto (Uniform Stride, TeaCache, TaylorSeer m=1..4, Curvature-Protected TaylorSeer)
  4. High-Order TaylorSeer (m >= 3) Instability Stress Test (large interval + unaligned r>1 + BF16 jitter)
  5. Step Distillation (Consistency S={1,2,4,8}, 2-Reflow S={4,8,12})
  6. Hybrid Compositions (2-Reflow + TaylorSeer vs. TeaCache stacked on 4-step Distilled)
"""

from __future__ import annotations

import time
import numpy as np

from dit_flow_env import (
    MultiModalDiTFlow,
    evaluate_samples,
    measure_curvature_profile,
)
from solvers import (
    integrate_rk4,
    integrate_euler,
    integrate_heun,
    integrate_dpm_solver_pp_2m,
)
from caching import (
    calibrate_teacache_poly,
    run_uniform_stride_cache,
    run_teacache,
    run_taylorseer,
    theoretical_fd_noise_amplification,
)
from distillation import train_distillation_suite


def run_all_benchmarks(n_test: int = 512, n_train: int = 1024) -> dict:
    t0 = time.perf_counter()
    flow = MultiModalDiTFlow()
    x0_test = flow.sample_prior(n_test, seed=999)
    x0_calib = flow.sample_prior(128, seed=777)

    # 1. Exact ODE ground truth & base solvers
    gt = integrate_rk4(flow, x0_test, steps=200)
    euler50 = integrate_euler(flow, x0_test, steps=50)
    heun25 = integrate_heun(flow, x0_test, steps=25)
    heun50 = integrate_heun(flow, x0_test, steps=50)
    dpm50 = integrate_dpm_solver_pp_2m(flow, x0_test, steps=50)

    solvers_report = []
    for res in (euler50, heun25, dpm50, heun50):
        m_gt = evaluate_samples(flow, res.x1, gt.x1)
        solvers_report.append({
            "method": res.solver_name,
            "nfe": res.nfe,
            "steps": res.steps,
            **m_gt,
        })

    # 2. Trajectory curvature profile
    curv = measure_curvature_profile(flow, x0_test, steps=50)
    t_mid = curv["t_mid"]
    early_mask = t_mid < 0.20
    mid_mask = (t_mid >= 0.20) & (t_mid <= 0.80)
    late_mask = t_mid > 0.80
    curvature_summary = {
        "early_total_curv": float(np.mean(curv["total_curvature"][early_mask])),
        "mid_total_curv": float(np.mean(curv["total_curvature"][mid_mask])),
        "late_total_curv": float(np.mean(curv["total_curvature"][late_mask])),
        "early_struct_curv": float(np.mean(curv["struct_curvature"][early_mask])),
        "mid_struct_curv": float(np.mean(curv["struct_curvature"][mid_mask])),
        "late_hf_curv": float(np.mean(curv["hf_curvature"][late_mask])),
        "mid_hf_curv": float(np.mean(curv["hf_curvature"][mid_mask])),
    }

    # 3. Training-Free Caching vs. GT
    calibrator = calibrate_teacache_poly(flow, x0_calib, steps=50, degree=4)

    caching_report = []
    # Uniform Stride S in {2, 3, 4, 5}
    for s in (2, 3, 4, 5):
        res = run_uniform_stride_cache(flow, x0_test, steps=50, stride=s, solver="dpm2m")
        m = evaluate_samples(flow, res.x1, gt.x1)
        caching_report.append({
            "method": res.method_name,
            "nfe": res.nfe,
            "speedup": res.speedup,
            **m,
        })

    # TeaCache delta sweep
    for delta in (0.10, 0.18, 0.28, 0.45):
        res = run_teacache(flow, x0_test, delta=delta, calibrator=calibrator, steps=50, solver="dpm2m")
        m = evaluate_samples(flow, res.x1, gt.x1)
        caching_report.append({
            "method": res.method_name,
            "nfe": res.nfe,
            "speedup": res.speedup,
            **m,
        })

    # TaylorSeer order m in {1, 2, 3, 4} at intervals N in {3, 4, 5}
    for interval in (3, 4, 5):
        for order in (1, 2, 3, 4):
            res = run_taylorseer(flow, x0_test, interval=interval, order=order, steps=50, solver="dpm2m")
            m = evaluate_samples(flow, res.x1, gt.x1)
            caching_report.append({
                "method": res.method_name,
                "nfe": res.nfe,
                "speedup": res.speedup,
                **m,
            })

    # Curvature-Protected Stride-Aligned TaylorSeer (protects early t<0.14 and late t>0.86)
    for interval in (3, 4, 5, 6):
        res = run_taylorseer(
            flow,
            x0_test,
            interval=interval,
            order=2,
            steps=50,
            solver="dpm2m",
            warmup_steps=7,
            tail_steps=7,
            stride_aligned_history=True,
        )
        m = evaluate_samples(flow, res.x1, gt.x1)
        caching_report.append({
            "method": res.method_name,
            "nfe": res.nfe,
            "speedup": res.speedup,
            **m,
        })

    # 4. Stress Test: High-Order TaylorSeer (m >= 3) Runge + BF16 Finite-Difference Blowup
    # When dense warmup feeds consecutive 1-step diffs (unaligned r = N-1 > 1) under BF16 jitter (sigma=2e-3)
    bf16_stress = []
    for interval in (4, 5):
        max_r_unaligned = float(interval - 1)
        for order in (1, 2, 3, 4):
            res = run_taylorseer(
                flow,
                x0_test,
                interval=interval,
                order=order,
                steps=50,
                solver="dpm2m",
                warmup_steps=6,
                tail_steps=0,
                stride_aligned_history=False,
                noise_std=2e-3,
                noise_seed=17,
            )
            m = evaluate_samples(flow, res.x1, gt.x1)
            bf16_stress.append({
                "method": f"UnalignedTaylor-BF16(m={order},N={interval})",
                "order": order,
                "interval": interval,
                "nfe": res.nfe,
                "speedup": res.speedup,
                "theory_amp": theoretical_fd_noise_amplification(order, max_r_unaligned),
                **m,
            })

    # 5. Step Distillation (Consistency S={1,2,4,8} & 2-Reflow S={4,8,12})
    consistency_models, reflow_model = train_distillation_suite(
        flow, n_train=n_train, teacher_steps=50, seed=101
    )
    teacher_mean_curv = float(np.mean(curv["total_curvature"]))
    reflow_mean_curv = reflow_model.measure_curvature(x0_test, steps=12)

    distill_report = []
    for s in (1, 2, 4, 8):
        res = consistency_models[s].sample(x0_test, baseline_steps=50)
        m = evaluate_samples(flow, res.x1, gt.x1)
        distill_report.append({
            "method": res.method_name,
            "nfe": res.nfe,
            "speedup": res.speedup_vs_t50,
            **m,
        })

    for s in (4, 8, 12):
        res = reflow_model.sample(x0_test, steps=s, baseline_steps=50)
        m = evaluate_samples(flow, res.x1, gt.x1)
        distill_report.append({
            "method": res.method_name,
            "nfe": res.nfe,
            "speedup": res.speedup_vs_t50,
            **m,
        })

    # 6. Hybrid Compositions
    hybrid_report = []
    # Promising Hybrid: 2-Reflow (S=12) + TaylorSeer (m=1, 2)
    for order in (1, 2):
        res = reflow_model.sample_with_taylorseer(
            x0_test, steps=12, interval=2, order=order, warmup_steps=2, tail_steps=1, baseline_steps=50
        )
        m = evaluate_samples(flow, res.x1, gt.x1)
        hybrid_report.append({
            "method": res.method_name,
            "nfe": res.nfe,
            "skipped": res.skipped_steps,
            "speedup": res.speedup_vs_t50,
            **m,
        })

    # Dead End: TeaCache stacked on 4-step Consistency Distilled Model
    c4 = consistency_models[4]
    for delta in (0.05, 0.18, 0.45, 0.90):
        res = c4.sample_with_teacache(
            x0_test, delta=delta, calibrator=calibrator, baseline_steps=50, force_last=False
        )
        m = evaluate_samples(flow, res.x1, gt.x1)
        hybrid_report.append({
            "method": res.method_name,
            "nfe": res.nfe,
            "skipped": res.skipped_steps,
            "adj_l1": res.mean_adj_rel_l1,
            "speedup": res.speedup_vs_t50,
            **m,
        })

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_sec": elapsed,
        "curvature_summary": curvature_summary,
        "teacher_mean_curv": teacher_mean_curv,
        "reflow_mean_curv": reflow_mean_curv,
        "reflow_curv_reduction_x": teacher_mean_curv / (reflow_mean_curv + 1e-12),
        "solvers": solvers_report,
        "caching": caching_report,
        "bf16_stress": bf16_stress,
        "distillation": distill_report,
        "hybrid": hybrid_report,
    }


def _print_table(title: str, rows: list[dict], extra_col: str | None = None) -> None:
    print(f"\n=== {title} ===")
    hdr = f"{'Method':<48} {'NFE':>4} {'Spd':>6} {'L2':>7} {'FID':>8} {'HF-L2':>7} {'Mode%':>6}"
    if extra_col:
        hdr += f" {extra_col:>10}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        spd = r.get("speedup", 50.0 / r["nfe"])
        line = (
            f"{r['method']:<48} {r['nfe']:>4d} {spd:>5.2f}x "
            f"{r['l2_rmse']:>7.4f} {r['fid_proxy']:>8.4f} "
            f"{r['hf_rmse']:>7.4f} {100*r['mode_acc']:>5.1f}%"
        )
        if extra_col:
            val = r.get(extra_col, 0.0)
            line += f" {val:>10.2f}" if isinstance(val, float) else f" {val:>10}"
        print(line)


if __name__ == "__main__":
    report = run_all_benchmarks()
    print(f"Benchmark completed in {report['elapsed_sec']:.2f}s")
    cs = report["curvature_summary"]
    print(
        f"\nCurvature Profile ||dv/dt||_2: "
        f"Early(t<0.2)={cs['early_total_curv']:.2f}, "
        f"Interior(0.2-0.8)={cs['mid_total_curv']:.2f}, "
        f"Late(t>0.8)={cs['late_total_curv']:.2f} "
        f"(Late HF={cs['late_hf_curv']:.2f} vs Interior HF={cs['mid_hf_curv']:.2f})"
    )
    print(
        f"2-Reflow Straightening: Teacher mean curv={report['teacher_mean_curv']:.2f} "
        f"-> Reflow2 mean curv={report['reflow_mean_curv']:.2f} "
        f"({report['reflow_curv_reduction_x']:.2f}x reduction)"
    )
    _print_table("1. Base ODE Solvers (vs RK4-200 GT)", report["solvers"])
    _print_table("2. Training-Free Caching (50-step DPM-2M)", report["caching"])
    _print_table("3. High-Order TaylorSeer Unaligned+BF16 Stress Test (sigma=2e-3)", report["bf16_stress"], extra_col="theory_amp")
    _print_table("4. Step Distillation (Consistency & 2-Reflow)", report["distillation"])
    _print_table("5. Hybrid Distillation + Caching Compositions", report["hybrid"], extra_col="skipped")
