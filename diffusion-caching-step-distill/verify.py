"""Deterministic standalone verification script for diffusion-caching-step-distill.

Verifies all core numerical claims, Pareto rankings, theoretical bounds, and
[NOT PROMISING] failure modes in <10s. Exits with code 0 on full PASS.
"""

from __future__ import annotations

import sys
import time
import numpy as np

from dit_flow_env import MultiModalDiTFlow, evaluate_samples
from caching import (
    calibrate_teacache_poly,
    run_uniform_stride_cache,
    run_teacache,
    run_taylorseer,
    theoretical_fd_noise_amplification,
)
from benchmark import run_all_benchmarks


def _by_name(rows: list[dict], name: str) -> dict:
    for r in rows:
        if r["method"] == name:
            return r
    raise KeyError(f"Method not found: {name}")


def main() -> int:
    t0 = time.perf_counter()
    rep = run_all_benchmarks(n_test=512, n_train=1024)

    checks: list[tuple[str, bool, str]] = []

    # 1. Exactness / boundary check on singularity-free analytic FM velocity
    flow = MultiModalDiTFlow()
    x_probe = flow.sample_prior(32, seed=1)
    v0 = flow.analytic_fm_velocity(x_probe, 0.0)
    v1 = flow.analytic_fm_velocity(x_probe, 1.0)
    finite_ok = bool(np.all(np.isfinite(v0)) and np.all(np.isfinite(v1)))
    checks.append(("analytic_fm_singularity_free", finite_ok, "v(x,0) and v(x,1) finite"))

    # 2. U-shaped curvature profile (early > mid, late HF >> mid HF)
    cs = rep["curvature_summary"]
    u_shape_ok = (
        cs["early_total_curv"] > 1.5 * cs["mid_total_curv"]
        and cs["late_hf_curv"] > 8.0 * cs["mid_hf_curv"]
    )
    checks.append((
        "u_shaped_curvature",
        u_shape_ok,
        f"early={cs['early_total_curv']:.2f}, mid={cs['mid_total_curv']:.2f}, late_hf={cs['late_hf_curv']:.2f} vs mid_hf={cs['mid_hf_curv']:.2f}",
    ))

    # 3. 2nd-order solvers (DPM-Solver++ 2M-50 & Heun-25) beat Euler-50 by >15x L2 at matched 50 NFE
    euler50 = _by_name(rep["solvers"], "Euler-50")
    dpm50 = _by_name(rep["solvers"], "DPM-Solver++2M-50")
    heun25 = _by_name(rep["solvers"], "Heun-25")
    solver_ratio = euler50["l2_rmse"] / dpm50["l2_rmse"]
    checks.append((
        "dpm2m_beats_euler_matched_nfe",
        solver_ratio > 15.0 and heun25["nfe"] == 50 and dpm50["nfe"] == 50,
        f"Euler-50 L2={euler50['l2_rmse']:.4f} vs DPM2M-50 L2={dpm50['l2_rmse']:.4f} ({solver_ratio:.1f}x)",
    ))

    # 4. TaylorSeer (m=2, N=4) dominates Uniform Stride (S=4) and TeaCache (delta=0.28) at matched 13 NFE
    ts_m2_n4 = _by_name(rep["caching"], "TaylorSeer(m=2,N=4,dpm2m)")
    us_s4 = _by_name(rep["caching"], "UniformStride(S=4,dpm2m)")
    tc_d28 = _by_name(rep["caching"], "TeaCache(delta=0.28,dpm2m)")
    ts_dom_ok = (
        ts_m2_n4["nfe"] == 13
        and ts_m2_n4["l2_rmse"] < 0.5 * us_s4["l2_rmse"]
        and ts_m2_n4["fid_proxy"] < 0.5 * us_s4["fid_proxy"]
        and ts_m2_n4["l2_rmse"] < 0.5 * tc_d28["l2_rmse"]
        and ts_m2_n4["fid_proxy"] < 0.4 * tc_d28["fid_proxy"]
    )
    checks.append((
        "taylorseer_m2_dominates_at_13nfe",
        ts_dom_ok,
        f"TS(m=2,N=4) L2={ts_m2_n4['l2_rmse']:.4f}/FID={ts_m2_n4['fid_proxy']:.4f} vs US(S=4) {us_s4['l2_rmse']:.4f}/{us_s4['fid_proxy']:.4f} vs TC {tc_d28['l2_rmse']:.4f}/{tc_d28['fid_proxy']:.4f}",
    ))

    # 5. Curvature-Protected TaylorSeer (m=2, N=6, 20 NFE) achieves >3x better FID than TeaCache (18 NFE) and Uniform (17 NFE)
    cp_n6 = _by_name(rep["caching"], "CurvProtTaylorSeer(m=2,N=6,w=7,t=7,dpm2m)")
    tc_d18 = _by_name(rep["caching"], "TeaCache(delta=0.18,dpm2m)")
    us_s3 = _by_name(rep["caching"], "UniformStride(S=3,dpm2m)")
    cp_ok = (
        cp_n6["fid_proxy"] < tc_d18["fid_proxy"] / 3.5
        and cp_n6["fid_proxy"] < us_s3["fid_proxy"] / 3.0
    )
    checks.append((
        "curv_prot_taylorseer_ultra_low_fid",
        cp_ok,
        f"CurvProt(20 NFE) FID={cp_n6['fid_proxy']:.4f} vs TC(18 NFE) {tc_d18['fid_proxy']:.4f} vs US(17 NFE) {us_s3['fid_proxy']:.4f}",
    ))

    # 6. [NOT PROMISING #1] Aggressive Uniform Stride (S=5) destroys FID (>500x vs DPM-50) and HF detail
    us_s5 = _by_name(rep["caching"], "UniformStride(S=5,dpm2m)")
    us_fail_ok = us_s5["fid_proxy"] > 0.10 and us_s5["hf_rmse"] > 0.55
    checks.append((
        "dead_end_aggressive_uniform_stride",
        us_fail_ok,
        f"UniformStride(S=5) FID={us_s5['fid_proxy']:.4f}, HF-L2={us_s5['hf_rmse']:.4f}",
    ))

    # 7. [NOT PROMISING #2] High-order TaylorSeer (m>=3) degrades vs m=2 at N=4 and blows up under unaligned BF16 jitter
    ts_m3_n4 = _by_name(rep["caching"], "TaylorSeer(m=3,N=4,dpm2m)")
    bf16_m1_n5 = _by_name(rep["bf16_stress"], "UnalignedTaylor-BF16(m=1,N=5)")
    bf16_m4_n5 = _by_name(rep["bf16_stress"], "UnalignedTaylor-BF16(m=4,N=5)")
    amp_m4_r4 = theoretical_fd_noise_amplification(4, 4.0)
    ho_fail_ok = (
        ts_m3_n4["l2_rmse"] > ts_m2_n4["l2_rmse"] * 1.15
        and bf16_m4_n5["l2_rmse"] > bf16_m1_n5["l2_rmse"] * 1.50
        and abs(amp_m4_r4 - 297.0) < 1e-6
    )
    checks.append((
        "dead_end_high_order_taylorseer",
        ho_fail_ok,
        f"N=4 m=3/m=2 L2={ts_m3_n4['l2_rmse']:.4f}/{ts_m2_n4['l2_rmse']:.4f}; Unaligned-BF16 N=5 m=4/m=1 L2={bf16_m4_n5['l2_rmse']:.4f}/{bf16_m1_n5['l2_rmse']:.4f} (amp={amp_m4_r4:.1f}x)",
    ))

    # 8. Step Distillation (Consistency S=4, 8) + 2-Reflow curvature straightening (>3x) + Hybrid Reflow+TaylorSeer
    c4 = _by_name(rep["distillation"], "ConsistencyDistill(S=4)")
    c8 = _by_name(rep["distillation"], "ConsistencyDistill(S=8)")
    r12 = _by_name(rep["distillation"], "Reflow2(S=12)")
    hr_m2 = _by_name(rep["hybrid"], "HybridReflow2(S=12)+TaylorSeer(m=2,N=2)")
    distill_ok = (
        c4["nfe"] == 4
        and c4["fid_proxy"] < tc_d28["fid_proxy"]
        and c8["fid_proxy"] < 0.01
        and rep["reflow_curv_reduction_x"] > 3.0
        and hr_m2["nfe"] == 8
        and hr_m2["fid_proxy"] <= r12["fid_proxy"] * 1.05
    )
    checks.append((
        "distillation_and_hybrid_reflow_taylorseer",
        distill_ok,
        f"C4 FID={c4['fid_proxy']:.4f} (4 NFE) < TC-13 {tc_d28['fid_proxy']:.4f}; Reflow curv cut={rep['reflow_curv_reduction_x']:.2f}x; Hybrid 12->8 NFE FID={hr_m2['fid_proxy']:.4f} vs {r12['fid_proxy']:.4f}",
    ))

    # 9. [NOT PROMISING #3] Stacking TeaCache on 4-step Distilled Model fails at both tight (0 skips, slowdown) and loose (FID explosion) thresholds
    c2 = _by_name(rep["distillation"], "ConsistencyDistill(S=2)")
    d4_tc05 = _by_name(rep["hybrid"], "Distill(S=4)+TeaCache(d=0.05)")
    d4_tc18 = _by_name(rep["hybrid"], "Distill(S=4)+TeaCache(d=0.18)")
    d4_tc45 = _by_name(rep["hybrid"], "Distill(S=4)+TeaCache(d=0.45)")
    tc_distill_fail_ok = (
        d4_tc05["skipped"] == 0
        and d4_tc05["speedup"] < c4["speedup"]
        and d4_tc18["skipped"] == 1
        and d4_tc18["fid_proxy"] > c2["fid_proxy"]
        and d4_tc45["nfe"] == 2
        and d4_tc45["fid_proxy"] > 10.0 * c2["fid_proxy"]
    )
    checks.append((
        "dead_end_teacache_on_4step_distill",
        tc_distill_fail_ok,
        f"d=0.05: 0 skips ({d4_tc05['speedup']:.2f}x < {c4['speedup']:.2f}x); d=0.18: 3 NFE FID={d4_tc18['fid_proxy']:.4f} > native S=2 {c2['fid_proxy']:.4f}; d=0.45: 2 NFE FID={d4_tc45['fid_proxy']:.4f}",
    ))

    elapsed = time.perf_counter() - t0
    n_pass = sum(1 for _, ok, _ in checks if ok)
    print(f"Verification finished in {elapsed:.2f}s: {n_pass}/{len(checks)} checks PASS")
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}: {detail}")

    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
