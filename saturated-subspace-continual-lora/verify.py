#!/usr/bin/env python3
"""
Deterministic Verification Entrypoint for `saturated-subspace-continual-lora/`
Wave 26 (Loop 2/15, 2028+ Frontier #6).

Checks:
  1. Pure Lean 4.36.0 core formal proofs (`proofs.lean`, 0 sorry, 0 custom axioms, >= 12 theorems).
  2. Exact FP64 mathematical invariants (disjoint-circuit orthogonality, DGKS null-space
     invariance < 1e-13, Eckart-Young spectral energy retention certification).
  3. Single-matrix saturation crossover at K=28 (NullSpace-SpectralReclaim M=1 vs
     Dense-OrthoGS-Saturated).
  4. Full saturated-subspace continual LoRA merging at K=100 (K*r = 6.25*d) and
     K=128 (K*r = 8.00*d) across:
       - Novel Alg 1: `CircuitRouted-SparseLoRA-Bank`
       - Novel Alg 1+2: `CircuitRouted-SparseLoRA-Bank + NullSpace-SpectralReclaim`
       - Novel Alg 2 standalone: `NullSpace-SpectralReclaim (M=1)`
       - Strong Baseline: `Dense-OrthoMoE-LoRA` (Wave 18)
       - Dead End 1: `Dense-OrthoGS-Saturated`
       - Dead End 2: `Naive-Linear-TaskArith`
       - Dead End 3: `Blind-FixedRank1 (M=1)`
       - Dead End 4: `Unprotected-Circuit-Sum`
  5. Honest `breaks_at` stress test: isotropic flat-spectrum tasks at K=100 where
     SpectralReclaim gracefully sets r_eff = r = 8 without unsafe truncation.

No fragile wall-clock assertions. Exits 0 on PASS.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from saturated_lora_sim import (
    CircuitRoutedSparseLoRABank,
    ContinualCircuitBenchmark,
    EvalReport,
    dgks_orthonormalize,
    project_nullspace_right,
    run_blind_fixed_rank1,
    run_dense_ortho_gs_saturated,
    run_dense_orthomoe_baseline,
    run_naive_linear_avg,
    run_single_matrix_spectral_reclaim,
    run_unprotected_circuit_merge,
    svd_energy_truncate,
)


def verify_lean_proofs() -> None:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    text = proofs_path.read_text(encoding="utf-8")

    # Ensure zero sorry and zero custom axioms
    for forbidden in ["\nsorry", " sorry", "axiom "]:
        assert forbidden not in text, f"Forbidden token {forbidden!r} in proofs.lean"
    assert "import Mathlib" not in text, "proofs.lean must use pure Lean 4 Init core only"

    theorem_count = sum(
        1 for line in text.splitlines() if line.lstrip().startswith("theorem ")
    )
    assert theorem_count >= 12, f"Expected >= 12 theorems, found {theorem_count}"

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if lean_bin:
        res = subprocess.run(
            [lean_bin, str(proofs_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Lean verification failed:\n{res.stdout}\n{res.stderr}"
        print(f"[PASS] Lean 4 verification ({lean_bin}): {theorem_count} theorems, 0 sorry, 0 custom axioms")
    else:
        print(f"[SKIP] lean binary not on PATH; static check passed ({theorem_count} theorems)")


def verify_fp64_primitives() -> None:
    rng = np.random.default_rng(123)
    A = rng.standard_normal((128, 16))
    Q1 = dgks_orthonormalize(A[:, :8])
    Q2 = dgks_orthonormalize(A[:, 8:], existing_Q=Q1)
    ortho_err = float(np.max(np.abs(Q1.T @ Q2)))
    norm_err = float(np.max(np.abs(Q2.T @ Q2 - np.eye(8))))
    assert ortho_err < 1e-13, f"DGKS cross-orthogonality error {ortho_err}"
    assert norm_err < 1e-13, f"DGKS self-orthonormality error {norm_err}"

    W = rng.standard_normal((64, 128))
    W_perp = project_nullspace_right(W, Q1)
    null_err = float(np.max(np.abs(W_perp @ Q1)))
    assert null_err < 1e-13, f"Null-space projection error {null_err}"

    # Eckart-Young spectral truncation bound check
    U = dgks_orthonormalize(rng.standard_normal((64, 8)))
    V = dgks_orthonormalize(rng.standard_normal((128, 8)))
    s = np.array([3.2, 2.9, 2.6, 2.4, 0.06, 0.06, 0.06, 0.06])
    W_spec = (U * s) @ V.T
    W_tr, _, r_eff, energy_ret = svd_energy_truncate(W_spec, eps_spec=0.02, max_rank=8)
    assert r_eff == 4, f"Expected r_eff=4, got {r_eff}"
    assert energy_ret >= 0.98, f"Expected energy_ret >= 0.98, got {energy_ret}"
    tail_ratio = float(np.linalg.norm(W_spec - W_tr, "fro") ** 2 / np.linalg.norm(W_spec, "fro") ** 2)
    assert tail_ratio <= 0.02 + 1e-12, f"Tail energy ratio {tail_ratio} > 0.02"

    print(
        f"[PASS] FP64 primitives: DGKS ortho={ortho_err:.2e}, null_proj={null_err:.2e}, "
        f"SVD reclaim r_eff={r_eff}, energy_ret={energy_ret*100:.2f}%"
    )


def print_table(title: str, reports: list[EvalReport]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Method':36s} | {'AvgAcc':>7s} | {'BaseAcc':>7s} | {'BWT':>7s} | "
        f"{'MaxF':>6s} | {'BDrift':>8s} | {'PDrift':>8s} | {'Banks':>5s} | "
        f"{'Floats':>7s} | {'FLOPs':>6s} | {'Rtr':>6s} | {'r_eff':>5s} | {'Sat':>3s}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        print(
            f"{r.method:36s} | {r.avg_acc*100:6.2f}% | {r.base_acc*100:6.2f}% | "
            f"{r.bwt*100:+6.2f}% | {r.max_forgetting*100:5.2f}% | "
            f"{r.base_max_abs_drift:8.2e} | {r.prior_max_abs_drift:8.2e} | "
            f"{r.num_banks:5d} | {r.param_floats:7d} | {r.active_flops_per_token:6d} | "
            f"{r.router_acc*100:5.1f}% | {r.avg_effective_rank:5.2f} | {r.saturated_tasks:3d}"
        )


def main() -> int:
    verify_lean_proofs()
    verify_fp64_primitives()

    bench = ContinualCircuitBenchmark(seed=42)

    # 1. Single-matrix spectral reclamation crossover at K=28 (K*r = 224 = 1.75*d)
    tasks_28 = bench.generate_tasks(28)
    r28_sr = run_single_matrix_spectral_reclaim(bench, tasks_28)
    r28_gs = run_dense_ortho_gs_saturated(bench, tasks_28)
    r28_cr_sr = CircuitRoutedSparseLoRABank(bench, use_spectral_reclaim=True).evaluate(
        tasks_28, "Alg1+2: CircuitRouted+SpecReclaim"
    )
    print_table("K=28 Single-Matrix Spectral Reclaim Crossover (K*r=224 = 1.75x d)", [r28_cr_sr, r28_sr, r28_gs])

    assert r28_sr.saturated_tasks == 0, f"Expected 0 saturated at K=28 for SpectralReclaim M=1, got {r28_sr.saturated_tasks}"
    assert r28_gs.saturated_tasks >= 12, f"Expected >=12 saturated at K=28 for Dense GS, got {r28_gs.saturated_tasks}"
    assert r28_sr.avg_acc - r28_gs.avg_acc >= 0.25, "SpectralReclaim M=1 must beat Dense GS by >= 25 pp at K=28"
    assert r28_sr.base_max_abs_drift < 1e-13
    assert r28_sr.prior_max_abs_drift < 1e-13

    # 2. Primary Frontier Sweep: K=100 (K*r = 800 = 6.25*d) and K=128 (K*r = 1024 = 8.00*d)
    for K in [100, 128]:
        tasks = bench.generate_tasks(K)
        r_cr = CircuitRoutedSparseLoRABank(bench, use_spectral_reclaim=False).evaluate(
            tasks, "Alg1: CircuitRouted-Sparse"
        )
        r_cr_sr = CircuitRoutedSparseLoRABank(bench, use_spectral_reclaim=True).evaluate(
            tasks, "Alg1+2: CircuitRouted+SpecReclaim"
        )
        r_sr_m1 = run_single_matrix_spectral_reclaim(bench, tasks)
        r_dense_moe = run_dense_orthomoe_baseline(bench, tasks)
        r_gs_sat = run_dense_ortho_gs_saturated(bench, tasks)
        r_lin = run_naive_linear_avg(bench, tasks)
        r_r1 = run_blind_fixed_rank1(bench, tasks)
        r_unp = run_unprotected_circuit_merge(bench, tasks)

        print_table(
            f"K={K} Saturated Subspace Regime (K*r={K*bench.rank} = {K*bench.rank/bench.d:.2f}x d)",
            [r_cr, r_cr_sr, r_sr_m1, r_dense_moe, r_gs_sat, r_lin, r_r1, r_unp],
        )

        # Novel Algorithm 1 gates
        assert r_cr.avg_acc >= 0.995, f"Alg1 K={K} avg_acc={r_cr.avg_acc}"
        assert r_cr.base_acc == 1.0, f"Alg1 K={K} base_acc={r_cr.base_acc}"
        assert r_cr.max_forgetting == 0.0, f"Alg1 K={K} max_forgetting={r_cr.max_forgetting}"
        assert r_cr.base_max_abs_drift < 1e-13
        assert r_cr.prior_max_abs_drift < 1e-13
        assert r_cr.router_acc == 1.0
        assert r_cr.active_flops_per_token * 4 == r_dense_moe.active_flops_per_token

        # Novel Algorithm 1+2 composed gates
        assert r_cr_sr.avg_acc >= 0.995, f"Alg1+2 K={K} avg_acc={r_cr_sr.avg_acc}"
        assert r_cr_sr.base_acc == 1.0, f"Alg1+2 K={K} base_acc={r_cr_sr.base_acc}"
        assert r_cr_sr.max_forgetting == 0.0, f"Alg1+2 K={K} max_forgetting={r_cr_sr.max_forgetting}"
        assert r_cr_sr.base_max_abs_drift < 1e-13
        assert r_cr_sr.prior_max_abs_drift < 1e-13
        assert r_cr_sr.router_acc == 1.0
        assert r_cr_sr.avg_effective_rank == 4.0
        assert r_cr_sr.param_floats < r_dense_moe.param_floats * 0.60, (
            f"Alg1+2 must cut parameter memory >= 40% vs Dense-OrthoMoE: "
            f"{r_cr_sr.param_floats} vs {r_dense_moe.param_floats}"
        )
        assert r_cr_sr.active_flops_per_token * 4 == r_dense_moe.active_flops_per_token

        # Falsification gates for all 4 dead ends
        assert r_gs_sat.avg_acc < 0.45 and r_gs_sat.saturated_tasks >= K - 16, "DeadEnd1 must collapse"
        assert r_lin.avg_acc < 0.50 and r_lin.max_forgetting >= 0.80, "DeadEnd2 must collapse"
        assert r_r1.avg_acc < 0.55, "DeadEnd3 must collapse"
        if K == 128:
            assert r_r1.saturated_tasks >= 12, "DeadEnd3 must also saturate at K=128 > d - r0"
        assert r_unp.base_acc == 0.0 and r_unp.base_max_abs_drift > 2.0, "DeadEnd4 must destroy base acc"

    # 3. Honest breaks_at check: Isotropic flat spectrum at K=100
    bench_iso = ContinualCircuitBenchmark(seed=42, isotropic_spectrum=True)
    tasks_iso = bench_iso.generate_tasks(100)
    r_iso = CircuitRoutedSparseLoRABank(bench_iso, use_spectral_reclaim=True).evaluate(
        tasks_iso, "IsoFallback: CircuitRouted+SpecReclaim"
    )
    print_table("Isotropic Flat-Spectrum Fallback Stress Test (K=100)", [r_iso])
    assert r_iso.avg_effective_rank == 8.0, f"Isotropic fallback must keep r_eff=8.0, got {r_iso.avg_effective_rank}"
    assert r_iso.avg_acc >= 0.995 and r_iso.base_acc == 1.0 and r_iso.router_acc == 1.0

    print("\nALL VERIFICATION GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
