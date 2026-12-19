"""Pytest suite for Griewank-Walther `Revolve` Optimal Binomial Activation Checkpointing
(`frontier-opt-r4-revolve-binomial-checkpoint`).
"""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np
import pytest

from sim import (
    NonlinearChainModel,
    beta,
    build_revolve_dp_table,
    revolve_closed_form_advances,
    run_benchmark_matrix,
    run_full_tape_baseline,
    run_revolve_schedule,
    run_uniform_bisect_schedule,
    run_uniform_segment_schedule,
    run_uniform_sqrt_budget_schedule,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def test_pascal_beta_recurrence_and_identities() -> None:
    """`beta(t, c) = C(t + c, c)` satisfies `beta(t, c) = beta(t-1, c) + beta(t, c-1)`."""
    for t in range(1, 10):
        for c in range(1, 10):
            assert beta(t, c) == beta(t - 1, c) + beta(t, c - 1)
            assert beta(t, c) > beta(t - 1, c)
            assert beta(t, c) > beta(t, c - 1)
    assert beta(0, 7) == 1
    assert beta(7, 0) == 1
    assert beta(4, 8) == 495


def test_dp_matches_closed_form_exhaustively() -> None:
    """Exact Revolve DP matches closed-form `t * L - beta(t - 1, c + 1)` on all L=1..96, c=1..12."""
    dp, _ = build_revolve_dp_table(max_l=96, max_c=12)
    for length in range(1, 97):
        for slots in range(1, 13):
            cf, _ = revolve_closed_form_advances(length, slots)
            assert int(dp[length, slots]) == cf


@pytest.mark.parametrize("num_layers,slots", [(16, 2), (37, 4), (64, 4), (128, 6), (256, 8)])
def test_exact_gradient_reconstruction_and_slot_limit(num_layers: int, slots: int) -> None:
    """All checkpoint schedules reconstruct exact FP64 gradients (<1e-12) and obey `slots` budget."""
    model = NonlinearChainModel(num_layers=num_layers, dim=8, seed=123 + num_layers)
    ref = run_full_tape_baseline(model)

    for fn in (
        run_revolve_schedule,
        run_uniform_bisect_schedule,
        run_uniform_segment_schedule,
        run_uniform_sqrt_budget_schedule,
    ):
        tr = fn(model, slots=slots)
        assert tr.peak_slots_used <= slots
        assert tr.youturns == num_layers
        assert np.max(np.abs(tr.grad_x0 - ref.grad_x0)) < 1e-12
        assert abs(tr.grad_w_norm - ref.grad_w_norm) < 1e-12
        assert abs(tr.loss - ref.loss) < 1e-12


def test_revolve_tape_matches_finite_difference_gradient() -> None:
    """Revolve reverse-mode gradient agrees with central finite differences to <1e-8."""
    model = NonlinearChainModel(num_layers=24, dim=5, seed=7)
    rev = run_revolve_schedule(model, slots=3)

    eps = 1e-6
    fd_grad = np.zeros_like(model.x0)
    for j in range(model.dim):
        x_plus = model.x0.copy()
        x_minus = model.x0.copy()
        x_plus[j] += eps
        x_minus[j] -= eps
        for i in range(model.num_layers):
            x_plus = model.step_forward(i, x_plus)
            x_minus = model.step_forward(i, x_minus)
        loss_p = 0.5 * float(np.sum((x_plus - model.target) ** 2))
        loss_m = 0.5 * float(np.sum((x_minus - model.target) ** 2))
        fd_grad[j] = (loss_p - loss_m) / (2.0 * eps)

    assert np.max(np.abs(rev.grad_x0 - fd_grad)) < 1e-8


def test_revolve_tape_advances_hit_exact_theoretical_lower_bound() -> None:
    """Actual tape execution of `run_revolve_schedule` hits `revolve_closed_form_advances` identically."""
    for num_layers, slots in [(16, 2), (32, 3), (64, 4), (100, 5), (256, 8), (512, 12)]:
        model = NonlinearChainModel(num_layers=num_layers, dim=4, seed=42)
        tr = run_revolve_schedule(model, slots=slots)
        cf, _ = revolve_closed_form_advances(num_layers, slots)
        assert tr.advances == cf


def test_revolve_strictly_dominates_uniform_baselines_at_scale() -> None:
    """Revolve eliminates >25% redundant forward passes vs Uniform-Sqrt and >40% vs Uniform-Bisect at L=1024."""
    rows = run_benchmark_matrix(
        regimes=((64, 4), (256, 8), (512, 12), (1024, 16), (1024, 32)), dim=4, seed=42
    )
    for r in rows:
        assert r.revolve_advances < r.uniform_bisect_advances
        assert r.revolve_advances < r.uniform_sqrt_advances
        assert r.revolve_advances < r.uniform_segment_advances

    r1024_16 = rows[3]
    r1024_32 = rows[4]
    assert r1024_16.eliminated_vs_bisect_pct > 40.0
    assert r1024_16.eliminated_vs_sqrt_pct > 30.0
    assert r1024_32.eliminated_vs_bisect_pct > 50.0
    assert r1024_32.eliminated_vs_sqrt_pct > 35.0


def test_extreme_slot_boundaries() -> None:
    """`c = 1` reduces to quadratic `L*(L-1)/2` advances; `c >= L` reaches minimal `L - 1` advances."""
    L = 16
    model = NonlinearChainModel(num_layers=L, dim=4, seed=11)
    tr_c1 = run_revolve_schedule(model, slots=1)
    tr_full = run_revolve_schedule(model, slots=L)
    assert tr_c1.advances == L * (L - 1) // 2
    assert tr_full.advances == L - 1


def test_lean_proofs_pure_init_and_compile() -> None:
    """`proofs.lean` compiles cleanly with pure Init (>=10 theorems, 0 Mathlib/sorry/axiom)."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in text
    assert not re.search(r"\bsorry\b", text)
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", text, re.MULTILINE)
    assert len(theorems) >= 10

    proc = subprocess.run([str(LEAN_BIN), str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed: {proc.stderr}"
