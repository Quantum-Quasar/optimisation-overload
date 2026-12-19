"""Pytest suite for Log-Domain & Anderson-Accelerated Sinkhorn OT (`frontier-opt-r4-sinkhorn-logdomain-ot-moe`)."""

from __future__ import annotations

import math
import pathlib
import subprocess

import numpy as np
import pytest

from sim import (
    anderson_log_sinkhorn,
    generate_moe_router_logits,
    log_domain_sinkhorn,
    logsumexp_axis,
    naive_multiplicative_sinkhorn,
    run_benchmark_suite,
)


def test_logsumexp_shift_invariance_exact() -> None:
    """LSE(x + c) = LSE(x) + c holds to machine precision even at c = +/- 1000."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((16, 8))
    for shift in (-1000.0, -50.0, 50.0, 1000.0):
        lhs = logsumexp_axis(x + shift, axis=1)
        rhs = logsumexp_axis(x, axis=1) + shift
        assert np.isfinite(lhs).all()
        assert np.max(np.abs(lhs - rhs)) < 1e-11


def test_naive_multiplicative_underflows_at_small_eps() -> None:
    """Naive multiplicative Sinkhorn crashes with NaN/underflow at eps=0.005 while log-domain stays finite."""
    S = generate_moe_router_logits(T=128, E=16, seed=42)
    P_naive, r_naive = naive_multiplicative_sinkhorn(S, eps=0.005, tol=1e-6, max_iter=500)
    P_log, r_log = log_domain_sinkhorn(S, eps=0.005, tol=1e-6, max_iter=500)
    P_aa, r_aa = anderson_log_sinkhorn(S, eps=0.005, tol=1e-6, max_iter=500)

    assert r_naive.failed_nan and np.isnan(P_naive).all()
    assert not r_log.failed_nan and np.isfinite(P_log).all()
    assert not r_aa.failed_nan and np.isfinite(P_aa).all()
    assert r_aa.marginal_err < r_log.marginal_err


def test_doubly_stochastic_moe_balance_exact() -> None:
    """Converged AA-LogSinkhorn routing plan enforces exact token=1 and expert=T/E marginals."""
    S = generate_moe_router_logits(T=128, E=16, seed=42)
    P_aa, r_aa = anderson_log_sinkhorn(S, eps=0.05, tol=1e-6, max_iter=1000)
    assert r_aa.converged
    assert r_aa.marginal_err <= 1e-6
    assert np.all(P_aa >= 0.0)
    assert np.max(np.abs(np.sum(P_aa, axis=1) - 1.0)) <= 1e-6
    assert np.max(np.abs(np.sum(P_aa, axis=0) - (128.0 / 16.0))) <= 1e-6
    assert float(np.sum(P_aa)) == pytest.approx(128.0, abs=1e-5)


def test_anderson_matches_log_sinkhorn_solution_with_large_speedup() -> None:
    """AA-LogSinkhorn converges to the exact same OT plan as Log-Sinkhorn in 3x–6x fewer iterations."""
    S = generate_moe_router_logits(T=128, E=16, seed=42)
    for eps, min_speedup in [(0.20, 2.5), (0.10, 3.0), (0.05, 5.0)]:
        P_log, r_log = log_domain_sinkhorn(S, eps=eps, tol=1e-6, max_iter=2000)
        P_aa, r_aa = anderson_log_sinkhorn(S, eps=eps, tol=1e-6, max_iter=2000)
        assert r_log.converged and r_aa.converged
        assert np.max(np.abs(P_log - P_aa)) < 1e-5
        assert r_log.iterations / r_aa.iterations >= min_speedup
        assert r_log.total_flops / r_aa.total_flops >= min_speedup * 0.90


def test_anderson_solves_stiff_eps_002_where_plain_sinkhorn_stalls() -> None:
    """At stiff temperature eps=0.02, AA-LogSinkhorn converges in <350 iters while plain Sinkhorn stalls."""
    S = generate_moe_router_logits(T=128, E=16, seed=42)
    _, r_log = log_domain_sinkhorn(S, eps=0.02, tol=1e-6, max_iter=2000)
    _, r_aa = anderson_log_sinkhorn(S, eps=0.02, tol=1e-6, max_iter=2000)
    assert not r_log.converged
    assert r_aa.converged and r_aa.iterations < 350 and r_aa.marginal_err <= 1e-6


def test_determinism_of_benchmark_suite() -> None:
    """Benchmark suite is bit-exact deterministic across repeated runs."""
    r1 = run_benchmark_suite(T=64, E=8, seed=123)
    r2 = run_benchmark_suite(T=64, E=8, seed=123)
    assert len(r1) == len(r2)
    for a, b in zip(r1, r2):
        assert a["eps"] == b["eps"]
        assert a["naive"] == b["naive"]
        assert a["log"] == b["log"]
        assert a["aa"] == b["aa"]
        assert a["iter_speedup_x"] == b["iter_speedup_x"]
        assert a["flop_speedup_x"] == b["flop_speedup_x"]
        da, db = float(a["max_plan_diff"]), float(b["max_plan_diff"])
        assert (math.isnan(da) and math.isnan(db)) or da == db


def test_lean4_proofs_compile() -> None:
    """Pure Lean 4 Init proofs compile cleanly with exit code 0."""
    root = pathlib.Path(__file__).resolve().parent
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(root / "proofs.lean")],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 failed:\n{proc.stdout}\n{proc.stderr}"
