"""Pytest suite for the Lean 4 Formally Verified Redundant-Computation & Algebraic CSE Engine."""

from pathlib import Path
import re
import subprocess

import numpy as np
import pytest

import sim

ROOT = Path(__file__).resolve().parent
PROOFS_FILE = ROOT / "proofs.lean"
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def test_lean4_proofs_compile_pure_init() -> None:
    src = PROOFS_FILE.read_text(encoding="utf-8")
    stripped = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    stripped = re.sub(r"--.*", "", stripped)

    assert not re.search(r"\bimport\s+Mathlib\b", stripped)
    assert not re.search(r"\bsorry\b", stripped)
    assert not re.search(r"^\s*axiom\b", stripped, flags=re.MULTILINE)

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", stripped, flags=re.MULTILINE)
    assert len(theorems) >= 12

    proc = subprocess.run(
        [str(LEAN_BIN), str(PROOFS_FILE)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_elim_zero_one_sound_and_cost_reduction() -> None:
    expr = sim.add(
        sim.mul(sim.var("x"), sim.const(1.0)),
        sim.add(sim.mul(sim.var("y"), sim.const(0.0)), sim.sub(sim.var("z"), sim.var("z"))),
    )
    opt, raw_cost, opt_cost = sim.optimize_expr(expr)
    assert opt == sim.var("x")
    assert raw_cost == 7
    assert opt_cost == 0

    env = {"x": 13.5, "y": -42.0, "z": 7.25}
    assert sim.eval_expr(opt, env) == pytest.approx(sim.eval_expr(expr, env), abs=1e-15)


def test_factor_dist_sound_and_cost_reduction() -> None:
    expr = sim.sub(sim.mul(sim.var("a"), sim.var("b")), sim.mul(sim.var("a"), sim.var("c")))
    opt, raw_cost, opt_cost = sim.optimize_expr(expr)
    assert raw_cost == 5
    assert opt_cost == 3
    assert opt_cost < raw_cost

    env = {"a": 17.0, "b": 9.0, "c": 4.0}
    assert sim.eval_expr(opt, env) == sim.eval_expr(expr, env)


def test_sample_kernel_graph_lean_parity() -> None:
    proj = sim.add(sim.mul(sim.var("v0"), sim.var("v1")), sim.mul(sim.var("v0"), sim.var("v2")))
    sample = sim.add(sim.add(proj, sim.const(0.0)), sim.mul(proj, sim.const(1.0)))

    opt, raw_cost, opt_cost = sim.optimize_expr(sample)
    assert raw_cost == 14
    assert opt_cost == 4

    rng = np.random.default_rng(7)
    for _ in range(30):
        env = {k: float(rng.integers(-100, 101)) for k in ("v0", "v1", "v2")}
        assert sim.eval_expr(opt, env) == sim.eval_expr(sample, env)


def test_attention_qk_rope_kernel() -> None:
    res = sim.bench_attention_qk_rope()
    assert res.flop_reduction_pct == pytest.approx(37.5, abs=1e-9)
    assert res.speedup_flops_x == pytest.approx(1.6, abs=1e-9)
    assert res.max_abs_err_fp64 < 1e-13


def test_rmsnorm_linear_absorb_kernel() -> None:
    res = sim.bench_rmsnorm_linear()
    assert res.flop_reduction_pct > 16.0
    assert res.optimized_flops < res.baseline_flops
    assert res.max_abs_err_fp64 < 1e-13


def test_swiglu_cse_dist_kernel() -> None:
    res = sim.bench_swiglu_cse_dist()
    assert res.flop_reduction_pct > 49.0
    assert res.speedup_flops_x > 1.99
    assert res.max_abs_err_fp64 < 1e-13


def test_strassen_2x2_block_kernel() -> None:
    res = sim.bench_strassen_2x2(block_dim=128)
    assert res.flop_reduction_pct > 11.5
    assert res.optimized_flops < res.baseline_flops
    assert res.max_abs_err_fp64 < 1e-13


def test_online_softmax_cse_kernel() -> None:
    res = sim.bench_online_softmax_cse()
    assert res.flop_reduction_pct > 75.0
    assert res.speedup_flops_x > 4.0
    assert res.max_abs_err_fp64 < 1e-13


def test_graveyard_diagnostics_and_determinism() -> None:
    r1 = sim.run_all_benchmarks()
    r2 = sim.run_all_benchmarks()
    assert r1 == r2

    diag = r1["diagnostics"]
    assert diag["fp32_dist_cancellation_diff"] > 0.1
    assert diag["strassen_d4_opt_over_base_flops"] > 1.05
    assert diag["chain_matmul_left_over_right_x"] == pytest.approx(16.5, abs=1e-9)
