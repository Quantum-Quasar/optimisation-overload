"""Pytest suite for the Lean 4 Grand Compositional 6-Pass Verified Pipeline."""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np

import sim
from sim import Add, Const, Fma, Ite, Mul, Shl, Var

LEAN_BIN = "/home/spark/.elan/bin/lean"
LAB_DIR = pathlib.Path(__file__).resolve().parent


def test_pass1_const_fold_identities() -> None:
    e = Add(Mul(Var(0), Const(1)), Mul(Var(1), Const(0)))
    opt = sim.pass1_const_fold(e)
    assert opt == Var(0)
    assert sim.cost_expr(opt) == 0 < sim.cost_expr(e)
    assert sim.eval_expr(opt, [42, 99]) == sim.eval_expr(e, [42, 99])


def test_pass2_strength_reduce_var2_and_pow2() -> None:
    e1 = Mul(Var(0), Const(2))
    e2 = Mul(Add(Var(0), Var(1)), Const(8))
    o1 = sim.pass2_strength_reduce(e1)
    o2 = sim.pass2_strength_reduce(e2)
    assert o1 == Add(Var(0), Var(0))
    assert o2 == Shl(Add(Var(0), Var(1)), 3)
    assert sim.cost_expr(o1) == 1 < sim.cost_expr(e1)
    assert sim.cost_expr(o2) == 2 < sim.cost_expr(e2)
    for env in ([7, -3], [0, 5], [-11, 13]):
        assert sim.eval_expr(o1, env) == sim.eval_expr(e1, env)
        assert sim.eval_expr(o2, env) == sim.eval_expr(e2, env)


def test_pass3_distributive_factoring_halves_muls() -> None:
    e = Add(Mul(Var(0), Var(2)), Mul(Var(1), Var(2)))
    opt = sim.pass3_factor(e)
    assert opt == Mul(Add(Var(0), Var(1)), Var(2))
    assert sim.count_muls(opt) == 1
    assert sim.count_muls(e) == 2
    assert sim.eval_expr(opt, [3, 5, 7]) == sim.eval_expr(e, [3, 5, 7])


def test_pass4_diagonal_scale_cancellation() -> None:
    e = Mul(Mul(Var(0), Const(-1)), Mul(Const(-1), Var(1)))
    opt = sim.pass4_scale_cancel(e)
    assert opt == Mul(Var(0), Var(1))
    assert sim.cost_expr(opt) == 4 < sim.cost_expr(e) == 12
    assert sim.eval_expr(opt, [17, -23]) == sim.eval_expr(e, [17, -23])


def test_pass5_dead_code_and_identical_branch_elimination() -> None:
    e1 = Ite(Const(1), Var(0), Mul(Var(1), Var(2)))
    e2 = Ite(Var(3), Add(Var(0), Var(1)), Add(Var(0), Var(1)))
    assert sim.pass5_dce(e1) == Var(0)
    assert sim.pass5_dce(e2) == Add(Var(0), Var(1))
    # Idempotence: pass5(pass5(e)) == pass5(e)
    assert sim.pass5_dce(sim.pass5_dce(e2)) == sim.pass5_dce(e2)


def test_pass6_horner_and_fma_canonicalization() -> None:
    # ((a*x)*x) + (b*x + c) -> FMA(FMA(a, x, b), x, c)
    e = Add(Mul(Mul(Var(0), Var(3)), Var(3)), Add(Mul(Var(1), Var(3)), Var(2)))
    opt = sim.pass6_fma_horner(e)
    assert opt == Fma(Fma(Var(0), Var(3), Var(1)), Var(3), Var(2))
    assert sim.cost_expr(opt) == 8 < sim.cost_expr(e) == 14
    for env in ([2, 3, 5, 7], [-4, 1, -9, 3]):
        assert sim.eval_expr(opt, env) == sim.eval_expr(e, env)


def test_full_6pass_composition_on_concrete_neural_kernels() -> None:
    k1 = sim.make_kernel_smoothquant()
    k2 = sim.make_kernel_horner_poly()
    o1 = sim.run_pipeline(k1)
    o2 = sim.run_pipeline(k2)
    assert sim.cost_expr(k1) == 37 and sim.cost_expr(o1) == 6
    assert sim.cost_expr(k2) == 19 and sim.cost_expr(o2) == 8
    rng = np.random.default_rng(99)
    for _ in range(50):
        env = rng.integers(-100, 101, size=8).tolist()
        assert sim.eval_expr(k1, env) == sim.eval_expr(o1, env)
        assert sim.eval_expr(k2, env) == sim.eval_expr(o2, env)


def test_randomized_differential_fuzzing_1000_exprs() -> None:
    res = sim.run_fuzz_and_cost_benchmark(n_exprs=1000, n_envs=10)
    assert res["semantic_mismatches"] == 0
    assert res["cost_monotonicity_violations"] == 0
    assert res["cost_collapse_x"] > 3.0
    assert res["mul_collapse_x"] > 3.5


def test_phase_ordering_and_graveyard_probes() -> None:
    g = sim.probe_graveyard_failures()
    assert g["G1_float64_reassociation_cancellation"]["abs_err"] == 1.0
    assert g["G2_phase_ordering_trap"]["factor_then_strength_cost"] == 2
    assert g["G2_phase_ordering_trap"]["strength_then_factor_cost"] == 3
    assert g["G3_unverified_heuristic_silent_bug"]["abs_err"] == 56


def test_lean4_proofs_pure_init_20plus_theorems_zero_warnings() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    src = re.sub(r"/-.*?-/", "", lean_file.read_text(encoding="utf-8"), flags=re.S)
    assert not re.search(r"(?m)^\s*import\s+Mathlib", src)
    assert not re.search(r"(?m)^[^/-]*\bsorry\b", src)
    assert not re.search(r"(?m)^\s*axiom\b", src)
    assert len(re.findall(r"(?m)^theorem\s+(\w+)", src)) >= 20
    res = subprocess.run([LEAN_BIN, str(lean_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert res.stderr.strip() == ""
