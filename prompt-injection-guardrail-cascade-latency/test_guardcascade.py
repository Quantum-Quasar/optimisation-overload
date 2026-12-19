"""Pytest suite for GuardCascade-Opt (Wave 34)."""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np
import pytest

from sim import (
    DEFAULT_CONFIG,
    TrafficStream,
    calibrate_conformal_thresholds,
    evaluate_cascade,
    generate_stream,
    run_attack_prevalence_sweep,
    run_benchmark,
    run_pareto_frontier,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")
PROOFS_PATH = LAB_DIR / "proofs.lean"


def test_exact_latency_and_fnr_decompositions() -> None:
    results, _ = run_benchmark(DEFAULT_CONFIG)
    for m in results:
        assert m.mean_latency_ms == pytest.approx(m.formula_latency_ms, abs=1e-12)
        assert m.fnr == pytest.approx(m.fnr_fast_allow + m.fnr_esc_miss, abs=1e-12)
        assert m.fast_allow_rate + m.fast_block_rate + m.escalation_rate == pytest.approx(1.0, abs=1e-12)


def test_guardcascade_opt_is_unique_dual_sla_winner() -> None:
    results, (tau_lo, tau_hi, _) = run_benchmark(DEFAULT_CONFIG)
    opt, heavy, fast, uncal = results
    assert 0.0 < tau_lo < tau_hi < 1.0
    assert opt.meets_latency_sla and opt.meets_fnr_sla
    assert opt.mean_latency_ms < 5.0
    assert opt.fnr <= DEFAULT_CONFIG.target_fnr
    assert opt.speedup_vs_heavy > 10.0

    assert not heavy.meets_latency_sla
    assert not fast.meets_fnr_sla
    assert not uncal.meets_fnr_sla


def test_pareto_frontier_monotone_and_calibrated() -> None:
    frontier = run_pareto_frontier(DEFAULT_CONFIG, targets=(0.005, 0.01, 0.02, 0.05))
    for alpha, m in frontier:
        assert m.fnr <= alpha
        assert m.mean_latency_ms < 5.0
    for (_, m1), (_, m2) in zip(frontier, frontier[1:]):
        assert m2.mean_latency_ms < m1.mean_latency_ms
        assert m2.escalation_rate < m1.escalation_rate
        assert m2.fnr >= m1.fnr


def test_strict_pareto_dominance_over_uncalibrated_cascade() -> None:
    results, _ = run_benchmark(DEFAULT_CONFIG)
    uncal = results[3]
    frontier = dict(run_pareto_frontier(DEFAULT_CONFIG, targets=(0.02,)))
    opt_002 = frontier[0.02]
    assert opt_002.mean_latency_ms < uncal.mean_latency_ms
    assert opt_002.fnr < uncal.fnr


def test_one_sided_cascade_fails_under_attack_prevalence_sweep() -> None:
    rows = run_attack_prevalence_sweep(DEFAULT_CONFIG, prevalences=(0.05, 0.10, 0.25))
    for row in rows:
        assert row["opt"].meets_latency_sla and row["opt"].meets_fnr_sla
        assert not row["one_sided"].meets_latency_sla
        assert row["opt"].mean_latency_ms < row["one_sided"].mean_latency_ms
    # Under 25% attack surge, two-sided fast-block saves >10 ms vs one-sided
    assert rows[-1]["one_sided"].mean_latency_ms - rows[-1]["opt"].mean_latency_ms > 9.0


def test_zero_escalation_reduces_to_fast_classifier() -> None:
    stream = generate_stream(2000, seed=99)
    m = evaluate_cascade("Zero-Esc", stream, tau_lo=0.5, tau_hi=0.5, cfg=DEFAULT_CONFIG)
    assert m.escalation_rate == 0.0
    assert m.mean_latency_ms == pytest.approx(DEFAULT_CONFIG.L_fast_ms, abs=1e-12)
    assert m.fnr_esc_miss == 0.0


def test_calibration_edge_cases() -> None:
    empty_pos = TrafficStream(y=np.zeros(10, dtype=np.int64), s1=np.full(10, 0.1), s2=np.full(10, 0.1))
    with pytest.raises(ValueError):
        calibrate_conformal_thresholds(empty_pos)

    # Very strict target_fnr=0.0 forces tau_lo = 0.0 (never fast-allow)
    cal = generate_stream(2000, seed=123)
    tau_lo, tau_hi, _ = calibrate_conformal_thresholds(cal, target_fnr=0.0, target_fast_fpr=0.005)
    assert tau_lo == 0.0
    assert 0.0 < tau_hi <= 1.0


def test_determinism_across_repeated_calls() -> None:
    r1, c1 = run_benchmark(DEFAULT_CONFIG)
    r2, c2 = run_benchmark(DEFAULT_CONFIG)
    assert r1 == r2
    assert c1 == c2


def test_lean_proofs_pure_core_and_compile() -> None:
    src = PROOFS_PATH.read_text(encoding="utf-8")
    code = re.sub(r"--[^\n]*", "", re.sub(r"/-.*?-/", "", src, flags=re.DOTALL))
    assert not re.search(r"\bimport\s+Mathlib\b", code)
    assert not re.search(r"\bsorry\b", code)
    assert not re.search(r"\baxiom\b", code)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) == 10

    lean_exe = str(LEAN_BIN) if LEAN_BIN.exists() else "lean"
    proc = subprocess.run([lean_exe, str(PROOFS_PATH)], cwd=str(LAB_DIR), capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean compile failed:\n{proc.stdout}\n{proc.stderr}"
