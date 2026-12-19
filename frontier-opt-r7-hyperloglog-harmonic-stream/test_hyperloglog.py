"""Pytest suite for Flajolet HyperLogLog & HLL++ (Phase 2 Round 7)."""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np
import pytest

from sim import (
    HyperLogLog,
    exact_rho_64,
    run_cardinality_sweep,
    run_precision_rse_benchmark,
    verify_distributed_shard_mergeability,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")
PROOFS_PATH = LAB_DIR / "proofs.lean"


def test_hll_register_monoid_laws_empirically() -> None:
    a = HyperLogLog(precision=10, seed=7)
    b = HyperLogLog(precision=10, seed=7)
    c = HyperLogLog(precision=10, seed=7)
    zero = HyperLogLog(precision=10, seed=7)

    a.add_batch(np.arange(0, 5000, dtype=np.uint64))
    b.add_batch(np.arange(2500, 7500, dtype=np.uint64))
    c.add_batch(np.arange(6000, 11000, dtype=np.uint64))

    # Commutativity
    assert np.array_equal(a.merge(b).registers, b.merge(a).registers)
    # Associativity
    assert np.array_equal(a.merge(b).merge(c).registers, a.merge(b.merge(c)).registers)
    # Idempotence (duplicate shard never double-counts)
    assert np.array_equal(a.merge(a).registers, a.registers)
    # Identity
    assert np.array_equal(zero.merge(a).registers, a.registers)
    assert np.array_equal(a.merge(zero).registers, a.registers)


def test_distributed_8_shard_merge_exact_parity() -> None:
    dm = verify_distributed_shard_mergeability()
    assert dm["max_reg_diff_vs_single"] == 0.0
    assert dm["max_reg_diff_fwd_vs_rev"] == 0.0
    assert dm["rel_error"] < 0.05


def test_harmonic_mean_beats_geometric_and_arithmetic_loglog() -> None:
    rows = run_precision_rse_benchmark(precisions=(8, 10, 11), n_distinct=50_000, n_trials=40)
    for r in rows:
        assert r.hll_rse < r.loglog_geom_rse
        assert r.hll_rse * 100.0 < r.loglog_arith_rse
        assert 0.70 <= r.hll_rse / r.theoretical_hll_rse <= 1.30


def test_linear_counting_fixes_small_range_bias() -> None:
    rows = run_cardinality_sweep(cardinalities=(100, 1_000, 100_000), precision=11)
    assert rows[0].pp_rel_err < 0.10 and rows[0].raw_rel_err > 10.0
    assert rows[1].pp_rel_err < 0.05 and rows[1].raw_rel_err > 0.50
    assert rows[2].pp_rel_err < 0.05


def test_duplicate_invariance_on_heavy_repeat_stream() -> None:
    uniq = np.arange(20_000, dtype=np.uint64)
    repeated = np.tile(uniq, 5)
    h1 = HyperLogLog(precision=11, seed=99)
    h2 = HyperLogLog(precision=11, seed=99)
    h1.add_batch(uniq)
    h2.add_batch(repeated)
    assert np.array_equal(h1.registers, h2.registers)
    assert h1.estimate() == h2.estimate()


def test_exact_rho_and_input_validation() -> None:
    assert int(exact_rho_64(np.array([0], dtype=np.uint64), 53)[0]) == 54
    assert int(exact_rho_64(np.array([1 << 52], dtype=np.uint64), 53)[0]) == 1
    with pytest.raises(ValueError):
        HyperLogLog(precision=3)
    with pytest.raises(ValueError):
        HyperLogLog(precision=10).merge(HyperLogLog(precision=11))


def test_lean_proofs_pure_core_and_compile() -> None:
    src = PROOFS_PATH.read_text(encoding="utf-8")
    code = re.sub(r"--[^\n]*", "", re.sub(r"/-.*?-/", "", src, flags=re.DOTALL))
    assert not re.search(r"\bimport\s+Mathlib\b", code)
    assert not re.search(r"\bsorry\b", code)
    assert not re.search(r"\baxiom\b", code)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) == 12

    lean_exe = str(LEAN_BIN) if LEAN_BIN.exists() else "lean"
    proc = subprocess.run([lean_exe, str(PROOFS_PATH)], cwd=str(LAB_DIR), capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean compile failed:\n{proc.stdout}\n{proc.stderr}"
