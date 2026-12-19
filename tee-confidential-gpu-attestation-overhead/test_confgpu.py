"""Pytest suite for ConfGPU-BounceOpt (H100 CC / TDX PCIe bounce-buffer & batch amortization)."""

from __future__ import annotations

import pathlib
import re
import subprocess

from sim import (
    HardwareProfile,
    run_batch_amortization_sweep,
    simulate_serving_trace,
    theoretical_hiding_crossover_b_star,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def test_interior_hbm_compute_invariance() -> None:
    """Interior HBM3 compute time is identical across unencrypted and all CC modes."""
    for B in (1, 8, 32, 128):
        u = simulate_serving_trace("unencrypted", B)
        opt = simulate_serving_trace("confgpu_bounceopt", B)
        ns = simulate_serving_trace("naive_sync_cc", B)
        assert u.hbm_compute_ms == opt.hbm_compute_ms == ns.hbm_compute_ms


def test_analytical_and_empirical_crossover_match() -> None:
    """Analytical hiding crossover B*_theo matches empirical <5% overhead crossover B*=4."""
    res = run_batch_amortization_sweep()
    b_theo = theoretical_hiding_crossover_b_star()
    assert b_theo == 4
    assert res["b_star_5pct"] == 4
    assert res["b_star_2pct"] == 8
    assert res["naive_b_star_5pct"] is None


def test_overhead_monotone_decreasing_with_batch_size() -> None:
    """ConfGPU-BounceOpt overhead strictly decreases across batch sizes 1..128."""
    res = run_batch_amortization_sweep()
    overheads = [res["table"][B]["confgpu_bounceopt"].overhead_pct for B in res["batch_sizes"]]
    for prev, curr in zip(overheads, overheads[1:]):
        assert curr < prev, f"Expected monotone decreasing overhead, got {prev} -> {curr}"
    assert overheads[0] > 40.0  # B=1 is PCIe-encryption-bound
    assert overheads[-1] < 0.5  # B=128 is <0.5%


def test_double_buffer_strictly_dominates_naive_sync_and_single_buffer() -> None:
    """Double-buffered ConfGPU-BounceOpt beats both Naive Sync CC and Single-Buffer Async CC at every B."""
    res = run_batch_amortization_sweep()
    for B in res["batch_sizes"]:
        row = res["table"][B]
        assert row["confgpu_bounceopt"].mean_step_ms < row["single_buffer_async_cc"].mean_step_ms
        assert row["single_buffer_async_cc"].mean_step_ms < row["naive_sync_cc"].mean_step_ms
        assert row["naive_sync_cc"].mean_step_ms < row["frequent_reattest_cc"].mean_step_ms


def test_frequent_reattestation_tail_latency_blowup() -> None:
    """Frequent re-attestation causes severe p99 tail latency and >40% overhead even at B=128."""
    res = run_batch_amortization_sweep()
    for B in (1, 16, 64, 128):
        fr = res["table"][B]["frequent_reattest_cc"]
        opt = res["table"][B]["confgpu_bounceopt"]
        assert fr.overhead_pct > 50.0
        assert fr.p99_step_ms > opt.p99_step_ms + 25.0


def test_high_batch_throughput_parity() -> None:
    """At B=64, ConfGPU-BounceOpt retains >99.5% of unencrypted throughput while Naive Sync loses >28%."""
    res = run_batch_amortization_sweep()
    row = res["table"][64]
    u_tps = row["unencrypted"].throughput_sps
    opt_tps = row["confgpu_bounceopt"].throughput_sps
    ns_tps = row["naive_sync_cc"].throughput_sps
    assert opt_tps / u_tps > 0.995
    assert ns_tps / u_tps < 0.72


def test_deterministic_reproducibility() -> None:
    """Same seed produces identical metrics."""
    r1 = simulate_serving_trace("confgpu_bounceopt", 16, seed=123)
    r2 = simulate_serving_trace("confgpu_bounceopt", 16, seed=123)
    assert r1 == r2


def test_lean4_proofs_compile_clean_pure_init() -> None:
    """proofs.lean compiles with pure Lean 4 Init only (>=8 theorems, 0 sorry, 0 axioms, 0 Mathlib)."""
    lean_file = LAB_DIR / "proofs.lean"
    code = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))
    assert "import Mathlib" not in code
    assert re.search(r"\bsorry\b", code) is None
    assert re.search(r"\baxiom\b", code) is None
    theorems = re.findall(r"^\s*theorem\s+\w+", code, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(lean_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 failed:\n{proc.stdout}\n{proc.stderr}"
