"""Unit and co-design invariant tests for `multi-token-prediction-mtp-heads/`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import MTPCoDesignSim, analytical_expected_tokens, generate_mtp_decode_trace


def test_trace_determinism() -> None:
    t1 = generate_mtp_decode_trace(num_tokens=500, seed=19)
    t2 = generate_mtp_decode_trace(num_tokens=500, seed=19)
    assert t1 == t2
    assert len(t1) == 500


def test_analytical_expected_tokens_exact() -> None:
    # p = (0.8, 0.5) -> 1 + 0.8 + 0.8*0.5 = 2.2
    assert abs(analytical_expected_tokens((0.8, 0.5, 0.2, 0.1), 0) - 1.0) < 1e-12
    assert abs(analytical_expected_tokens((0.8, 0.5, 0.2, 0.1), 1) - 1.8) < 1e-12
    assert abs(analytical_expected_tokens((0.8, 0.5, 0.2, 0.1), 2) - 2.2) < 1e-12


def test_token_conservation_all_depths() -> None:
    trace = generate_mtp_decode_trace(num_tokens=2000, seed=7)
    sim = MTPCoDesignSim()
    for pol in (
        "NoMTP-Standard-AR-D0",
        "MTP-Static-D1",
        "MTP-CoDesign-Pareto-D2",
        "Adaptive-Confidence-MTP-Gate",
        "Ungated-Static-D3-Mixed",
        "DeepMTP-Static-D4",
    ):
        m = sim.run_policy(trace, pol)
        assert m.exact_token_conservation_ok


def test_d2_dominates_d4_pareto() -> None:
    trace = generate_mtp_decode_trace(num_tokens=4000, seed=42)
    sim = MTPCoDesignSim()
    m2 = sim.run_policy(trace, "MTP-CoDesign-Pareto-D2")
    m4 = sim.run_policy(trace, "DeepMTP-Static-D4")
    assert m2.net_decode_speedup > m4.net_decode_speedup
    assert m2.train_flops_overhead_pct < m4.train_flops_overhead_pct
    assert m2.lifetime_tco_reduction_pct > m4.lifetime_tco_reduction_pct


def test_confidence_gate_reduces_waste_and_boosts_speedup() -> None:
    trace = generate_mtp_decode_trace(num_tokens=4000, seed=42)
    sim = MTPCoDesignSim()
    m2 = sim.run_policy(trace, "MTP-CoDesign-Pareto-D2")
    mg = sim.run_policy(trace, "Adaptive-Confidence-MTP-Gate")
    assert mg.wasted_verify_ratio < m2.wasted_verify_ratio
    assert mg.net_decode_speedup > m2.net_decode_speedup
