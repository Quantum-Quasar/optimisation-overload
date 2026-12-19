"""Pytest suite for `MemTier-DecodeTCO` (`hbm3e-vs-lpddr5x-decode-roofline`)."""

from __future__ import annotations

import pathlib
import subprocess

import pytest

from sim import (
    ALL_MODELS,
    GDDR7_TIER,
    HBM3E_TIER,
    LPDDR5X_TIER,
    MODEL_7B,
    MODEL_70B,
    MODEL_405B,
    TPOT_SLO_MS,
    evaluate_decode_point,
    fleet_tco_savings_vs_hbm_only,
    run_benchmark_matrix,
    select_optimal_tier,
)


def test_roofline_ridge_points_and_bw_cost_ordering() -> None:
    """Verify exact ridge points and normalized $/TB/s-hr ordering across tiers."""
    assert HBM3E_TIER.ridge_point_flops_per_byte("fp16") == pytest.approx(281.25)
    assert HBM3E_TIER.ridge_point_flops_per_byte("fp8") == pytest.approx(562.5)
    assert GDDR7_TIER.ridge_point_flops_per_byte("fp8") == pytest.approx(800000.0 / 1800.0)
    assert LPDDR5X_TIER.ridge_point_flops_per_byte("fp8") == pytest.approx(312.5)

    assert LPDDR5X_TIER.cost_per_tbs_hour_usd() < GDDR7_TIER.cost_per_tbs_hour_usd()
    assert GDDR7_TIER.cost_per_tbs_hour_usd() < HBM3E_TIER.cost_per_tbs_hour_usd()


def test_quantization_bandwidth_multipliers() -> None:
    """Verify FP16 -> FP8 (2x), INT4 (4x), INT2 (8x) weight footprint reduction."""
    for model in ALL_MODELS:
        w16 = model.weight_bytes_gb("fp16")
        assert w16 / model.weight_bytes_gb("fp8") == pytest.approx(2.0)
        assert w16 / model.weight_bytes_gb("int4") == pytest.approx(4.0)
        assert w16 / model.weight_bytes_gb("int2") == pytest.approx(8.0)


def test_lpddr5x_wins_small_and_int2_interactive_regimes() -> None:
    """LPDDR5x delivers lowest $/M-tokens on 7B INT4 (B=1..64) and 70B INT2 (B=1) within 50ms SLO."""
    for model, quant, b in [
        (MODEL_7B, "int4", 1),
        (MODEL_7B, "int4", 16),
        (MODEL_7B, "int4", 64),
        (MODEL_70B, "int2", 1),
    ]:
        best, evals = select_optimal_tier(model, quant, batch_size=b, require_slo=True)
        assert best is not None
        assert best.tier_name == "LPDDR5x"
        assert best.tpot_ms <= TPOT_SLO_MS
        assert best.cost_per_m_tokens_usd < evals["GDDR7"].cost_per_m_tokens_usd
        assert best.cost_per_m_tokens_usd < evals["HBM3e"].cost_per_m_tokens_usd


def test_gddr7_wins_midtier_when_lpddr5x_hits_bandwidth_slo_wall() -> None:
    """GDDR7 takes over once LPDDR5x violates the 50ms TPOT SLO on 7B FP8/FP16 & 70B INT4/FP8."""
    for model, quant, b in [
        (MODEL_7B, "fp8", 64),
        (MODEL_7B, "fp16", 16),
        (MODEL_70B, "int4", 1),
        (MODEL_70B, "int4", 16),
        (MODEL_70B, "fp8", 32),
    ]:
        best, evals = select_optimal_tier(model, quant, batch_size=b, require_slo=True)
        assert best is not None
        assert best.tier_name == "GDDR7"
        assert not evals["LPDDR5x"].slo_compliant
        assert evals["GDDR7"].slo_compliant
        assert evals["GDDR7"].cost_per_m_tokens_usd < evals["HBM3e"].cost_per_m_tokens_usd


def test_hbm3e_wins_high_batch_and_405b_capacity_wall() -> None:
    """HBM3e wins 70B INT4 B=128 (lower TCO than PCIe-sharded GDDR7) and 405B batched (GDDR7 OOM)."""
    best_70b, evals_70b = select_optimal_tier(MODEL_70B, "int4", batch_size=128, require_slo=True)
    assert best_70b is not None and best_70b.tier_name == "HBM3e"
    assert evals_70b["HBM3e"].cost_per_m_tokens_usd < evals_70b["GDDR7"].cost_per_m_tokens_usd

    for quant, b in [("int4", 32), ("fp8", 64)]:
        best_405, evals_405 = select_optimal_tier(MODEL_405B, quant, batch_size=b, require_slo=True)
        assert best_405 is not None and best_405.tier_name == "HBM3e"
        assert not evals_405["GDDR7"].fits_node
        assert not evals_405["LPDDR5x"].slo_compliant


def test_offline_mode_flips_405b_to_lpddr5x() -> None:
    """When interactive 50ms TPOT SLO is relaxed (offline batch), LPDDR5x 256GB unified memory wins."""
    best_offline, evals = select_optimal_tier(MODEL_405B, "int4", batch_size=32, require_slo=False)
    assert best_offline is not None
    assert best_offline.tier_name == "LPDDR5x"
    assert best_offline.cost_per_m_tokens_usd < evals["HBM3e"].cost_per_m_tokens_usd


def test_determinism_and_fleet_tco_savings() -> None:
    """Simulator is bit-exact deterministic and achieves >=20% mean TCO savings vs HBM3e-only."""
    r1 = run_benchmark_matrix(seq_len=4096)
    r2 = run_benchmark_matrix(seq_len=4096)
    assert r1 == r2

    summary = fleet_tco_savings_vs_hbm_only(seq_len=4096)
    assert summary["mean_pct_savings_vs_hbm_only"] >= 20.0
    assert summary["max_pct_savings_vs_hbm_only"] >= 45.0


def test_lean4_proofs_compile() -> None:
    """Pure Lean 4 Init proofs compile with exit code 0."""
    root = pathlib.Path(__file__).resolve().parent
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(root / "proofs.lean")],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 failed:\n{proc.stdout}\n{proc.stderr}"
