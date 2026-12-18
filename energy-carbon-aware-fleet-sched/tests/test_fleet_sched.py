"""Unit, parity, and falsification tests for `energy-carbon-aware-fleet-sched/`."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from grid_traces import REGION_INDEX, REGION_NAMES, RTT_MS_MATRIX, generate_grid_trace
from schedulers import (
    FP32_ADAMW_10G_SPEC,
    INT8_MUON_100G_SPEC,
    InferenceClusterSpec,
    embodied_wait_breakeven_hours,
    run_carbonshift_hystopt,
    run_idle_wait_embodied_blind,
    run_inference_geocarbon_slo,
    run_inference_global_greenest,
    run_inference_nearest,
    run_myopic_greedy,
    run_oracle_dp,
    run_static_home,
)


def test_grid_trace_determinism_and_diurnal_swings() -> None:
    t1 = generate_grid_trace(days=7.0, dt_hours=0.25, seed=42)
    t2 = generate_grid_trace(days=7.0, dt_hours=0.25, seed=42)
    assert np.array_equal(t1.ci_g_per_kwh, t2.ci_g_per_kwh)
    assert np.array_equal(t1.price_usd_per_kwh, t2.price_usd_per_kwh)
    assert t1.ci_g_per_kwh.shape == (672, 6)
    # Verify realistic 3x-10x diurnal/regional carbon swings
    assert np.max(t1.ci_g_per_kwh) / np.min(t1.ci_g_per_kwh) >= 10.0
    # California CAISO solar duck curve has >= 4x diurnal swing
    ca = t1.ci_g_per_kwh[:, REGION_INDEX["us-west"]]
    assert np.max(ca) / np.min(ca) >= 4.0
    # RTT matrix symmetry and local RTT = 12 ms
    assert np.allclose(RTT_MS_MATRIX, RTT_MS_MATRIX.T)
    assert np.all(np.diag(RTT_MS_MATRIX) == 12.0)


def test_oracle_dp_lower_bounds_all_online_policies() -> None:
    trace = generate_grid_trace(days=1.0, dt_hours=0.25, seed=7)
    diurnal_5 = [REGION_INDEX[r] for r in ("us-west", "us-east", "eu-central", "us-south", "ap-east")]
    od = run_oracle_dp(trace, INT8_MUON_100G_SPEC, allowed_regions=diurnal_5)
    cs = run_carbonshift_hystopt(trace, INT8_MUON_100G_SPEC, allowed_regions=diurnal_5)
    mg = run_myopic_greedy(trace, INT8_MUON_100G_SPEC, allowed_regions=diurnal_5)
    st = run_static_home(trace, INT8_MUON_100G_SPEC, "us-east")

    assert od.scalar_obj <= cs.scalar_obj + 1e-6
    assert od.scalar_obj <= mg.scalar_obj + 1e-6
    assert od.scalar_obj <= st.scalar_obj + 1e-6


def test_hysteresis_monotonicity_reduces_migrations() -> None:
    trace = generate_grid_trace(days=7.0, dt_hours=0.25, seed=42)
    diurnal_5 = [REGION_INDEX[r] for r in ("us-west", "us-east", "eu-central", "us-south", "ap-east")]
    r_low = run_carbonshift_hystopt(trace, INT8_MUON_100G_SPEC, allowed_regions=diurnal_5, hysteresis_eta=1.1, min_dwell_slots=2)
    r_mid = run_carbonshift_hystopt(trace, INT8_MUON_100G_SPEC, allowed_regions=diurnal_5, hysteresis_eta=1.6, min_dwell_slots=8)
    r_high = run_carbonshift_hystopt(trace, INT8_MUON_100G_SPEC, allowed_regions=diurnal_5, hysteresis_eta=4.0, min_dwell_slots=16)

    assert r_high.num_migrations <= r_mid.num_migrations <= r_low.num_migrations


def test_dead_end_1_myopic_greedy_thrashing() -> None:
    trace = generate_grid_trace(days=7.0, dt_hours=0.25, seed=42)
    diurnal_5 = [REGION_INDEX[r] for r in ("us-west", "us-east", "eu-central", "us-south", "ap-east")]
    cs = run_carbonshift_hystopt(trace, INT8_MUON_100G_SPEC, allowed_regions=diurnal_5)
    mg = run_myopic_greedy(trace, INT8_MUON_100G_SPEC, allowed_regions=diurnal_5)
    assert mg.num_migrations > 4 * cs.num_migrations
    assert mg.migration_carbon_kg > 5.0 * cs.migration_carbon_kg
    assert mg.elec_usd_per_m_tokens > cs.elec_usd_per_m_tokens


def test_dead_end_2_fp32_adamw_10g_wan_wall() -> None:
    trace = generate_grid_trace(days=7.0, dt_hours=0.25, seed=42)
    diurnal_5 = [REGION_INDEX[r] for r in ("us-west", "us-east", "eu-central", "us-south", "ap-east")]
    st_west = run_static_home(trace, FP32_ADAMW_10G_SPEC, "us-west")
    mg_fp32 = run_myopic_greedy(trace, FP32_ADAMW_10G_SPEC, allowed_regions=diurnal_5)
    cs_fp32 = run_carbonshift_hystopt(trace, FP32_ADAMW_10G_SPEC, allowed_regions=diurnal_5)

    # 80x faster WAN transfer with Int8-Muon 100G vs FP32 AdamW 10G
    assert FP32_ADAMW_10G_SPEC.transfer_time_sec / INT8_MUON_100G_SPEC.transfer_time_sec == pytest.approx(80.0, rel=1e-6)
    # Myopic greedy on FP32 10G causes net lifecycle carbon increase over StaticHome(us-west)
    assert mg_fp32.kg_co2_per_m_tokens > st_west.kg_co2_per_m_tokens
    # Hysteresis gate prevents unprofitable FP32-10G migrations
    assert cs_fp32.num_migrations == 0


def test_dead_end_3_transoceanic_interactive_slo_collapse_and_geocarbon_slo() -> None:
    trace = generate_grid_trace(days=7.0, dt_hours=0.25, seed=42)
    spec = InferenceClusterSpec()
    near = run_inference_nearest(trace, spec)
    green = run_inference_global_greenest(trace, spec)
    geo = run_inference_geocarbon_slo(trace, spec)

    assert green.interactive_ttft_slo_pct < 5.0
    assert green.interactive_p99_ttft_ms > 1000.0
    assert geo.interactive_ttft_slo_pct == 100.0
    assert geo.interactive_tpot_slo_pct == 100.0
    assert geo.max_region_rho <= spec.rho_max + 1e-6
    assert geo.kg_co2_per_m_tokens < near.kg_co2_per_m_tokens
    assert geo.elec_usd_per_m_tokens < near.elec_usd_per_m_tokens


def test_dead_end_4_embodied_carbon_breakeven_exactness() -> None:
    spec = INT8_MUON_100G_SPEC
    pue = 1.18
    ci_hi, ci_lo, ci_wait, t_job = 360.0, 90.0, 320.0, 4.0
    t_star = embodied_wait_breakeven_hours(spec, pue, ci_hi, ci_lo, ci_wait, t_job)

    # Exact lifecycle carbon equality at t_wait = t_star
    run_now_g = t_job * (spec.active_it_kw * pue * ci_hi + spec.n_gpus * spec.embodied_g_per_gpu_hour)
    wait_then_run_g = (
        t_job * (spec.active_it_kw * pue * ci_lo + spec.n_gpus * spec.embodied_g_per_gpu_hour)
        + t_star * (spec.idle_it_kw * pue * ci_wait + spec.n_gpus * spec.embodied_g_per_gpu_hour)
    )
    assert wait_then_run_g == pytest.approx(run_now_g, rel=1e-12)

    # Empirical 7d simulation on us-west confirms embodied-blind idling increases lifecycle CO2/Mtok
    trace = generate_grid_trace(days=7.0, dt_hours=0.25, seed=42)
    s_west = run_static_home(trace, spec, "us-west")
    i_west = run_idle_wait_embodied_blind(trace, spec, "us-west", ci_pause_threshold=200.0)
    assert i_west.kg_co2_per_m_tokens > s_west.kg_co2_per_m_tokens
    assert i_west.usd_per_m_tokens > 2.5 * s_west.usd_per_m_tokens


def test_lean4_proofs_compile_cleanly() -> None:
    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else shutil.which("lean")
    assert lean_bin is not None
    proofs_path = os.path.join(LAB_DIR, "proofs.lean")
    res = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
