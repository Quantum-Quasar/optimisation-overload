"""Unit and parity tests for 3d-stacked-dram-logic-thermal."""

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    Stack3DConfig,
    build_3d_thermal_matrix,
    make_checkerboard_masks,
    make_contiguous_hotspot_mask,
    simulate_transient_dvfs_vs_bangbang,
    solve_predictive_dvfs_frequency,
    solve_steady_state_temps,
    verify_checkerboard_gemm_parity_fp64,
)


def test_checkerboard_gemm_exact_parity():
    assert verify_checkerboard_gemm_parity_fp64() < 1e-12


def test_thermal_conductance_matrix_spd():
    cfg = Stack3DConfig()
    G, _ = build_3d_thermal_matrix(cfg)
    assert np.allclose(G, G.T)
    eigvals = np.linalg.eigvalsh(G)
    assert np.all(eigvals > 0.0)


def test_checkerboard_eliminates_dram_thermal_violation():
    cfg = Stack3DConfig()
    m_hot = make_contiguous_hotspot_mask(cfg.grid_n)
    m_cb, _ = make_checkerboard_masks(cfg.grid_n)
    _, td_hot = solve_steady_state_temps(cfg, m_hot, freq_scale=1.0)
    _, td_cb = solve_steady_state_temps(cfg, m_cb, freq_scale=1.0)
    assert float(np.max(td_hot)) > cfg.t_dram_max_c
    assert float(np.max(td_cb)) <= cfg.t_dram_max_c


def test_predictive_dvfs_strictly_respects_ceiling():
    cfg = Stack3DConfig()
    m_hot = make_contiguous_hotspot_mask(cfg.grid_n)
    f_star = solve_predictive_dvfs_frequency(cfg, m_hot, margin_c=0.5)
    _, td = solve_steady_state_temps(cfg, m_hot, freq_scale=f_star)
    assert float(np.max(td)) <= cfg.t_dram_max_c


def test_predictive_dvfs_beats_reactive_bangbang():
    cfg = Stack3DConfig()
    m_hot = make_contiguous_hotspot_mask(cfg.grid_n)
    ctrl = simulate_transient_dvfs_vs_bangbang(cfg, m_hot, steps=200)
    assert ctrl["predictive_dvfs"]["thermal_violations"] == 0.0
    assert ctrl["reactive_bangbang"]["thermal_violations"] > 0.0
    assert ctrl["predictive_dvfs"]["avg_tflops"] > ctrl["reactive_bangbang"]["avg_tflops"]
    assert ctrl["predictive_dvfs"]["tflops_per_watt"] > ctrl["reactive_bangbang"]["tflops_per_watt"]
