"""Unit and parity tests for `diffusion-cfg-distill-half-nfe`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    DiffusionWorkload,
    _ddim_sample,
    run_all_benchmarks,
    verify_w1_exact_parity,
)


def test_w1_exact_parity() -> None:
    p = verify_w1_exact_parity(seed=42)
    assert p["interval_vs_full_fid_diff"] < 1e-13
    assert p["distilled_vs_full_fid_diff"] < 1e-13


def test_distilled_exact_2x_nfe_reduction() -> None:
    for r in run_all_benchmarks():
        assert r["alg2"].nfe * 2 == r["d1"].nfe
        assert abs(r["alg2"].nfe_speedup - 2.0) < 1e-12


def test_zero_fid_degradation() -> None:
    for r in run_all_benchmarks():
        assert r["alg1"].fid <= r["d1"].fid
        assert r["alg2"].fid <= r["d1"].fid + 0.02


def test_interval_cfg_beats_full_cfg_nfe() -> None:
    wl = DiffusionWorkload(name="Test-40", steps=40, guidance_w=4.5, num_samples=128)
    a1 = _ddim_sample(wl, "interval_cfg", seed=7)
    d1 = _ddim_sample(wl, "full_cfg", seed=7)
    assert a1.nfe < d1.nfe
    assert a1.nfe_speedup >= 1.25


def test_drop_cfg_falsified() -> None:
    for r in run_all_benchmarks():
        assert r["d2"].fid > r["alg2"].fid * 2.5
        assert r["d2"].mode_accuracy < 0.85


def test_coarse_steps_cfg_falsified() -> None:
    for r in run_all_benchmarks():
        assert r["d3"].fid > r["alg2"].fid
