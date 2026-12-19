"""Pytest suite for `disaggregated-prefill-decode-autoscaler` (Wave 25)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import pytest

_LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from sim import (  # noqa: E402
    ClusterConfig,
    compute_optimal_prefill_gpus,
    generate_workload_trace,
    run_all_policies,
)


def test_optimal_prefill_gpu_bounds_and_conservation() -> None:
    cfg = ClusterConfig(n_gpus=16)
    # Extreme prefill demand clamps to [1, N-1]
    p_hi = compute_optimal_prefill_gpus(1e9, 1.0, cfg)
    assert p_hi == 15
    assert p_hi + (cfg.n_gpus - p_hi) == cfg.n_gpus

    # Extreme decode demand clamps to [1, N-1]
    p_lo = compute_optimal_prefill_gpus(1.0, 1e9, cfg)
    assert p_lo == 1
    assert p_lo + (cfg.n_gpus - p_lo) == cfg.n_gpus

    # Balanced equal GPU-equivalent demand yields 8:8
    p_eq = compute_optimal_prefill_gpus(
        cfg.prefill_tok_per_s_per_gpu * 8.0,
        cfg.decode_tok_per_s_per_gpu * 8.0,
        cfg,
    )
    assert p_eq == 8


def test_dynpd_beats_all_baselines_overall() -> None:
    res = run_all_policies(seed=42)
    dyn = res["dynpd_autoscale"]
    assert dyn.overall_slo_goodput_pct > res["static_1_3_pd"].overall_slo_goodput_pct + 40.0
    assert dyn.overall_slo_goodput_pct > res["colocated_serving"].overall_slo_goodput_pct + 8.0
    assert dyn.overall_slo_goodput_pct > res["naive_zero_hysteresis"].overall_slo_goodput_pct + 15.0
    assert dyn.rag_slo_goodput_pct == pytest.approx(100.0)


def test_hysteresis_prevents_noisy_thrashing() -> None:
    res = run_all_policies(seed=42)
    dyn = res["dynpd_autoscale"]
    zero = res["naive_zero_hysteresis"]
    # Cooldown + deadband reduces rebalances by >10x and KV drain by >5x
    assert dyn.num_rebalances <= 6
    assert zero.num_rebalances >= 40
    assert dyn.kv_drain_gpu_seconds < zero.kv_drain_gpu_seconds / 5.0
    assert dyn.noisy_slo_goodput_pct > zero.noisy_slo_goodput_pct + 70.0


def test_static_1_3_rag_prefill_collapse() -> None:
    res = run_all_policies(seed=42)
    stat = res["static_1_3_pd"]
    assert stat.num_rebalances == 0
    assert stat.rag_slo_goodput_pct < 5.0
    assert stat.p95_ttft_ms > 5000.0


def test_colocated_serving_interference_on_rag() -> None:
    res = run_all_policies(seed=42)
    colo = res["colocated_serving"]
    cfg = ClusterConfig()
    # Colocated meets TTFT well but violates TPOT SLO due to P/D interference on 8K RAG prompts
    assert colo.p95_ttft_ms < cfg.ttft_slo_ms
    assert colo.p95_tpot_ms > cfg.tpot_slo_ms
    assert colo.rag_slo_goodput_pct < 45.0


def test_deterministic_reproducibility() -> None:
    r1 = run_all_policies(seed=123)
    r2 = run_all_policies(seed=123)
    assert r1 == r2
    t1 = generate_workload_trace(total_s=600, seed=123)
    t2 = generate_workload_trace(total_s=600, seed=123)
    assert t1 == t2


def test_lean4_proofs_compile_cleanly() -> None:
    lean_bin = "/home/spark/.elan/bin/lean"
    if not os.path.isfile(lean_bin):
        lean_bin = shutil.which("lean") or ""
    assert lean_bin, "Lean 4 binary not found"
    proofs_path = os.path.join(_LAB_DIR, "proofs.lean")
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr or proc.stdout
