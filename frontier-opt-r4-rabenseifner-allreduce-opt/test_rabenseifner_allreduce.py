"""Pytest suite for `frontier-opt-r4-rabenseifner-allreduce-opt/`."""

from __future__ import annotations

import pathlib
import subprocess

import numpy as np
import pytest

from sim import (
    FabricSpec,
    allreduce_time_us,
    crossover_message_bytes,
    rabenseifner_allreduce_fp64,
    ring_allreduce_fp64,
    run_full_scale_benchmark,
)

ROOT = pathlib.Path(__file__).resolve().parent


@pytest.mark.parametrize("p", [2, 4, 8, 16, 64, 256, 1024])
def test_exact_fp64_parity_ring_and_rabenseifner(p: int) -> None:
    rng = np.random.default_rng(1000 + p)
    m = max(p, 1024)
    inputs = rng.standard_normal((p, m), dtype=np.float64)
    ref = np.sum(inputs, axis=0)

    r_ring = ring_allreduce_fp64(inputs, ref)
    r_rab = rabenseifner_allreduce_fp64(inputs, ref)

    assert r_ring.max_abs_err_all_ranks < 1e-12
    assert r_rab.max_abs_err_all_ranks < 1e-12
    assert r_ring.elements_sent_per_rank == r_rab.elements_sent_per_rank
    assert r_rab.bandwidth_ratio_vs_opt == pytest.approx(1.0)


def test_hop_counts_and_1024_gpu_102x_reduction() -> None:
    rng = np.random.default_rng(7)
    p, m = 1024, 1024
    inputs = rng.standard_normal((p, m), dtype=np.float64)
    ref = np.sum(inputs, axis=0)

    r_ring = ring_allreduce_fp64(inputs, ref)
    r_rab = rabenseifner_allreduce_fp64(inputs, ref)

    assert r_ring.hops_per_rank == 2046
    assert r_rab.hops_per_rank == 20
    assert r_ring.hops_per_rank - r_rab.hops_per_rank == 2026
    assert r_ring.hops_per_rank / r_rab.hops_per_rank > 102.0


def test_nonblocking_fabric_rabenseifner_strictly_dominates_ring() -> None:
    spec = FabricSpec()
    for p in (4, 16, 64, 256, 1024):
        for msg_bytes in (4096.0, 65536.0, 1048576.0, 67108864.0):
            t_ring = allreduce_time_us("ring", p, msg_bytes, spec.alpha_us, spec.ring_bw_gbps)
            t_rab = allreduce_time_us("rabenseifner", p, msg_bytes, spec.alpha_us, spec.ring_bw_gbps)
            assert t_rab < t_ring


def test_congested_fabric_exact_crossover_m_star() -> None:
    spec = FabricSpec()
    for p in (8, 64, 512, 1024):
        m_star = crossover_message_bytes(p, spec)
        assert m_star > 0.0
        # Exact equality at M*
        t_rab_eq = allreduce_time_us("rabenseifner", p, m_star, spec.alpha_us, spec.congested_rab_bw_gbps)
        t_ring_eq = allreduce_time_us("ring", p, m_star, spec.alpha_us, spec.ring_bw_gbps)
        assert t_rab_eq == pytest.approx(t_ring_eq, rel=1e-9)
        # Below M*: Rabenseifner strictly wins
        assert allreduce_time_us("rabenseifner", p, m_star * 0.5, spec.alpha_us, spec.congested_rab_bw_gbps) < allreduce_time_us(
            "ring", p, m_star * 0.5, spec.alpha_us, spec.ring_bw_gbps
        )
        # Above M*: Ring strictly wins
        assert allreduce_time_us("ring", p, m_star * 2.0, spec.alpha_us, spec.ring_bw_gbps) < allreduce_time_us(
            "rabenseifner", p, m_star * 2.0, spec.alpha_us, spec.congested_rab_bw_gbps
        )


def test_naive_tree_bandwidth_blowup() -> None:
    spec = FabricSpec()
    msg = 256 * 1024 * 1024.0
    t_tree = allreduce_time_us("naive_tree", 1024, msg, spec.alpha_us, spec.ring_bw_gbps)
    t_rab = allreduce_time_us("rabenseifner", 1024, msg, spec.alpha_us, spec.ring_bw_gbps)
    assert t_tree / t_rab > 9.5


def test_full_scale_benchmark_monotonic_hop_reduction() -> None:
    rows = run_full_scale_benchmark()
    assert len(rows) == 10
    for i in range(len(rows) - 1):
        assert rows[i].hop_reduction_x < rows[i + 1].hop_reduction_x
        assert rows[i].speedup_64kb < rows[i + 1].speedup_64kb


def test_lean4_proofs_compile_zero_warnings() -> None:
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(ROOT / "proofs.lean")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == ""
    assert proc.stderr.strip() == ""
