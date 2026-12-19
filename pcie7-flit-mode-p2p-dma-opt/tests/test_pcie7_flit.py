"""Unit and parity tests for `pcie7-flit-mode-p2p-dma-opt`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    DEFAULT_WORKLOADS,
    PCIe7Spec,
    evaluate_dma_policy,
    run_all_benchmarks,
    verify_exact_allreduce_parity,
)


def test_pcie7_flit_layout_256b() -> None:
    s = PCIe7Spec()
    assert s.flit_tlp_bytes + s.flit_dlp_bytes + s.flit_fec_bytes == s.flit_bytes == 256
    assert abs(s.bdp_bytes - 204800.0) < 1e-6


def test_exact_allreduce_fp64_parity() -> None:
    p = verify_exact_allreduce_parity(num_gpus=8, vec_len=256, seed=7)
    assert p["alg1_max_err"] < 1e-13
    assert p["alg2_max_err"] < 1e-13


def test_bdp_paced_zero_credit_starvation() -> None:
    wl = DEFAULT_WORKLOADS[1]
    a2 = evaluate_dma_policy(wl, "BDP-Paced-Adaptive-Credit-Flow")
    d3 = evaluate_dma_policy(wl, "Static-SmallCredit-NoBDP")
    assert a2.credit_stall_frac == 0.0
    assert d3.credit_stall_frac > 0.80
    assert a2.effective_goodput_gb_s > 5.0 * d3.effective_goodput_gb_s


def test_flit_coalescing_beats_64b_uncoalesced() -> None:
    wl = DEFAULT_WORKLOADS[0]
    a1 = evaluate_dma_policy(wl, "FLIT-256B-Coalesced-P2P-DMA")
    d1 = evaluate_dma_policy(wl, "Uncoalesced-64B-Direct-P2P")
    assert a1.flit_efficiency > 3.5 * d1.flit_efficiency
    assert a1.effective_goodput_gb_s > 2.5 * d1.effective_goodput_gb_s


def test_switch_p2p_beats_host_bounce() -> None:
    wl = DEFAULT_WORKLOADS[2]
    a2 = evaluate_dma_policy(wl, "BDP-Paced-Adaptive-Credit-Flow")
    d2 = evaluate_dma_policy(wl, "Host-Bounce-RootComplex-DMA")
    assert a2.effective_goodput_gb_s > 3.5 * d2.effective_goodput_gb_s
    assert d2.collective_time_us > 3.0 * a2.collective_time_us


def test_all_benchmarks_monotonic_ordering() -> None:
    rows = run_all_benchmarks()
    assert len(rows) == 4
    for r in rows:
        assert r["alg2"].collective_time_us < r["alg1"].collective_time_us
        assert r["alg1"].collective_time_us < r["d1"].collective_time_us
        assert r["alg1"].collective_time_us < r["d2"].collective_time_us
        assert r["alg1"].collective_time_us < r["d3"].collective_time_us
