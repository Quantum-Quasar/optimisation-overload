"""Unit and parity tests for disaggregated-kv-transfer-rdma-qp."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulator import (
    NDR400_70B,
    evaluate_all,
    run_adaptive_strip_qp,
    run_d1_bulk_sync,
    run_d2_single_qp_ecmp,
    run_d3_unbounded_64qp,
    run_layerpipe_multiqp,
    verify_write_with_imm_integrity,
)


def test_write_with_imm_zero_corruption_and_exact_ordering():
    corrupted, violations = verify_write_with_imm_integrity(80, 8, req_id=42)
    assert corrupted == 0
    assert violations == 0


def test_layerpipe_hides_over_95pct_transfer_on_8k_prompt():
    lp = run_layerpipe_multiqp(NDR400_70B, 8192, qps=8)
    bulk = run_d1_bulk_sync(NDR400_70B, 8192, qps=8)
    assert lp.hidden_pct >= 95.0
    assert bulk.exposed_transfer_stall_ms / lp.exposed_transfer_stall_ms >= 50.0


def test_adaptive_qp_beats_static_under_ecn_congestion():
    lp = run_layerpipe_multiqp(NDR400_70B, 8192, qps=8, ecn_congested=True)
    ad = run_adaptive_strip_qp(NDR400_70B, 8192, ecn_congested=True)
    assert ad.exposed_transfer_stall_ms < lp.exposed_transfer_stall_ms * 0.70


def test_d2_single_qp_ecmp_polarization_degrades_stall():
    lp = run_layerpipe_multiqp(NDR400_70B, 8192, qps=8)
    d2 = run_d2_single_qp_ecmp(NDR400_70B, 8192)
    assert d2.exposed_transfer_stall_ms > lp.exposed_transfer_stall_ms * 2.0


def test_d3_64qp_small_chunk_fragmentation_falsified():
    ad = run_adaptive_strip_qp(NDR400_70B, 256)
    d3 = run_d3_unbounded_64qp(NDR400_70B, 256)
    assert ad.active_qps < 8
    assert d3.exposed_transfer_stall_ms > ad.exposed_transfer_stall_ms * 10.0


def test_evaluate_all_integrity():
    res = evaluate_all(NDR400_70B)
    assert len(res) == 3
    for methods in res.values():
        for m in methods.values():
            assert m.corrupted_bytes == 0 and m.ordering_violations == 0
