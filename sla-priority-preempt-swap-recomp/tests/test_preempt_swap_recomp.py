"""Unit and parity tests for sla-priority-preempt-swap-recomp."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulator import (
    H100_PCIE5_70B,
    RequestState,
    evaluate_all_requests_action_choice,
    evaluate_preemption_policies,
    recompute_ms,
    swap_roundtrip_ms,
    verify_kv_restoration_fp64_parity,
)


def test_prefix_hit_monotonicity():
    r_low = RequestState(req_id=1, sla_tier=2, seq_len=8192, prefix_hit_len=512)
    r_high = RequestState(req_id=2, sla_tier=2, seq_len=8192, prefix_hit_len=7680)
    assert recompute_ms(H100_PCIE5_70B, r_high) < recompute_ms(H100_PCIE5_70B, r_low)
    assert recompute_ms(H100_PCIE5_70B, r_high) < swap_roundtrip_ms(H100_PCIE5_70B, r_high)


def test_long_low_hit_prefers_pcie_swap():
    r_long = RequestState(req_id=1, sla_tier=2, seq_len=32768, prefix_hit_len=0)
    assert swap_roundtrip_ms(H100_PCIE5_70B, r_long) < recompute_ms(H100_PCIE5_70B, r_long) * 0.35


def test_crossover_opt_beats_both_static_baselines():
    res = evaluate_preemption_policies(H100_PCIE5_70B, deficit_pages=2600)
    assert res["crossover_opt"].total_recovery_ms < res["d1_always_swap"].total_recovery_ms * 0.85
    assert res["crossover_opt"].total_recovery_ms < res["d2_always_recomp"].total_recovery_ms * 0.45


def test_sla_hybrid_zero_p0_evictions_and_beats_blind_fcfs():
    res = evaluate_preemption_policies(H100_PCIE5_70B, deficit_pages=2600)
    assert res["sla_hybrid"].p0_evictions == 0
    assert res["d3_fcfs_blind"].p0_evictions >= 2
    assert res["sla_hybrid"].sla_weighted_penalty < res["d3_fcfs_blind"].sla_weighted_penalty * 0.10


def test_hbm_conservation_and_fp64_kv_parity():
    res = evaluate_preemption_policies(H100_PCIE5_70B, deficit_pages=2600)
    for m in res.values():
        assert m.freed_pages >= 2600
        assert m.max_kv_fp64_err < 1e-13
    assert verify_kv_restoration_fp64_parity(4096, 2048) < 1e-13


def test_full_batch_crossover_dominance():
    full = evaluate_all_requests_action_choice(H100_PCIE5_70B)
    assert full["crossover_opt_ms"] < full["always_swap_ms"]
    assert full["crossover_opt_ms"] < full["always_recomp_ms"]
