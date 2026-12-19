"""Unit, analytical parity, cryptographic AEAD, and falsification tests for scaleout-macsec-tee-ibgda."""

from __future__ import annotations

import math
import os
import sys

import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from simulator import (
    B200_CX8_800G_XDR,
    RUBIN_CPO_1600G_FAST_OCS,
    SlidingReplayWindow,
    disaggregated_pd_kv_model,
    epoch_attestation_model,
    macsec_wire_overhead_fraction,
    moe_alltoall_latency_model,
    partitioned_xpn_iv,
    required_replay_window_packets,
    run_aead_security_suite,
    schedule_co_budgeted_qps_and_sas,
    simulate_replay_window_skew,
)


def test_macsec_framing_analytical_parity() -> None:
    eta_r, eta_m, inc = macsec_wire_overhead_fraction(4096, 64, 32)
    assert math.isclose(eta_r, 4096 / 4160, rel_tol=0.0, abs_tol=1e-14)
    assert math.isclose(eta_m, 4096 / 4192, rel_tol=0.0, abs_tol=1e-14)
    assert math.isclose(inc, 32 / 4192, rel_tol=0.0, abs_tol=1e-14)
    assert inc < 0.01

    # Uncoalesced 64B micro-frame breaks_at >= 20%
    _, _, inc_64 = macsec_wire_overhead_fraction(64, 64, 32)
    assert math.isclose(inc_64, 0.20, rel_tol=0.0, abs_tol=1e-14)


def test_sa_sram_co_budgeting_zero_spills_vs_f3() -> None:
    opt = schedule_co_budgeted_qps_and_sas(56, 4096, 1024, shared_sa_per_peer=True)
    assert opt["active_sas"] == 56.0
    assert opt["sa_sram_hit_rate"] == 1.0
    assert opt["sa_spills"] == 0.0
    assert opt["qp_sram_hit_rate"] == 1.0

    naive = schedule_co_budgeted_qps_and_sas(
        56, 4096, 1024, shared_sa_per_peer=False, naive_q_per_peer=64
    )
    assert naive["active_sas"] == 3584.0
    assert naive["sa_spills"] == 2560.0
    assert math.isclose(naive["sa_sram_hit_rate"], 1024 / 3584, abs_tol=1e-12)


def test_partitioned_xpn_iv_injectivity_and_bounds() -> None:
    ivs = {partitioned_xpn_iv(e, q, s) for e in (0, 1) for q in range(32) for s in range(32)}
    assert len(ivs) == 2 * 32 * 32
    with pytest.raises(ValueError):
        partitioned_xpn_iv(-1, 0, 0)
    with pytest.raises(ValueError):
        partitioned_xpn_iv(1, 0, 1 << 40)


def test_replay_window_pipelining_vs_f4_narrow() -> None:
    w_star = required_replay_window_packets(800.0, 4096, 8.0)
    assert w_star == 191

    narrow = simulate_replay_window_skew(window_size=64, max_path_skew_us=8.0)
    assert narrow["false_drop_pct"] > 50.0
    assert narrow["replay_attacks_blocked_pct"] == 100.0

    pipelined = simulate_replay_window_skew(window_size=2048, max_path_skew_us=8.0)
    assert pipelined["false_drop_pct"] == 0.0
    assert pipelined["accepted_packets"] == pipelined["n_packets"]
    assert pipelined["replay_attacks_blocked_pct"] == 100.0


def test_sliding_replay_window_edge_cases() -> None:
    win = SlidingReplayWindow(window_size=8)
    assert win.check_and_accept(10)[0] is True
    assert win.check_and_accept(10) == (False, "duplicate_replay")
    assert win.check_and_accept(2)[0] is True   # 10 - 2 == 8 <= W_rep
    assert win.check_and_accept(1) == (False, "window_underflow_drop")


def test_aead_bitwise_exactness_and_5_of_5_attack_rejections() -> None:
    res = run_aead_security_suite()
    assert res["max_abs_err"] == 0.0
    assert res["attacks_tested"] == 5
    assert res["attacks_rejected"] == 5


def test_moe_alltoall_beats_f1_f3_f4() -> None:
    m = moe_alltoall_latency_model(B200_CX8_800G_XDR, ep=64, batch_tokens=8)
    assert m["overhead_vs_plain_pct"] < 3.5
    assert m["speedup_vs_f1_x"] > 30.0
    assert m["speedup_vs_f3_x"] > 9.0
    assert m["speedup_vs_f4_x"] > 15.0


def test_disaggregated_pd_kv_800g_and_1600g_cpo() -> None:
    pd800 = disaggregated_pd_kv_model(B200_CX8_800G_XDR, ctx_tokens=32768)
    pd1600 = disaggregated_pd_kv_model(RUBIN_CPO_1600G_FAST_OCS, ctx_tokens=32768)
    assert pd800["macsec_ttft_overhead_pct"] < 0.01
    assert pd800["sw_ttft_overhead_pct"] > 80.0
    assert pd800["stall_speedup_vs_sw_x"] > 190.0
    assert pd1600["macsec_ttft_overhead_pct"] < 0.005
    assert pd1600["stall_speedup_vs_sw_x"] > 390.0


def test_epoch_pipelined_ocs_attestation_and_breaks_at() -> None:
    ocs_ok = epoch_attestation_model(
        t_step_us=176.0, epoch_steps=128, t_attest_ms=18.5, t_flip_us=0.35, ocs_guard_band_us=1.0
    )
    assert ocs_ok["e_star_min_steps"] == 106.0
    assert ocs_ok["pipelined_overhead_pct"] == 0.0
    assert ocs_ok["exposed_flip_us"] == 0.0
    assert ocs_ok["speedup_vs_sync_x"] > 100.0
    assert ocs_ok["max_quote_age_ms"] <= 2.0 * (128 * 0.176)

    ocs_break = epoch_attestation_model(
        t_step_us=176.0, epoch_steps=64, t_attest_ms=18.5, t_flip_us=0.35, ocs_guard_band_us=1.0
    )
    assert ocs_break["pipelined_overhead_pct"] > 60.0
