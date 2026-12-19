"""
Unit and numerical-parity tests for `closed-loop-worldmodel-vla-200hz/`.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from stack_sim import (  # noqa: E402
    AnchorLoopWorldKV,
    ZeroCopyKVRingBuffer,
    evaluate_multisensory_bargein,
    run_closed_loop_episode,
    solve_dt_cbf_qp,
    verify_zero_copy_kv_rollback_parity,
)


def test_dt_cbf_qp_exact_halfspace_and_box_feasibility():
    u_nom = np.array([15.0, 12.0, -5.0, 2.0, 0.0, 1.0], dtype=np.float64)
    u_prev = np.zeros(6, dtype=np.float64)
    a0 = np.array([-0.05, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    b0 = 0.25  # requires u[0] <= -5.0
    a1 = np.array([0.0, -0.05, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    b1 = 0.15  # requires u[1] <= -3.0

    u_sol, feasible = solve_dt_cbf_qp(
        u_nom=u_nom,
        u_prev=u_prev,
        A_barriers=[a0, a1],
        b_barriers=[b0, b1],
        u_max=18.0,
        du_max=7.0,
    )
    assert feasible
    assert float(np.dot(a0, u_sol)) >= b0 - 1e-9
    assert float(np.dot(a1, u_sol)) >= b1 - 1e-9
    assert np.all(np.abs(u_sol) <= 18.0 + 1e-9)
    assert np.all(np.abs(u_sol - u_prev) <= 7.0 + 1e-9)
    # Exact minimum-norm projection onto u[0] <= -5.0 and u[1] <= -3.0
    assert abs(u_sol[0] - (-5.0)) < 1e-8
    assert abs(u_sol[1] - (-3.0)) < 1e-8


def test_anchorloop_worldkv_o1_hbm_and_100pct_recall():
    kv_anchor = AnchorLoopWorldKV(w_kv=16, k_max=64, use_anchors=True)
    kv_slide = AnchorLoopWorldKV(w_kv=32, k_max=0, use_anchors=False)

    seen = set()
    rec_anchor, rec_slide, total = 0, 0, 0
    for f in range(400):
        zone = (f // 8) % 8  # 64-frame cycle > W=32
        is_new = (f % 8 == 0)
        ra = kv_anchor.observe(f, zone)
        rs = kv_slide.observe(f, zone)
        assert kv_anchor.current_hbm_gib() <= 2.0 + 1e-9
        assert kv_slide.current_hbm_gib() <= 2.0 + 1e-9
        if is_new:
            if zone in seen:
                total += 1
                rec_anchor += int(ra)
                rec_slide += int(rs)
            else:
                seen.add(zone)

    assert total > 0
    assert rec_anchor == total  # 100.0% recall
    assert rec_slide == 0       # 0.0% recall for pure sliding window


def test_zero_copy_kv_ring_bit_exact_fp64_parity():
    res = verify_zero_copy_kv_rollback_parity(seed=2026)
    assert res["trials"] == 50.0
    assert res["mismatches"] == 0.0
    assert res["max_abs_err"] == 0.0


def test_full_unified_stack_200hz_and_250hz_certificates():
    for hz in (200.0, 250.0):
        sla_ms = 1000.0 / hz
        r = run_closed_loop_episode("dualrate_worldvla_cbf200_full", ctrl_hz=hz, n_ticks=int(6 * hz))
        assert r.deadline_miss_rate == 0.0
        assert r.tick_p95_ms < sla_ms
        assert r.starvation_ticks == 0
        assert r.cbf_violations == 0
        assert r.h_min >= 0.0
        assert r.jerk_violations == 0
        assert r.worldkv_loop_recall == 1.0
        assert r.worldkv_hbm_gib <= 2.0
        assert r.tactile_p95_ms <= sla_ms
        assert r.tactile_recall == 1.0
        assert r.audio_p95_ms < 120.0
        assert r.combined_audio_fpr < 0.02
        assert r.soft_duck_kv_mutations == 0


def test_dead_ends_falsified_200hz():
    sync = run_closed_loop_episode("lockstep_sync_worldvla_4dgs", ctrl_hz=200.0, n_ticks=1200)
    assert sync.deadline_miss_rate == 1.0
    assert sync.tick_p95_ms > 100.0
    assert sync.cbf_violations > 500 and sync.h_min < -0.10

    openloop = run_closed_loop_episode("uncertified_openloop_chunk", ctrl_hz=200.0, n_ticks=1200)
    assert openloop.cbf_violations > 300 and openloop.h_min < -0.08
    assert openloop.tactile_recall == 0.0 and openloop.audio_recall == 0.0

    sliding = run_closed_loop_episode("sliding_window_nocbf_async", ctrl_hz=200.0, n_ticks=1200)
    assert sliding.worldkv_loop_recall == 0.0
    assert sliding.cbf_violations > 400 and sliding.h_min < -0.10

    prefill = run_closed_loop_episode("fullprefill_no_aec_bargein", ctrl_hz=200.0, n_ticks=1200)
    assert prefill.audio_p95_ms > 700.0
    assert prefill.combined_audio_fpr > 0.80
    assert prefill.starvation_ticks > 500


def test_bargein_no_softduck_ablation_high_fpr():
    b_full = evaluate_multisensory_bargein("dualrate_worldvla_cbf200_full", ctrl_hz=200.0)
    b_nosd = evaluate_multisensory_bargein("dualrate_cbf200_no_softduck", ctrl_hz=200.0)
    assert b_full.combined_fpr < 0.02
    assert b_nosd.combined_fpr >= 0.45
    assert b_full.soft_duck_kv_mutations == 0
    assert b_nosd.soft_duck_kv_mutations >= 90
