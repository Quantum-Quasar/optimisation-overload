"""Unit and numerical-parity tests for `primitives-library-v2/`."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = LAB_DIR.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from core_primitives_v2 import (
    FP4_E2M1_LEVELS,
    HYSCALE_FINITE_CODES,
    BuddySlabKVAllocator,
    TMEMOpSpec,
    abft_verify_gemm,
    buddyslab_kv_alloc,
    byz_trimmed_mean,
    decode_fp6_e3m2,
    decode_hyscale_u8,
    embodied_wait_breakeven_hours,
    encode_hyscale_u8,
    hyscale_fp4_block,
    hysteresis_migrate_gate,
    len_norm_ipo_loss,
    online_crc_rollout,
    online_crc_step,
    ortho_lora_project,
    splitplane_fp6_pack,
    splitplane_fp6_unpack,
    tmem_partition_dp,
    tmem_partition_dp_reference,
    vtrace_kl_weights,
    zigzag_prefix_cp_schedule,
)
from extract_primitives_v2 import CATEGORIES, extract_all_primitives_v2


def test_catalog_covers_all_108_labs_zero_empty() -> None:
    cat = extract_all_primitives_v2(REPO_ROOT)
    s = cat["summary"]
    assert s["total_labs_scanned"] >= 108
    assert s["empty_labs"] == []
    assert s["total_primitives_extracted"] >= 400
    assert all(s["category_counts"][c] > 0 for c in CATEGORIES)
    assert all(not l["lean_has_sorry"] for l in cat["labs"])

    disk = json.loads((LAB_DIR / "primitives_catalog_v2.json").read_text(encoding="utf-8"))
    assert disk["summary"]["total_labs_scanned"] == 108
    assert disk["summary"]["empty_labs"] == []
    assert disk["summary"]["unmapped_labs"] == []
    live_by_lab = {l["lab"]: l["primitive_count"] for l in cat["labs"]}
    for disk_lab in disk["labs"]:
        lab = disk_lab["lab"]
        assert lab in live_by_lab, f"Catalog lab {lab} missing on disk"
        assert live_by_lab[lab] == disk_lab["primitive_count"], f"Count drift for {lab}"


def test_1_hyscale_fp4_block_codec_and_quant() -> None:
    assert len(HYSCALE_FINITE_CODES) == 251
    ue4m3_vals = decode_hyscale_u8(np.arange(1, 127, dtype=np.uint8))
    re_enc = encode_hyscale_u8(ue4m3_vals, mode="ceil")
    assert np.array_equal(re_enc, np.arange(1, 127, dtype=np.uint8))

    hi_code = encode_hyscale_u8(50000.0, mode="ceil")
    lo_code = encode_hyscale_u8(2.0**-15, mode="ceil")
    assert hi_code >= 128 and decode_hyscale_u8(hi_code) >= 50000.0
    assert lo_code >= 128 and decode_hyscale_u8(lo_code) >= 2.0**-15

    rng = np.random.default_rng(1)
    x = rng.standard_normal((8, 32)) * 10.0
    r16 = hyscale_fp4_block(x, block_size=16)
    r32 = hyscale_fp4_block(x, block_size=32)
    assert abs(r16.bits_per_element - 4.50) <= 1e-15
    assert abs(r32.bits_per_element - 4.25) <= 1e-15
    assert r16.dequantized.shape == x.shape

    x_const = np.full((256, 16), 2.3, dtype=np.float64)
    r_sr = hyscale_fp4_block(x_const, block_size=16, stochastic=True, rng=np.random.default_rng(7))
    assert abs(float(np.mean(r_sr.dequantized)) - 2.3) < 0.05
    assert FP4_E2M1_LEVELS.size == 15


def test_2_tmem_partition_dp_matches_exhaustive() -> None:
    ops = [
        TMEMOpSpec("qkv", 12.0, 9.5, 96, 64, 32768),
        TMEMOpSpec("rope", 3.0, 6.0, 32, 48, 16384),
        TMEMOpSpec("attn_p", 24.0, 14.0, 128, 112, 65536),
        TMEMOpSpec("softmax", 6.5, 8.0, 64, 96, 32768),
        TMEMOpSpec("attn_v", 22.0, 12.0, 128, 112, 65536),
        TMEMOpSpec("o_proj", 15.0, 10.0, 96, 80, 49152),
        TMEMOpSpec("topp_xg", 5.0, 4.0, 32, 64, 16384),
    ]
    res = tmem_partition_dp(ops, max_tmem_cols=512, max_regs_per_sm=65536, max_smem_bytes=233472)
    ref = tmem_partition_dp_reference(ops, max_tmem_cols=512, max_regs_per_sm=65536, max_smem_bytes=233472)
    assert abs(res.min_latency_us - ref) <= 1e-12
    assert res.max_tmem_cols_used <= 512
    assert res.max_regs_used <= 65536
    assert res.max_smem_used <= 233472


def test_3_byz_trimmed_mean_honest_hull_and_cap() -> None:
    rng = np.random.default_rng(3)
    honest = rng.normal(loc=1.5, scale=0.2, size=(7, 32))
    byz = np.array([np.full(32, 1e6), np.full(32, -1e6)])
    deltas = np.vstack([honest, byz])
    cv = rng.standard_normal(32) * 100.0

    res = byz_trimmed_mean(deltas, f=2, control_variate=cv, tau=3, eta_outer=0.8, trust_cap=0.30)
    lo = np.min(honest, axis=0)
    hi = np.max(honest, axis=0)
    assert np.all(res.trimmed_mean >= lo - 1e-12)
    assert np.all(res.trimmed_mean <= hi + 1e-12)
    assert abs(res.damping - 0.25) <= 1e-15
    assert res.cv_norm_applied <= 0.30 * float(np.linalg.norm(res.trimmed_mean)) + 1e-12
    assert res.num_kept == 5


def test_4_vtrace_kl_weights_kantorovich_floor() -> None:
    rng = np.random.default_rng(4)
    lr = rng.standard_normal(1024) * 3.0
    adv = rng.standard_normal(1024)
    res = vtrace_kl_weights(lr, adv, clip_low=0.45, clip_high=1.35, kl_max=0.05)
    assert abs(res.kantorovich_lower_bound - 0.75) <= 1e-15
    assert res.ess_ratio >= res.kantorovich_lower_bound - 1e-12
    assert res.kl_estimate >= 0.0
    assert not res.step_accepted
    assert 0.0 < res.gate_scale <= 1.0

    res_ok = vtrace_kl_weights(rng.standard_normal(512) * 0.05, rng.standard_normal(512), kl_max=0.05)
    assert res_ok.step_accepted and res_ok.gate_scale == 1.0


def test_5_online_crc_step_telescoping_bound() -> None:
    s = online_crc_step(lam=0.0, loss=0.0, alpha=0.1, gamma=0.05)
    assert s.lambda_next == 0.0 and s.clamped_at_zero

    rng = np.random.default_rng(5)
    losses = rng.uniform(0.0, 0.3, size=200)
    lams, avg_loss, ub = online_crc_rollout(losses, alpha=0.10, gamma=0.05, lam0=0.0)
    assert np.all(lams >= 0.0)
    assert avg_loss <= ub + 1e-14


def test_6_splitplane_fp6_exact_bijection_all_64() -> None:
    all64 = np.arange(64, dtype=np.uint8)
    p4, p2, n = splitplane_fp6_pack(all64)
    assert n == 64 and p4.size == 32 and p2.size == 16
    recon = splitplane_fp6_unpack(p4, p2, n)
    assert np.array_equal(recon, all64)

    odd = np.array([0, 17, 31, 42, 63], dtype=np.uint8)
    p4_o, p2_o, n_o = splitplane_fp6_pack(odd)
    assert np.array_equal(splitplane_fp6_unpack(p4_o, p2_o, n_o), odd)

    vals = decode_fp6_e3m2(all64)
    assert abs(float(np.max(vals)) - 28.0) <= 1e-15
    assert abs(float(np.min(vals)) + 28.0) <= 1e-15


def test_7_abft_verify_gemm_clean_and_corrupted() -> None:
    rng = np.random.default_rng(7)
    A = rng.standard_normal((32, 64))
    B = rng.standard_normal((64, 24))
    C = A @ B
    clean = abft_verify_gemm(A, B, C)
    assert not clean.detected
    assert clean.max_residual <= 1e-11
    assert 1.0 <= clean.sketch_min_abs <= clean.sketch_max_abs <= 1.5

    C_bad = C.copy()
    C_bad[11, 7] += 0.25
    corrupted = abft_verify_gemm(A, B, C_bad)
    assert corrupted.detected
    assert 7 in corrupted.flagged_columns


def test_8_zigzag_prefix_cp_exact_balance() -> None:
    for prefix_len in (0, 1024, 65536, 917504):
        sched = zigzag_prefix_cp_schedule(prefix_len=prefix_len, chunk_len=32768, cp_size=8)
        assert abs(sched.imbalance_ratio - 1.0) <= 1e-15
        assert all(w == sched.expected_doubled_work for w in sched.rank_doubled_work)
    s_high = zigzag_prefix_cp_schedule(prefix_len=524288, chunk_len=32768, cp_size=8)
    assert s_high.comm_mode == "stationary_kv_pass_q"
    s_low = zigzag_prefix_cp_schedule(prefix_len=0, chunk_len=32768, cp_size=8)
    assert s_low.comm_mode == "pass_kv"


def test_9_buddyslab_kv_alloc_conservation_and_reclaim() -> None:
    lens = [1, 7, 9, 17, 63, 65, 130, 255]
    summary = buddyslab_kv_alloc(lens, b_super=64, b_slab=8)
    assert summary.max_gather_err == 0.0
    assert summary.wasted_tokens_buddyslab < summary.wasted_tokens_single_tier
    assert summary.wasted_tokens_buddyslab <= 7 * len(lens)
    assert summary.frag_ratio_buddyslab < summary.frag_ratio_single_tier

    alloc = BuddySlabKVAllocator(num_superpages=4, b_super=64, b_slab=8, head_dim=4)
    sid = alloc.allocate_sequence(np.ones((24, 4)))
    assert alloc.live_slab_count() == 3
    alloc.evict_slab(sid, 1)
    assert alloc.live_slab_count() == 2


def test_10_ortho_lora_project_dgks_and_pythagoras() -> None:
    rng = np.random.default_rng(10)
    B_prev = rng.standard_normal((64, 12))
    A_new = rng.standard_normal((64, 8))
    res = ortho_lora_project(B_prev, A_new)
    assert res.max_interference <= 1e-13
    assert res.pythagorean_err <= 1e-12
    assert float(np.max(np.abs(res.projected + res.removed - A_new))) <= 1e-13


def test_11_len_norm_ipo_loss_invariance_and_grad() -> None:
    rng = np.random.default_rng(11)
    pw1 = np.array([-1.0, -1.0, -1.0, -0.2])
    rw1 = np.array([-1.5, -1.5, -1.5, -0.2])
    pl1 = np.array([-2.0, -2.0, -0.5])
    rl1 = np.array([-1.8, -1.8, -0.5])
    r1 = len_norm_ipo_loss(pw1, rw1, pl1, rl1, beta=0.1, eta=0.1, anchor_lambda=0.0)

    pw2 = np.array([-1.0] * 9 + [-0.9])
    rw2 = np.array([-1.5] * 9 + [-0.1])
    pl2 = np.array([-2.0] * 6 + [-0.8])
    rl2 = np.array([-1.8] * 6 + [-0.3])
    r2 = len_norm_ipo_loss(pw2, rw2, pl2, rl2, beta=0.1, eta=0.1, anchor_lambda=0.0)
    assert abs(r1.margin_content - r2.margin_content) <= 1e-14
    assert abs(r1.ipo_loss - r2.ipo_loss) <= 1e-14
    assert abs(r1.target_tau - 4.0) <= 1e-14

    pw = rng.standard_normal(7) - 1.0
    rw = rng.standard_normal(7)
    pl = rng.standard_normal(5) - 1.0
    rl = rng.standard_normal(5)
    base = len_norm_ipo_loss(pw, rw, pl, rl, beta=0.2, eta=0.05, anchor_lambda=0.5)
    eps = 1e-6
    for i in range(pw.size):
        p_hi = pw.copy()
        p_lo = pw.copy()
        p_hi[i] += eps
        p_lo[i] -= eps
        fd = (
            len_norm_ipo_loss(p_hi, rw, pl, rl, beta=0.2, eta=0.05, anchor_lambda=0.5).total_loss
            - len_norm_ipo_loss(p_lo, rw, pl, rl, beta=0.2, eta=0.05, anchor_lambda=0.5).total_loss
        ) / (2.0 * eps)
        assert abs(fd - base.grad_pi_logp_w[i]) <= 1e-8


def test_12_hysteresis_migrate_gate_and_embodied_breakeven() -> None:
    g_no = hysteresis_migrate_gate(delta_benefit=14.9, migration_cost=10.0, eta=1.5, total_budget_v=100.0)
    assert not g_no.migrate and g_no.max_migrations_cap == 6

    g_yes = hysteresis_migrate_gate(delta_benefit=18.0, migration_cost=10.0, eta=1.5, total_budget_v=100.0)
    assert g_yes.migrate
    assert abs(g_yes.net_margin - 8.0) <= 1e-15
    assert g_yes.net_margin >= g_yes.certified_min_margin > 0.0

    t_wait = embodied_wait_breakeven_hours(
        t_job_h=2.0,
        p_act_kw=10.0,
        ci_high_g_per_kwh=500.0,
        ci_low_g_per_kwh=200.0,
        p_idle_kw=2.0,
        ci_wait_g_per_kwh=400.0,
        c_emb_g_per_h=700.0,
    )
    assert abs(t_wait - (6000.0 / 1500.0)) <= 1e-14
