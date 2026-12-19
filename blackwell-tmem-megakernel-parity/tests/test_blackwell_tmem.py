"""Unit, allocator, roofline, graveyard, and exact-parity tests for `blackwell-tmem-megakernel-parity`."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

_LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from benchmarks import run_benchmark_matrix  # noqa: E402
from hardware_model import (  # noqa: E402
    B200_SPEC,
    H100_SPEC,
    DecodeWorkload,
    allocate_megakernel_resources,
    compute_adasplit_kv,
    simulate_decode_step,
)
from parity_sim import (  # noqa: E402
    build_ragged_kivi_quest_cache,
    run_exact_parity_suite,
    tmem_fuse_mega_decode,
    unfused_reference_decode,
)


def test_hopper_c1_spill_cliff_unavoidable():
    """On Hopper (0 KB TMEM), fused KIVI+Quest + Top-p/XGrammar (260 regs) spills under both uniform and setmaxnreg."""
    uni = allocate_megakernel_resources(H100_SPEC, "uniform_no_setmaxnreg")
    asym = allocate_megakernel_resources(H100_SPEC, "hopper_persistent_mega")

    assert uni.cons_total_req_equiv == 260
    assert uni.rf_spill_regs_per_cons_thread == 92
    assert uni.wasted_prod_regs == 16384
    assert uni.triggers_c1_spill and not uni.feasible_zero_spill

    assert asym.total_rf_allocated == 128 * 40 + 256 * 232 == 64512
    assert asym.rf_spill_regs_per_cons_thread == 28
    assert asym.triggers_c1_spill and not asym.feasible_zero_spill


def test_blackwell_tmem_zero_spill_and_budget_expansion():
    """Blackwell TMEM (256 KB) offloads 112 cells/thread x 2 stages = 224 KB <= 256 KB, achieving 0 spills."""
    alloc = allocate_megakernel_resources(B200_SPEC, "tmem_fuse_mega")

    assert alloc.tmem_stages == 2
    assert alloc.tmem_used_kb == 224
    assert alloc.tmem_overflow_kb == 0
    assert alloc.smem_used_kb == 160
    assert alloc.smem_overflow_kb == 0
    assert alloc.rf_spill_regs_per_cons_thread == 0
    assert alloc.effective_cons_budget == 312
    assert alloc.total_rf_allocated == 56320 <= B200_SPEC.rf_regs_per_sm
    assert alloc.feasible_zero_spill and not alloc.triggers_c1_spill


def test_overfused_three_stage_tmem_overflow_cliff():
    """Over-fusing 3 TMEM stages demands 336 KB > 256 KB, evicting 80 cells/thread back to RF."""
    alloc = allocate_megakernel_resources(B200_SPEC, "tmem_overfused_3stage")
    assert alloc.tmem_used_kb == 336
    assert alloc.tmem_overflow_kb == 80
    assert alloc.cons_rf_req_after_tmem == 228
    assert alloc.rf_spill_regs_per_cons_thread == 28
    assert alloc.triggers_c1_spill

    w = DecodeWorkload(batch_size=32, seq_len=65536)
    t_2stg = simulate_decode_step(B200_SPEC, w, "tmem_fuse_mega")
    t_3stg = simulate_decode_step(B200_SPEC, w, "tmem_overfused_3stage")
    assert t_3stg.total_us / t_2stg.total_us > 5.0


def test_uniform_no_setmaxnreg_high_state_grammar_spill():
    """Without setmaxnreg, uniform 168 regs/thread spills 16 regs in high-state grammar mode even on B200."""
    alloc_uni = allocate_megakernel_resources(B200_SPEC, "uniform_no_setmaxnreg", high_state_grammar=True)
    alloc_asym = allocate_megakernel_resources(B200_SPEC, "tmem_fuse_mega", high_state_grammar=True)
    assert alloc_uni.rf_spill_regs_per_cons_thread == 16
    assert alloc_uni.wasted_prod_regs == 16384
    assert alloc_asym.rf_spill_regs_per_cons_thread == 0

    w = DecodeWorkload(batch_size=32, seq_len=65536, high_state_grammar=True)
    t_uni = simulate_decode_step(B200_SPEC, w, "uniform_no_setmaxnreg")
    t_asym = simulate_decode_step(B200_SPEC, w, "tmem_fuse_mega")
    assert t_uni.total_us / t_asym.total_us > 3.0


def test_tiny_grid_underutilization_and_adasplit_kv_recovery():
    """On B=1, L=256K (8 CTAs < 148 SMs), static persistent inverts slower than unfused; AdaSplit-KV recovers."""
    w = DecodeWorkload(batch_size=1, seq_len=262144)
    split = compute_adasplit_kv(1, 8, 262144, B200_SPEC.num_sms)
    assert split == 18

    t_unf = simulate_decode_step(B200_SPEC, w, "unfused_multi_kernel")
    t_stat = simulate_decode_step(B200_SPEC, w, "tmem_fuse_mega_static_grid")
    t_mega = simulate_decode_step(B200_SPEC, w, "tmem_fuse_mega")

    assert t_stat.active_sms == 8
    assert t_stat.sm_utilization < 0.06
    assert t_stat.total_us > t_unf.total_us  # Regime inversion!
    assert t_mega.active_sms == 144
    assert t_mega.total_us < t_unf.total_us
    assert t_stat.total_us / t_mega.total_us > 3.5


@pytest.mark.parametrize("seq_len", [4096, 16384, 65536, 131072, 262144])
def test_b200_tmem_mega_dominates_unfused_and_hopper(seq_len: int):
    """Across L=4K..256K at B=32, B200 TMEM-Fuse-Mega beats both B200 unfused and Hopper persistent mega."""
    w = DecodeWorkload(batch_size=32, seq_len=seq_len)
    b200_unf = simulate_decode_step(B200_SPEC, w, "unfused_multi_kernel")
    b200_mega = simulate_decode_step(B200_SPEC, w, "tmem_fuse_mega")
    h100_unf = simulate_decode_step(H100_SPEC, w, "unfused_multi_kernel")
    h100_mega = simulate_decode_step(H100_SPEC, w, "hopper_persistent_mega")

    assert b200_mega.total_us < b200_unf.total_us
    assert h100_mega.total_us > h100_unf.total_us * 2.5
    assert h100_mega.total_us / b200_mega.total_us > 10.0


def test_exact_parity_suite_all_regimes():
    """Exact FP64/FP32 parity across standard, 99%-masked, near-uniform, single-spike, and greedy regimes."""
    report = run_exact_parity_suite(seed=2026)
    assert report.passed
    assert report.num_cases == 30
    assert report.quest_page_mismatches == 0
    assert report.max_attn_abs_err_fp64 < 1e-13
    assert report.max_attn_abs_err_fp32_tmem < 1e-5
    assert report.xgrammar_mask_violations == 0
    assert report.topp_token_mismatches == 0
    assert report.max_prob_tvd < 1e-14


def test_exact_parity_single_valid_token_edge_case():
    """Adversarial XGrammar bitmask allowing exactly 1 token must return that token with probability 1.0."""
    rng = np.random.default_rng(7)
    cache = build_ragged_kivi_quest_cache([97], head_dim=32, page_size=32, seed=7)
    q = rng.standard_normal(32)
    w_lm = rng.standard_normal((32, 512))
    mask = np.zeros(512, dtype=bool)
    mask[317] = True

    _, _, ref_dist, ref_tok = unfused_reference_decode(q, cache, 0, 2, w_lm, mask, 0.9, 0.5)
    _, _, fus_dist, fus_tok = tmem_fuse_mega_decode(q, cache, 0, 2, w_lm, mask, 0.9, 0.5)

    assert ref_tok == 317 and fus_tok == 317
    assert np.isclose(fus_dist[317], 1.0, atol=1e-15)
    assert np.allclose(ref_dist, fus_dist, atol=1e-15)


def test_benchmark_matrix_and_claim_json_schema():
    """Verify benchmark matrix determinism and canonical v1 claim.json schema."""
    r1 = run_benchmark_matrix()
    r2 = run_benchmark_matrix()
    assert r1["core_rows"] == r2["core_rows"]
    assert r1["batch_rows"] == r2["batch_rows"]

    claim_path = os.path.join(_LAB_DIR, "claim.json")
    with open(claim_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["schema_version"] == "1.0"
    assert data["lab"] == "blackwell-tmem-megakernel-parity"
    assert len(data["claims"]) >= 5
    not_promising = [c for c in data["claims"] if c["verdict"] == "NOT_PROMISING"]
    assert len(not_promising) >= 3
