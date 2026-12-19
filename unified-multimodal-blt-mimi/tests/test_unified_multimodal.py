"""Unit and parity tests for unified-multimodal-blt-mimi (UniDyn-TokenFree)."""

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from config import BACKBONE, MODALITY, REGIMES
from kkt_allocator import ModalityConstraint, solve_kkt_budget, verify_kkt_optimality
from modalities import (
    audio_tokens_and_kv,
    build_synthetic_byte_stream,
    exact_blt_crossover_patch_size,
    patch_fixed_stride,
    patch_monotonic_relative,
    patch_unguarded_global,
    rev_delta_paging_dram_mb,
    st_submod_peak_sim_mb,
)
from simulator import METHODS, run_all_benchmarks, simulate_regime_method


def test_blt_guarded_lossless_and_bounds():
    raw, ent = build_synthetic_byte_stream(4096, 3.46, is_base64=True)
    patches = patch_monotonic_relative(raw, ent)
    assert b"".join(patches) == raw
    for p in patches[:-1]:
        assert MODALITY.blt_min_patch <= len(p) <= MODALITY.blt_max_patch
    assert len(patches) <= (len(raw) + MODALITY.blt_min_patch - 1) // MODALITY.blt_min_patch


def test_blt_unguarded_collapses_on_base64():
    raw, ent = build_synthetic_byte_stream(4096, 3.46, is_base64=True)
    ug = patch_unguarded_global(raw, ent)
    mean_patch = len(raw) / len(ug)
    assert mean_patch < 1.25


def test_fixed_stride_utf8_breaks():
    sample = ("नमस्ते दुनिया 🚀 def f(x): return x+1\n" * 40).encode("utf-8")
    _, broken_rate = patch_fixed_stride(sample, stride=6)
    assert broken_rate > 0.45


def test_blt_crossover_p_star():
    p_star = exact_blt_crossover_patch_size(BACKBONE, seq_bytes=4096)
    assert 4.0 < p_star < 4.7


def test_mimi_audio_kv_54x_ratio():
    mimi = audio_tokens_and_kv(60.0, 12.5, 8, True)
    flat75 = audio_tokens_and_kv(60.0, 75.0, 9, False)
    assert abs((flat75["kv_mib"] / mimi["kv_mib"]) - 54.0) < 1e-9
    assert mimi["phoneme_acc"] >= 0.96


def test_rev_delta_paging_and_st_submod_memory():
    dram = rev_delta_paging_dram_mb(64, int8_deltas=True)
    assert dram["cr_vs_raw_vit"] > 9.0
    assert dram["cr_vs_full_kv"] > 576.0
    assert BACKBONE.pre_llm_offload_ratio == 64.0

    sim = st_submod_peak_sim_mb(64 * 576)
    assert sim["mem_reduction_x"] > 3600.0


def test_kkt_allocator_feasibility_and_optimality():
    cs = [
        ModalityConstraint("text", 1.2, 100.0, 500, 2000),
        ModalityConstraint("audio", 1.5, 60.0, 200, 600),
        ModalityConstraint("vision", 1.0, 120.0, 300, 1500),
    ]
    res = solve_kkt_budget(cs, budget=2000)
    assert res.feasible
    assert res.total_allocated == 2000
    chk = verify_kkt_optimality(cs, res.allocations, res.dual_lambda, 2000)
    assert chk["primal_violation"] == 0.0
    assert chk["bound_violation"] == 0.0
    assert chk["max_stationarity_gap"] < 0.05

    infeas = solve_kkt_budget(cs, budget=800)
    assert not infeas.feasible


def test_unidyn_dominates_all_regimes():
    bench = run_all_benchmarks()
    for rname, rdata in bench["results"].items():
        base = rdata["fixed_bpe_75hz_vit"]
        opt = rdata["unidyn_tokenfree_kkt"]
        assert opt["all_floors_satisfied"], f"Failed floors in {rname}"
        assert opt["kv_hbm_mib"] < base["kv_hbm_mib"]
        assert opt["total_flops_gflop"] < base["total_flops_gflop"]
        assert opt["ttft_ms"] < base["ttft_ms"]
        assert opt["m2e_audio_p95_ms"] < 300.0
        assert opt["vision_fastpan_blur_patches"] == 0.0


def test_graveyard_extreme_low_budget_independent_fails():
    regime = REGIMES["extreme_low_budget"]
    indep = simulate_regime_method(regime, "independent_per_modality_opt")
    opt = simulate_regime_method(regime, "unidyn_tokenfree_kkt")
    assert not indep.all_floors_satisfied
    assert indep.audio_phoneme_acc < 0.85
    assert indep.vision_ocr_survival < 0.75
    assert opt.all_floors_satisfied
    assert opt.n_total == 1400


def test_all_methods_present():
    assert set(METHODS) == {
        "fixed_bpe_75hz_vit",
        "naive_unguarded_concat",
        "independent_per_modality_opt",
        "unidyn_tokenfree_kkt",
    }
