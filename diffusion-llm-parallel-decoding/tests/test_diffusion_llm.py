"""Unit, coherence-parity, and graveyard tests for `diffusion-llm-parallel-decoding`."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from coherence_sim import simulate_block_diffusion_trajectory
from decoders import (
    run_blockdiff_ent_remask,
    run_causal_ar,
    run_eagle3_specdec,
    run_full_bidirectional_mdlm,
)
from model_fabric import default_h100_8b_profile


def test_h100_8b_roofline_and_kv_cache_math():
    p = default_h100_8b_profile()
    assert p.weight_bytes == pytest.approx(16.0e9)
    assert p.kv_bytes_per_token == pytest.approx(131072.0)

    # Batch=1 AR decode is memory-bandwidth bound
    ms_1, _, _, comp_1 = p.forward_step_ms(q_tokens=1, kv_tokens=2048)
    assert comp_1 is False
    assert 5.0 < ms_1 < 6.5

    # BlockDiff B=64 stays memory-bound (~same latency as q=1!)
    ms_64, _, _, comp_64 = p.forward_step_ms(q_tokens=64, kv_tokens=2048)
    assert comp_64 is False
    assert ms_64 == pytest.approx(ms_1)

    # Full bidirectional L=4608 is heavily compute-bound
    ms_full, _, _, comp_full = p.forward_step_ms(q_tokens=4608, kv_tokens=4608)
    assert comp_full is True
    assert ms_full > 20.0 * ms_64


def test_four_way_decoder_ordering_at_2k_and_4k():
    p = default_h100_8b_profile()
    for lp in (2048, 4096):
        ar = run_causal_ar(p, prompt_len=lp, gen_len=512)
        eagle = run_eagle3_specdec(p, prompt_len=lp, gen_len=512, gamma=5, acceptance_alpha=0.78)
        mdlm = run_full_bidirectional_mdlm(p, prompt_len=lp, gen_len=512, pair_fraction=0.25, k_unmask=4, seed=42)
        blk = run_blockdiff_ent_remask(p, prompt_len=lp, gen_len=512, block_size=64, pair_fraction=0.25, seed=42)

        assert blk.throughput_tok_per_s > eagle.throughput_tok_per_s > ar.throughput_tok_per_s > mdlm.throughput_tok_per_s
        assert blk.coherence_violation_rate == 0.0
        assert ar.coherence_violation_rate == 0.0
        assert eagle.coherence_violation_rate == 0.0
        assert blk.total_tflops < mdlm.total_tflops / 50.0


def test_graveyard_g1_full_mdlm_crossover_length():
    p = default_h100_8b_profile()
    ar = run_causal_ar(p, prompt_len=2048, gen_len=512)
    eagle = run_eagle3_specdec(p, prompt_len=2048, gen_len=512)
    l_ar = p.full_mdlm_crossover_length(k_unmask=4.0, ref_tok_per_s=ar.throughput_tok_per_s)
    l_eagle = p.full_mdlm_crossover_length(k_unmask=4.0, ref_tok_per_s=eagle.throughput_tok_per_s)
    assert l_eagle < l_ar <= 1024


def test_graveyard_g2_greedy_parallel_coherence_collapse():
    greedy = simulate_block_diffusion_trajectory(
        gen_len=512, block_size=64, pair_fraction=0.40, mode="greedy_parallel", fixed_k=8, seed=42
    )
    guarded = simulate_block_diffusion_trajectory(
        gen_len=512, block_size=64, pair_fraction=0.40, mode="ent_remask", seed=42
    )
    assert greedy.coherence_violation_rate > 0.40
    assert guarded.coherence_violation_rate == 0.0
    assert guarded.terminated_cleanly is True


def test_graveyard_g3_small_block_size_ceiling():
    p = default_h100_8b_profile()
    eagle = run_eagle3_specdec(p, prompt_len=2048, gen_len=512, gamma=5, acceptance_alpha=0.78)
    b4 = run_blockdiff_ent_remask(p, prompt_len=2048, gen_len=512, block_size=4, pair_fraction=0.25, seed=42)
    b64 = run_blockdiff_ent_remask(p, prompt_len=2048, gen_len=512, block_size=64, pair_fraction=0.25, seed=42)
    assert b4.effective_k <= 2.5
    assert b4.throughput_tok_per_s < eagle.throughput_tok_per_s < b64.throughput_tok_per_s


def test_graveyard_g4_unbounded_remask_non_termination():
    bad = simulate_block_diffusion_trajectory(
        gen_len=512, block_size=64, pair_fraction=0.25, mode="unbounded_remask",
        tau_unmask=0.80, tau_remask=0.90, seed=42
    )
    good = simulate_block_diffusion_trajectory(
        gen_len=512, block_size=64, pair_fraction=0.25, mode="ent_remask",
        tau_unmask=0.80, tau_remask=0.55, max_remasks_per_pos=1, seed=42
    )
    assert bad.terminated_cleanly is False
    assert good.terminated_cleanly is True
    assert bad.total_steps > 20 * good.total_steps


def test_claim_json_and_lean_hygiene():
    claim = json.loads((LAB_DIR / "claim.json").read_text())
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "diffusion-llm-parallel-decoding"
    not_promising = [c for c in claim["claims"] if c["verdict"] == "NOT_PROMISING"]
    assert len(not_promising) >= 3

    lean_raw = (LAB_DIR / "proofs.lean").read_text()
    lean_clean = re.sub(r"/-.*?-/", "", lean_raw, flags=re.S)
    lean_clean = re.sub(r"--.*", "", lean_clean)
    assert "sorry" not in lean_clean
    assert "import Mathlib" not in lean_clean
    assert "axiom " not in lean_clean
    assert len(re.findall(r"\btheorem\s+\w+", lean_clean)) >= 6
