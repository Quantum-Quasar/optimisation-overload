"""
Thorough pytest suite for JumpFSM-MaskCache (Wave 32).
"""

from __future__ import annotations

import os
import subprocess
import numpy as np
import pytest

import sim


@pytest.fixture(scope="module")
def vocab_and_fsms():
    vocab = sim.StructuredVocab(sim.VOCAB_SIZE)
    fsms = sim.build_schema_fsms(vocab)
    return vocab, fsms


def test_bitset_pack_unpack_exactness():
    """Packed uint64 bitset over V=128,256 has exact size and lossless membership."""
    ids = [0, 1, 63, 64, 65, 511, 1024, 65_535, 128_255]
    bs = sim.pack_bitset(ids, sim.VOCAB_SIZE)
    assert bs.dtype == np.uint64
    assert len(bs) == sim.BITSET_WORDS == 2004
    assert bs.nbytes == sim.BITSET_BYTES_PER_STATE == 16_032
    assert sim.bitset_allowed_ids(bs) == sorted(ids)
    for tid in ids:
        assert sim.bitset_contains(bs, tid)
    assert not sim.bitset_contains(bs, 2)
    assert not sim.bitset_contains(bs, 128_254)


def test_jump_forward_exact_token_equivalence(vocab_and_fsms):
    """JumpFSM-MaskCache emits bit-for-bit identical token sequences to step-by-step FSM."""
    _, fsms = vocab_and_fsms
    for name, fsm in fsms.items():
        for seed in range(64):
            t_step = sim.decode_step_by_step_fsm(fsm, np.random.default_rng(100 + seed))
            t_jump = sim.decode_jump_fsm(fsm, np.random.default_rng(100 + seed))
            assert t_jump.tokens == t_step.tokens, f"Token mismatch in {name} seed={seed}"
            assert t_jump.text == t_step.text
            assert t_jump.valid is True
            assert t_jump.llm_forward_steps + t_jump.jumped_tokens == t_jump.total_tokens
            assert t_jump.llm_forward_steps < t_step.llm_forward_steps


def test_hundred_percent_schema_validity(vocab_and_fsms):
    """All constrained FSM decoders achieve 100.0% strict JSON + schema validity."""
    _, fsms = vocab_and_fsms
    for name, fsm in fsms.items():
        res = sim.evaluate_workload(fsm, batch_size=16, num_trials=64, seed=42)
        assert res["JumpFSM-MaskCache"].validity_rate == 1.0
        assert res["Uncached-FSM"].validity_rate == 1.0
        assert res["Naive-PerToken-Regex"].validity_rate == 1.0
        assert res["JumpFSM-MaskCache"].exact_equiv_mismatches == 0


def test_unconstrained_sampling_fails_and_degrades_with_depth(vocab_and_fsms):
    """Unconstrained sampling produces non-zero invalid JSON, worsening on deeper schemas."""
    _, fsms = vocab_and_fsms
    r_flat = sim.evaluate_workload(fsms["flat_api"], batch_size=32, num_trials=200, seed=99)
    r_deep = sim.evaluate_workload(fsms["deep_array"], batch_size=32, num_trials=200, seed=99)
    v_flat = r_flat["Unconstrained-Sampling"].validity_rate
    v_deep = r_deep["Unconstrained-Sampling"].validity_rate
    assert v_flat < 0.95
    assert v_deep < v_flat
    assert v_deep < 0.70


def test_throughput_dominance_across_batch_sizes(vocab_and_fsms):
    """JumpFSM-MaskCache beats all 3 baselines in valid tok/s across B=1, 8, 32, 64."""
    _, fsms = vocab_and_fsms
    fsm = fsms["nested_tool"]
    for b in [1, 8, 32, 64]:
        res = sim.evaluate_workload(fsm, batch_size=b, num_trials=64, seed=2026)
        jf = res["JumpFSM-MaskCache"]
        uf = res["Uncached-FSM"]
        nr = res["Naive-PerToken-Regex"]
        uc = res["Unconstrained-Sampling"]
        assert jf.valid_tok_per_s > 3.5 * uf.valid_tok_per_s
        assert jf.valid_tok_per_s > 9.0 * nr.valid_tok_per_s
        assert jf.valid_tok_per_s > 3.0 * uc.valid_tok_per_s
        assert jf.mask_overhead_pct < 1.5


def test_bpe_boundary_drift_graveyard(vocab_and_fsms):
    """Splitting merged BPE structural token ': ' into ':' + ' ' diverges in token IDs."""
    _, fsms = vocab_and_fsms
    gy = sim.run_graveyard_experiments(fsms)
    g4 = gy["g4_bpe_boundary_drift"]
    assert g4["decoded_text_identical"] is True
    assert g4["token_ids_diverged"] is True
    assert len(g4["canonical_token_ids"]) == 1
    assert len(g4["naive_split_token_ids"]) == 2


def test_deterministic_reproducibility():
    """Repeated runs of run_full_benchmark() yield bit-exact identical metrics."""
    r1 = sim.run_full_benchmark()
    r2 = sim.run_full_benchmark()
    for method in r1["headline_b32"]:
        assert r1["headline_b32"][method] == r2["headline_b32"][method]
    assert r1["graveyard"] == r2["graveyard"]


def test_lean_proofs_compile_cleanly():
    """Lean 4 proofs compile with zero errors using /home/spark/.elan/bin/lean."""
    lab_dir = os.path.dirname(os.path.abspath(__file__))
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", os.path.join(lab_dir, "proofs.lean")],
        cwd=lab_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean failed: {proc.stdout}\n{proc.stderr}"
