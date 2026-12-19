"""Unit and parity tests for constrained-fsm-grammar-mask-zero."""

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    apply_mask_to_probs,
    build_structured_json_pda,
    evaluate_speculative_fsm_verification,
    fused_csr_bitset_mask,
    latency_and_memory_model,
    verify_bitset_exact_parity,
)


def test_zero_mismatches_all_states_and_stacks():
    fsm, truth = build_structured_json_pda(num_states=16, vocab_size=2048, num_equiv_classes=4, seed=42)
    assert verify_bitset_exact_parity(fsm, truth) == 0


def test_stack_dependent_cd_tokens_only_enabled_when_stack_nonempty():
    fsm, _ = build_structured_json_pda(num_states=8, vocab_size=1024, num_equiv_classes=4, seed=9)
    for s in range(fsm.num_states):
        m0 = fused_csr_bitset_mask(fsm, s, stack_depth=0)
        m1 = fused_csr_bitset_mask(fsm, s, stack_depth=1)
        cd = fsm.cd_add_when_stack_nonempty[s]
        assert not np.any(m0[cd])
        assert np.all(m1[cd])


def test_masked_probs_zero_outside_mask_and_sum_to_one():
    rng = np.random.default_rng(123)
    logits = rng.normal(0.0, 2.0, size=512)
    mask = np.zeros(512, dtype=bool)
    mask[[3, 17, 42, 100]] = True
    probs = apply_mask_to_probs(logits, mask)
    assert abs(float(np.sum(probs)) - 1.0) < 1e-14
    assert float(np.sum(probs[~mask])) == 0.0


def test_speculative_fsm_exact_tvd_and_zero_violations():
    fsm, _ = build_structured_json_pda(num_states=16, vocab_size=2048, num_equiv_classes=4, seed=42)
    spec = evaluate_speculative_fsm_verification(fsm, num_steps=100, tree_nodes=16, seed=42)
    assert spec["exact_max_tvd"] < 1e-14
    assert spec["exact_grammar_violations"] == 0.0
    assert spec["exact_mean_accept"] > spec["unconstrained_mean_accept"] * 4.0


def test_memory_compression_and_latency_speedup():
    m = latency_and_memory_model(num_states=4096, vocab_size=128_000, equiv_dedup_factor=4)
    assert m["memory_compression_x"] > 100.0
    assert m["mask_speedup_x"] > 500.0
    assert m["gpu_csr_mask_ms"] < 0.05
