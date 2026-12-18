"""Unit and exactness parity tests for fsm-cfg-constrained-overhead."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cpp_bridge import CppGrammarEngine, bench_ambiguous_state_explosion
from engine_ref import ReferencePDA
from grammars import (
    build_json_flat_grammar,
    build_json_nested_grammar,
    build_sample_outputs,
    build_sql_arith_grammar,
)
from speculative_sim import (
    evaluate_cpu_gpu_overlap,
    evaluate_speculative_grammar_decoding,
    measure_fast_forward,
)
from vocab import encode_greedy, generate_bpe_vocab


@pytest.fixture(scope="module")
def vocab_small():
    return generate_bpe_vocab(4096, seed=42)


@pytest.mark.parametrize(
    "builder",
    [build_json_flat_grammar, build_json_nested_grammar, build_sql_arith_grammar],
    ids=["json_flat", "json_nested", "sql_arith"],
)
def test_bit_exact_mask_parity_against_python_oracle(builder, vocab_small):
    """All C++20 engines must produce 0 bit mismatches vs. pure-Python RPDA oracle."""
    g = builder()
    samples = build_sample_outputs()
    tids = encode_greedy(vocab_small, samples[g.name])

    ref = ReferencePDA(g)
    eng = CppGrammarEngine(g, vocab_small)
    try:
        ref_s = ref.initial_stacks()
        eng.reset()
        eng.clear_prefix_cache()
        for step, tid in enumerate(tids):
            m_ref = bytes(ref.compute_mask(ref_s, vocab_small))
            for mode in ("naive", "xgrammar", "trie", "trie_cached"):
                m_cpp = eng.mask_bytes(mode)
                assert m_cpp == m_ref, (
                    f"Bit mismatch for {g.name} mode={mode} at step={step} tok={vocab_small.tokens[tid]!r}"
                )
            assert eng.forced_prefix() == ref.forced_prefix(ref_s)
            ref_s = ref.advance_bytes(ref_s, vocab_small.tokens[tid])
            assert eng.advance(tid)
        assert ref.is_complete(ref_s)
        assert eng.is_complete()
    finally:
        eng.close()


def test_grammar_rejects_invalid_inputs(vocab_small):
    """PDA must reject schema violations, invalid enums, and unbalanced SQL parentheses."""
    g_json = build_json_nested_grammar()
    eng_j = CppGrammarEngine(g_json, vocab_small)
    try:
        # Invalid enum value "invalid_status"
        bad_json = b'{"id": 1, "name": "ok", "status": "unknown"'
        tids = encode_greedy(vocab_small, bad_json)
        eng_j.reset()
        ok = all(eng_j.advance(t) for t in tids)
        assert not ok, "Engine should reject invalid enum value"
    finally:
        eng_j.close()

    g_sql = build_sql_arith_grammar()
    eng_s = CppGrammarEngine(g_sql, vocab_small)
    try:
        # Unbalanced closing parenthesis
        bad_sql = b"SELECT id FROM orders WHERE (age > 18))"
        tids = encode_greedy(vocab_small, bad_sql)
        eng_s.reset()
        ok = all(eng_s.advance(t) for t in tids)
        assert not ok, "Engine should reject unbalanced closing parenthesis"
    finally:
        eng_s.close()


def test_speculative_persistent_stack_rollback_exactness(vocab_small):
    """Speculative K-token fork and O(1) rollback must preserve exact PDA state."""
    g = build_json_nested_grammar()
    tids = encode_greedy(vocab_small, build_sample_outputs()["json_nested"])
    eng = CppGrammarEngine(g, vocab_small)
    try:
        for k in (4, 8, 16):
            us_step, exact = eng.bench_speculative_k(
                tids, k=k, accept_len=k // 2, mode="xgrammar", repeats=3
            )
            assert exact is True
            assert us_step > 0.0
    finally:
        eng.close()


def test_fast_forward_step_reduction(vocab_small):
    """Fast-forwarding forced structural prefixes must reduce JSON LLM steps by >40%."""
    samples = build_sample_outputs()
    for builder, min_reduction in [
        (build_json_flat_grammar, 40.0),
        (build_json_nested_grammar, 50.0),
        (build_sql_arith_grammar, 5.0),
    ]:
        g = builder()
        eng = CppGrammarEngine(g, vocab_small)
        try:
            ff = measure_fast_forward(eng, vocab_small, samples[g.name])
            assert ff.step_reduction_pct >= min_reduction
            assert ff.forced_spans >= 3
        finally:
            eng.close()


def test_adaptive_bitmask_compression_and_dead_ends(vocab_small):
    """Verify adaptive cache compression and all quantitative dead-end invariants."""
    g = build_json_nested_grammar()
    eng = CppGrammarEngine(g, vocab_small)
    try:
        st = eng.get_stats()
        assert st.adaptive_bytes < st.dense_bytes
        assert st.dense_bytes / st.adaptive_bytes > 2.5
    finally:
        eng.close()

    # Dead-end 1 & 2: Async overlap vs sync barrier
    ov_naive = evaluate_cpu_gpu_overlap(3800.0, "naive", 2500.0, batch_size=1, cpu_threads=1)
    ov_xg = evaluate_cpu_gpu_overlap(42.0, "xgrammar", 2500.0, batch_size=1, cpu_threads=1)
    assert ov_naive.stalls_gpu_async is True
    assert ov_xg.async_overhead_pct == 0.0
    assert ov_xg.sync_overhead_pct > 7.0

    # Dead-end 3: Ambiguous CFG exponential state explosion
    rows = bench_ambiguous_state_explosion(max_depth=14)
    for d, u_st, _, d_st, _ in rows:
        assert u_st == (1 << d)
        assert d_st == 2

    # Dead-end 4: Unconstrained speculative drafting collapses below 1.0x at >99% sparsity
    specs = evaluate_speculative_grammar_decoding(
        gpu_target_tpot_ms=11.0, draft_k=8, base_alpha=0.80, mask_us_per_tok=42.0
    )
    assert specs[1].speedup_vs_ar < 1.0
    assert specs[2].speedup_vs_ar < 1.0
    assert specs[3].speedup_vs_ar > 2.5
    assert specs[4].speedup_vs_ar > 3.5
