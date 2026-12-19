"""Pytest suite (>=6 thorough tests) for `frontier-opt-r3-jacobi-lookahead-fixedpoint`."""

from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    StructuredAutoregressiveModel,
    decode_jacobi,
    decode_lookahead_ngram,
    decode_sequential,
    decode_ungated_parallel_graveyard,
    run_benchmark_suite,
)


def _by_prefix(rows: list[dict], prefix: str) -> dict:
    for r in rows:
        if r["method"].startswith(prefix):
            return r
    raise KeyError(prefix)


def test_100_pct_bit_exact_greedy_across_all_workloads():
    suite = run_benchmark_suite(gen_len=160)
    for mode, rows in suite.items():
        seq = _by_prefix(rows, "Sequential-Greedy")
        jac = _by_prefix(rows, "Jacobi-FixedPoint(W=8)")
        lah = _by_prefix(rows, "Lookahead-NGram")
        assert seq["bit_exact"] is True
        assert jac["bit_exact"] is True and jac["exact_matches"] == 160
        assert lah["bit_exact"] is True and lah["exact_matches"] == 160


def test_token_for_token_equality_on_multiple_seeds():
    prompt = [10, 20, 30, 40, 50, 12, 24, 36, 48]
    for seed in (1, 17, 42, 99):
        model = StructuredAutoregressiveModel(mode="code_json", seed=seed)
        ref_out, _ = decode_sequential(model, prompt, 120)
        jac_out, m_jac = decode_jacobi(model, prompt, 120, ref_out, window=8)
        lah_out, m_lah = decode_lookahead_ngram(model, prompt, 120, ref_out)
        assert jac_out == ref_out and m_jac.bit_exact
        assert lah_out == ref_out and m_lah.bit_exact


def test_lookahead_achieves_1_8x_to_3_5x_speedup_with_zero_draft_model():
    suite = run_benchmark_suite(gen_len=160)
    lah_code = _by_prefix(suite["code_json"], "Lookahead-NGram")
    lah_prose = _by_prefix(suite["prose"], "Lookahead-NGram")
    assert 2.8 <= lah_code["speedup_vs_seq"] <= 4.0
    assert 2.0 <= lah_prose["speedup_vs_seq"] <= 3.5
    assert lah_code["forward_passes"] < 60
    assert lah_prose["forward_passes"] < 75


def test_worst_case_never_exceeds_sequential_forward_passes():
    suite = run_benchmark_suite(gen_len=160)
    for mode, rows in suite.items():
        for r in rows:
            if not r["method"].startswith("Ungated"):
                assert r["forward_passes"] <= 160
                assert r["speedup_vs_seq"] >= 1.0


def test_graveyard_ungated_parallel_breaks_exactness():
    prompt = [10, 20, 30, 40, 50, 60]
    model = StructuredAutoregressiveModel(mode="code_json", seed=42)
    ref_out, _ = decode_sequential(model, prompt, 120)
    _, m_ung = decode_ungated_parallel_graveyard(model, prompt, 120, ref_out, window=8)
    assert m_ung.bit_exact is False
    assert m_ung.exact_matches < 25


def test_graveyard_high_entropy_collapses_lookahead_speedup():
    suite = run_benchmark_suite(gen_len=160)
    lah_he = _by_prefix(suite["high_entropy"], "Lookahead-NGram")
    assert lah_he["bit_exact"] is True
    assert lah_he["speedup_vs_seq"] < 1.10


def test_graveyard_oversized_window_burns_compute_without_gain():
    suite = run_benchmark_suite(gen_len=160)
    big = _by_prefix(suite["code_json"], "Jacobi-FixedPoint(W=64)")
    lah = _by_prefix(suite["code_json"], "Lookahead-NGram")
    assert big["avg_verify_width"] > 45.0
    assert big["total_token_evals"] > 2.5 * lah["total_token_evals"]
    assert big["speedup_vs_seq"] < lah["speedup_vs_seq"]


def test_deterministic_reproducibility():
    s1 = run_benchmark_suite(gen_len=160)
    s2 = run_benchmark_suite(gen_len=160)
    assert s1 == s2
