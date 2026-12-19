"""Unit and parity tests for medusa-eagle-multihead-tree-opt."""

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    AcceptanceModel,
    B200_SPEC,
    build_optimal_eagle_tree,
    build_uniform_kary_tree,
    exact_speculative_verify_tvd,
    roofline_dynamic_controller,
    throughput_tok_s,
)


def test_exact_speculative_tvd_zero():
    tvd = exact_speculative_verify_tvd(vocab_size=64, num_trials=100, seed=7)
    assert tvd < 1e-14


def test_optimal_tree_is_prefix_closed():
    acc = AcceptanceModel()
    tree = build_optimal_eagle_tree(32, 6, acc, conditioned=True)
    assert tree.size == 32
    node_set = set(tree.nodes)
    for path in tree.nodes:
        if len(path) > 1:
            assert path[:-1] in node_set, f"Missing parent {path[:-1]} for {path}"


def test_optimal_tree_strictly_beats_uniform_kary():
    acc = AcceptanceModel()
    for m in (8, 16, 32, 64):
        opt = build_optimal_eagle_tree(m, 6, acc, conditioned=True)
        kary = build_uniform_kary_tree(m, 3, 6, acc, conditioned=True)
        assert opt.expected_tokens > kary.expected_tokens


def test_eagle_conditioned_beats_independent_heads():
    acc = AcceptanceModel()
    eagle = build_optimal_eagle_tree(32, 6, acc, conditioned=True)
    indep = build_optimal_eagle_tree(32, 6, acc, conditioned=False)
    assert eagle.expected_tokens > indep.expected_tokens * 1.25


def test_dynamic_controller_never_worse_than_ar():
    acc = AcceptanceModel()
    for b in (1, 4, 16, 64, 128, 256):
        ar_tps = throughput_tok_s(B200_SPEC, b, 1.0, 0, 0)
        dyn = roofline_dynamic_controller(B200_SPEC, b, acc)
        assert dyn["throughput_tok_s"] >= ar_tps - 1e-9


def test_dynamic_controller_shrinks_and_falls_back_to_ar():
    acc = AcceptanceModel()
    low_b = roofline_dynamic_controller(B200_SPEC, 1, acc, seq_len=4096)
    high_b = roofline_dynamic_controller(B200_SPEC, 256, acc, seq_len=4096)
    deep_cb = roofline_dynamic_controller(B200_SPEC, 512, acc, seq_len=256)
    assert low_b["opt_m"] == 64
    assert high_b["opt_m"] <= 8
    assert deep_cb["opt_m"] == 0
