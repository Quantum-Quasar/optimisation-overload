"""Pytest suite for EAGLE-3 Dynamic Confidence-Pruned Draft Tree & Tree-Attention Verification."""

from __future__ import annotations

import pathlib
import subprocess

from sim import (
    Path,
    SyntheticDraftTargetEnv,
    build_eagle3_dynamic_tree,
    build_linear_draft_chain,
    build_tree_attention_mask,
    run_decoding_benchmark,
    verify_exact_distribution_parity,
    verify_tree_attention_equivalence,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def test_tree_mask_causal_ancestor_and_sibling_isolation() -> None:
    paths: list[Path] = [(0,), (1,), (0, 0), (0, 1), (1, 0)]
    nodes, mask, pos_ids = build_tree_attention_mask(paths)
    assert nodes[0] == ()
    assert pos_ids[0] == 0

    for i, u in enumerate(nodes):
        assert mask[i, i] == 1
        assert mask[i, 0] == 1
        for j, v in enumerate(nodes):
            expected = 1 if (len(v) <= len(u) and u[: len(v)] == v) else 0
            assert mask[i, j] == expected

    # Sibling subtrees (0, 0) and (1, 0) must be mutually masked out
    i00 = nodes.index((0, 0))
    i10 = nodes.index((1, 0))
    assert mask[i00, i10] == 0 and mask[i10, i00] == 0


def test_single_pass_tree_attention_exact_equivalence_vs_naive_causal() -> None:
    paths: list[Path] = [(0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1), (0, 0, 0)]
    err_tree, err_naive = verify_tree_attention_equivalence(paths)
    assert err_tree < 1e-12
    assert err_naive > 0.5


def test_lossless_rejection_sampling_target_distribution_parity() -> None:
    parity = verify_exact_distribution_parity(num_samples=30000, seed=123)
    assert parity["tvd_lossless"] < 0.015
    assert parity["tvd_lossy_graveyard"] > 0.10


def test_eagle3_dynamic_tree_respects_budget_and_depth() -> None:
    env = SyntheticDraftTargetEnv(vocab_size=32, seed=42)
    tree = build_eagle3_dynamic_tree(env, root_state=1001, budget=63, max_depth=6, top_k=6)
    draft_nodes = [p for p in tree if p != ()]
    assert len(draft_nodes) <= 63
    assert max(len(p) for p in draft_nodes) <= 6
    # Every non-root node must have its parent present in the tree
    for p in draft_nodes:
        assert p[:-1] in tree


def test_eagle3_strictly_dominates_linear_static_and_ar() -> None:
    bm = run_decoding_benchmark(num_passes=400, seed=42)
    ar = bm["autoregressive"].mean_accepted_tokens
    lin = bm["linear_speculative_L6"].mean_accepted_tokens
    stat = bm["static_balanced_tree_3x3"].mean_accepted_tokens
    e3 = bm["eagle3_dynamic_tree_K63"].mean_accepted_tokens
    assert e3 > stat > lin > ar == 1.0
    assert 3.5 <= e3 <= 5.5


def test_linear_chain_has_single_node_per_depth() -> None:
    env = SyntheticDraftTargetEnv(vocab_size=32, seed=42)
    chain = build_linear_draft_chain(env, root_state=1001, length=6)
    assert len(chain) == 7  # root + 6 tokens
    depths = sorted(len(p) for p in chain)
    assert depths == [0, 1, 2, 3, 4, 5, 6]


def test_lean4_proofs_compile_cleanly() -> None:
    res = subprocess.run(
        [LEAN_BIN, str(LAB_DIR / "proofs.lean")],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Lean 4 failed:\n{res.stdout}\n{res.stderr}"
