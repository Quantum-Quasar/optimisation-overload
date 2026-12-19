"""Pytest suite for Round 13 Compounded SGLang FSM + Medusa Tree DP + EAGLE-3 Decoder."""

from __future__ import annotations

import json
import numpy as np
import pytest

from sim import (
    TOK2ID,
    VOCAB_SIZE,
    CalibratedMedusaDraftModel,
    Eagle3TargetTransformer,
    build_ancestor_attention_mask,
    build_fixed_branch_tree,
    build_json_toolcall_fsm,
    build_linear_chain_tree,
    build_optimal_medusa_tree,
    decode_base_autoregressive,
    decode_compounded_fsm_medusa_eagle3,
    decode_fsm_jump_only,
    decode_medusa_eagle3_tree_only,
    detokenize_json,
    exact_speculative_rejection_distribution,
    expected_accepted_tokens,
    get_benchmark_tasks,
    run_benchmark,
    softmax,
    verify_tree_attention_parity,
)


def test_lossless_rejection_sampling_distribution_invariance():
    """Exact speculative rejection sampling must match target distribution with TV < 1e-14."""
    rng = np.random.default_rng(2026)
    for _ in range(30):
        p = softmax(rng.normal(0.0, 2.0, size=VOCAB_SIZE))
        q = softmax(rng.normal(0.0, 2.0, size=VOCAB_SIZE))
        emitted, alpha = exact_speculative_rejection_distribution(p, q)
        assert 0.0 <= alpha <= 1.0 + 1e-12
        assert np.isclose(np.sum(emitted), 1.0, atol=1e-14)
        tv = 0.5 * float(np.sum(np.abs(emitted - p)))
        assert tv < 1e-14


def test_medusa_optimal_tree_dp_dominates_chain_and_fixed_branch():
    """Optimal Medusa Tree DP must strictly beat both linear chain and fixed-branch trees."""
    rank_probs = np.array([
        [0.65, 0.25, 0.07, 0.03],
        [0.60, 0.25, 0.10, 0.05],
        [0.55, 0.25, 0.12, 0.08],
        [0.50, 0.25, 0.15, 0.10],
    ])
    opt = build_optimal_medusa_tree(rank_probs, budget_k=10)
    chain = build_linear_chain_tree(rank_probs, budget_k=10)
    fixed = build_fixed_branch_tree(rank_probs, budget_k=10, branch_factor=2)

    assert len(opt) == 11  # root + 10 draft nodes
    assert expected_accepted_tokens(opt) > expected_accepted_tokens(fixed)
    assert expected_accepted_tokens(opt) > expected_accepted_tokens(chain)


def test_medusa_optimal_tree_prefix_closed():
    """Every node in the optimal Medusa tree must have a valid ancestor with parent_id < node_id."""
    rank_probs = np.array([
        [0.60, 0.30, 0.10],
        [0.55, 0.30, 0.15],
        [0.50, 0.30, 0.20],
    ])
    tree = build_optimal_medusa_tree(rank_probs, budget_k=8)
    ids = {n.node_id for n in tree}
    for n in tree:
        if n.node_id == 0:
            assert n.parent_id == -1 and n.depth == 0
        else:
            assert n.parent_id in ids
            assert n.parent_id < n.node_id
            assert n.depth == tree[n.parent_id].depth + 1
            assert n.path_prob <= tree[n.parent_id].path_prob + 1e-15


def test_eagle3_ancestor_mask_causality_and_no_sibling_leakage():
    """EAGLE-3 tree attention mask must be strictly lower-triangular with zero sibling attention."""
    rank_probs = np.array([
        [0.60, 0.30, 0.10],
        [0.55, 0.30, 0.15],
    ])
    tree = build_optimal_medusa_tree(rank_probs, budget_k=5)
    mask = build_ancestor_attention_mask(tree)
    n = len(tree)
    # Strictly lower-triangular (no upper-triangle entries)
    assert np.all(np.triu(mask, k=1) == 0.0)
    # Diagonal is all 1s (self-attention)
    assert np.all(np.diag(mask) == 1.0)
    # Siblings (same parent, distinct node_ids) must NOT attend to each other
    for i in range(1, n):
        for j in range(1, n):
            if i != j and tree[i].parent_id == tree[j].parent_id:
                assert mask[i, j] == 0.0
                assert mask[j, i] == 0.0


def test_eagle3_single_pass_parity_and_broken_mask_leakage():
    """EAGLE-3 single-pass logits must match path-by-path autoregressive logits to < 1e-12."""
    eagle3_err, broken_err = verify_tree_attention_parity(seed=77)
    assert eagle3_err < 1e-12
    assert broken_err > 0.1


def test_fsm_jump_forward_exact_equivalence_and_zero_passes_on_boilerplate():
    """FSM jump-forward must emit the exact same tokens as Base with strictly fewer passes."""
    task_name, schema_spec, seed = get_benchmark_tasks()[0]
    fsm = build_json_toolcall_fsm(schema_spec)
    model = Eagle3TargetTransformer(seed=seed)
    model.task_bias = np.random.default_rng(seed + 1).normal(0.0, 2.0, size=VOCAB_SIZE)
    prompt = [TOK2ID["query"], TOK2ID[":"], TOK2ID["optimal"]]

    res_base = decode_base_autoregressive(model, fsm, prompt)
    res_fsm = decode_fsm_jump_only(model, fsm, prompt)

    assert res_fsm.tokens == res_base.tokens
    assert res_fsm.fsm_jumped_tokens > 0
    assert res_fsm.target_forward_passes + res_fsm.fsm_jumped_tokens == res_base.target_forward_passes
    assert res_fsm.schema_valid and res_fsm.json_valid


def test_fsm_rejects_invalid_schema_sequences():
    """CompressedSchemaFSM must reject malformed JSON or out-of-schema tokens."""
    _, schema_spec, _ = get_benchmark_tasks()[0]
    fsm = build_json_toolcall_fsm(schema_spec)
    bad_seq = [TOK2ID["{"], TOK2ID["}"], TOK2ID["<EOS>"]]
    assert not fsm.validate_sequence(bad_seq)
    with pytest.raises(ValueError):
        fsm.step(fsm.start_state, TOK2ID["}"])


def test_compounded_four_way_exact_equivalence_and_valid_json():
    """All 4 decoders must produce bit-exact identical token sequences and valid JSON."""
    res = run_benchmark()
    assert res["totals"]["all_exact_match"] is True
    assert res["totals"]["schema_violations"] == 0
    for t in res["tasks"]:
        assert t["exact_match"] is True
        assert t["all_valid"] is True
        parsed = json.loads(t["json_output"])
        assert isinstance(parsed, dict)
        assert "tool" in parsed


def test_compounded_strict_ablation_ordering_and_speedup():
    """Compounded decoder must strictly beat both FSM-only and Tree-only with > 3.5x speedup."""
    res = run_benchmark()
    tot = res["totals"]
    assert tot["base_passes"] > tot["fsm_passes"] > tot["compound_passes"]
    assert tot["base_passes"] > tot["tree_passes"] > tot["compound_passes"]
    assert res["overall_speedup_compound"] > 3.5
    for t in res["tasks"]:
        assert t["base_passes"] > t["fsm_passes"] > t["compound_passes"]
        assert t["base_passes"] > t["tree_passes"] > t["compound_passes"]


def test_compounded_decoder_on_custom_minimal_schema():
    """End-to-end check on a custom 3-field JSON tool-call schema."""
    schema = [
        ("tool", "enum_str", ["search_docs", "audit_risk"], 1),
        ("limit", "int", ["10", "50", "100"], 1),
        ("include_meta", "bool", [], 1),
    ]
    fsm = build_json_toolcall_fsm(schema)
    model = Eagle3TargetTransformer(seed=55)
    model.task_bias = np.random.default_rng(56).normal(0.0, 2.0, size=VOCAB_SIZE)
    rank_probs = np.array([[0.70, 0.20, 0.10], [0.65, 0.25, 0.10], [0.60, 0.25, 0.15]])
    tree = build_optimal_medusa_tree(rank_probs, budget_k=8)
    draft = CalibratedMedusaDraftModel(model, fsm, rank_probs, seed=57)
    prompt = [TOK2ID["query"], TOK2ID[":"], TOK2ID["optimal"]]

    b = decode_base_autoregressive(model, fsm, prompt)
    f = decode_fsm_jump_only(model, fsm, prompt)
    t = decode_medusa_eagle3_tree_only(model, draft, fsm, prompt, tree)
    c = decode_compounded_fsm_medusa_eagle3(model, draft, fsm, prompt, tree)

    assert b.tokens == f.tokens == t.tokens == c.tokens
    assert c.target_forward_passes < f.target_forward_passes < b.target_forward_passes
    assert c.target_forward_passes < t.target_forward_passes < b.target_forward_passes
    parsed = json.loads(detokenize_json(c.tokens))
    assert set(parsed.keys()) == {"tool", "limit", "include_meta"}
