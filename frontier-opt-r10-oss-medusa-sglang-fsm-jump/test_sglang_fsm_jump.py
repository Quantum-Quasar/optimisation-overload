"""Pytest suite for `frontier-opt-r10-oss-medusa-sglang-fsm-jump/`."""

from __future__ import annotations

import json
import pathlib
import subprocess

import pytest

from sim import (
    benchmark_schema,
    bpe_encode,
    build_invoice_record_dfa,
    build_tool_call_dfa,
    build_user_profile_dfa,
    compress_dfa,
    retokenize_after_jump,
)

ROOT = pathlib.Path(__file__).resolve().parent


def test_dfa_singular_chain_compression_maximality() -> None:
    dfa = build_tool_call_dfa()
    jt = compress_dfa(dfa)
    # Start state 0 must jump the entire fixed prefix `{"type": "function", "function": {"name": "`
    assert 0 in jt
    span, target = jt[0]
    assert span == '{"type": "function", "function": {"name": "'
    # Target must be a branching state (`g` for get_weather vs `s` for search_docs)
    assert not dfa.is_singular(target)
    assert set(dfa.transitions[target].keys()) == {"g", "s"}


@pytest.mark.parametrize(
    "builder",
    [build_user_profile_dfa, build_tool_call_dfa, build_invoice_record_dfa],
)
def test_bit_exact_equivalence_and_valid_json_across_schemas(builder) -> None:
    dfa = builder()
    for seed in (1, 42, 2026):
        r = benchmark_schema(dfa, seed=seed)
        assert r.bit_exact_match
        assert r.canonical_bpe_match
        assert r.json_valid
        assert r.dfa_valid
        parsed = json.loads(r.output_text)
        assert isinstance(parsed, dict)


def test_optional_field_branching_both_paths_valid() -> None:
    dfa = build_user_profile_dfa()
    has_org = False
    no_org = False
    for seed in range(1, 40):
        r = benchmark_schema(dfa, seed=seed)
        assert r.bit_exact_match and r.json_valid
        obj = json.loads(r.output_text)
        if "org" in obj:
            has_org = True
        else:
            no_org = True
        if has_org and no_org:
            break
    assert has_org and no_org, "Expected both optional-field branches (with & without 'org') to fire"


def test_bpe_retokenization_prevents_boundary_mismatch() -> None:
    # Seam falls right between `"` and `: "` where BPE merges `": "` into a single token
    prefix_toks = bpe_encode('{"location"')
    jumped = ': "paris", "units": "celsius"'
    raw_concat = prefix_toks + bpe_encode(jumped)
    fixed = retokenize_after_jump(prefix_toks, jumped)
    canonical = bpe_encode('{"location": "paris", "units": "celsius"')
    assert raw_concat != canonical
    assert fixed == canonical


def test_forward_pass_conservation_and_ge_4x_reduction() -> None:
    for builder in (build_user_profile_dfa, build_tool_call_dfa, build_invoice_record_dfa):
        r = benchmark_schema(builder(), seed=2026)
        assert r.jump_forward_passes + r.jumped_chars == r.naive_forward_passes
        assert r.forward_pass_reduction_x >= 4.0
        assert r.latency_speedup_x >= 4.0


def test_dfa_rejects_out_of_schema_strings() -> None:
    dfa = build_invoice_record_dfa()
    assert not dfa.validate_string('{"invoice_id": "BAD-123"}')
    assert not dfa.validate_string('{"invoice_id": "INV-1234", "extra": 1}')


def test_lean4_proofs_compile_zero_warnings() -> None:
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(ROOT / "proofs.lean")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == ""
    assert proc.stderr.strip() == ""
