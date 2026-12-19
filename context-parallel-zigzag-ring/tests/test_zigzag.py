"""Pytest suite for context-parallel-zigzag-ring."""

from __future__ import annotations
from pathlib import Path
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    BENCHMARK_CONFIGS,
    eval_dead_end_contiguous_ring,
    eval_dead_end_strided_token_split,
    eval_dead_end_unmasked_full_ring,
    eval_zigzag_doublebuf_overlap,
    eval_zigzag_symmetric,
    verify_zigzag_attention_parity,
)


def test_exact_fp64_causal_attention_parity() -> None:
    err, work = verify_zigzag_attention_parity(seed=99, cp_size=4, seq_len=64, head_dim=16)
    assert err < 1e-13
    assert len(set(work.values())) == 1


def test_exact_balance_across_cp8() -> None:
    err, work = verify_zigzag_attention_parity(seed=7, cp_size=8, seq_len=128, head_dim=16)
    assert err < 1e-13
    assert len(set(work.values())) == 1
    assert sum(work.values()) == (128 * 129) // 2


def test_zigzag_doublebuf_beats_contiguous_by_nearly_2x() -> None:
    for cfg in BENCHMARK_CONFIGS:
        a2 = eval_zigzag_doublebuf_overlap(cfg)
        d1 = eval_dead_end_contiguous_ring(cfg)
        assert a2["bubble_pct"] == 0.0
        assert d1["bubble_pct"] >= 46.5
        assert d1["step_ms"] >= 1.87 * a2["step_ms"]


def test_dead_end_d2_unmasked_wastes_exact_2x_flops() -> None:
    for cfg in BENCHMARK_CONFIGS:
        a2 = eval_zigzag_doublebuf_overlap(cfg)
        d2 = eval_dead_end_unmasked_full_ring(cfg)
        assert d2["flop_multiplier"] == 2.0
        assert abs((d2["step_ms"] / a2["step_ms"]) - 2.0) < 1e-3


def test_dead_end_d3_strided_loses_tile_efficiency() -> None:
    for cfg in BENCHMARK_CONFIGS:
        a1 = eval_zigzag_symmetric(cfg)
        a2 = eval_zigzag_doublebuf_overlap(cfg)
        d3 = eval_dead_end_strided_token_split(cfg)
        assert a2["step_ms"] < a1["step_ms"]
        assert d3["step_ms"] >= 1.90 * a2["step_ms"]


def test_lean4_proofs_compile_clean() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    res = subprocess.run(["/usr/bin/lean", str(lean_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
