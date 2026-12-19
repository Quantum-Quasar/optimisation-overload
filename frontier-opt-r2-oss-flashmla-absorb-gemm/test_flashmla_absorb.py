"""Pytest suite for FlashMLA Matrix Absorption (`frontier-opt-r2-oss-flashmla-absorb-gemm`)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from sim import (
    MLAConfig,
    compute_exact_flop_crossover_seq_len,
    evaluate_mla_performance,
    verify_exact_mla_absorption_parity,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path(os.environ.get("LEAN_BIN", "/home/spark/.elan/bin/lean"))


def test_exact_fp64_parity_nope_and_rope() -> None:
    """Absorbed MLA matches Standard Decompressed MLA to <1e-12 in FP64 across multiple shapes."""
    for (H, sq, skv, dh, dc, dr, seed) in [
        (8, 1, 64, 32, 64, 16, 42),
        (8, 4, 128, 32, 96, 16, 7),
        (16, 1, 256, 16, 64, 8, 99),
    ]:
        p = verify_exact_mla_absorption_parity(
            num_heads=H, seq_len_q=sq, seq_len_kv=skv, d_h=dh, d_c=dc, d_r=dr, seed=seed
        )
        assert p.max_attn_score_err < 1e-12
        assert p.max_abs_err_nope < 1e-12
        assert p.max_abs_err_with_rope < 1e-12


def test_kv_hbm_compression_exceeds_93_percent() -> None:
    """DeepSeek-V3/FlashMLA layout achieves 56.9x compression (-98.24% KV HBM traffic)."""
    cfg = MLAConfig()
    r = evaluate_mla_performance(cfg, seq_len=131072, s_q=1)
    assert r.kv_hbm_reduction_pct > 98.0
    assert abs(r.kv_compression_ratio - (2 * 128 * 128) / (512 + 64)) < 1e-9
    assert r.kv_mha_mb == 8192.0
    assert abs(r.kv_mla_mb - 144.0) < 1e-9


def test_decode_flop_crossover_and_long_context_dominance() -> None:
    """Decode FLOP crossover S* ~ 1.01 tokens; absorbed MLA cuts FLOPs >120x at 128K."""
    cfg = MLAConfig()
    s_star_1 = compute_exact_flop_crossover_seq_len(cfg, s_q=1)
    s_star_4 = compute_exact_flop_crossover_seq_len(cfg, s_q=4)
    assert 1.0 < s_star_1 < 1.05
    assert 4.0 < s_star_4 < 4.2

    r_4k = evaluate_mla_performance(cfg, seq_len=4096, s_q=1)
    r_128k = evaluate_mla_performance(cfg, seq_len=131072, s_q=1)
    assert r_4k.flop_speedup_vs_decomp > 115.0
    assert r_128k.flop_speedup_vs_decomp > 120.0
    assert r_128k.wall_speedup_vs_mha > 45.0
    assert r_128k.wall_speedup_vs_decomp > 90.0


def test_arithmetic_intensity_reaches_compute_bound_regime() -> None:
    """Absorbed MLA lifts decode AI from ~1.2 FLOPs/byte (MHA) to >240 FLOPs/byte."""
    cfg = MLAConfig()
    r = evaluate_mla_performance(cfg, seq_len=65536, s_q=1)
    assert r.ai_mha_flops_per_byte < 2.0
    assert r.ai_absorb_flops_per_byte > 240.0


def test_graveyard_prefill_inversion_and_short_seq_overhead() -> None:
    """Graveyard checks: Absorbed MLA is >3x worse at prefill (S_q=S) and slower than MHA at S=64."""
    cfg = MLAConfig()
    r_prefill = evaluate_mla_performance(cfg, seq_len=4096, s_q=4096)
    assert r_prefill.absorb_gflops > 3.0 * r_prefill.decomp_gflops

    r_short = evaluate_mla_performance(cfg, seq_len=64, s_q=1)
    assert r_short.wall_speedup_vs_mha < 0.25  # projection weight read dominates tiny 64-tok KV


def test_determinism_across_repeated_runs() -> None:
    """FP64 parity and roofline sweeps are bit-exact deterministic."""
    p1 = verify_exact_mla_absorption_parity(seed=42)
    p2 = verify_exact_mla_absorption_parity(seed=42)
    assert p1 == p2


def test_lean4_proofs_pure_and_passing() -> None:
    """Lean 4 proofs compile cleanly with pure Init, >=8 theorems, 0 sorry, 0 custom axioms."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("--", 1)[0] for line in text.splitlines())
    assert not re.search(r"\bimport\s+Mathlib\b", code_only)
    assert not re.search(r"\bsorry\b", code_only)
    assert not re.search(r"\baxiom\b", code_only)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
