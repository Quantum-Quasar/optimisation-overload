"""Pytest suite for Flash-Decoding Split-KV Parallel Sequence Reduction with
Associative Log-Sum-Exp (LSE) (`frontier-opt-r10-oss-flash-decoding-splitkv-lse`).
"""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np
import pytest

from sim import (
    flash_decoding_splitkv,
    flash_decoding_unstable_lse,
    monolithic_decode_attention,
    run_roofline_sweep,
    simulate_h100_decode_roofline,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


@pytest.mark.parametrize("k_splits", [1, 2, 7, 16, 32])
def test_exact_lse_reduction_divisible_and_nondivisible(k_splits: int) -> None:
    """Split-KV LSE reduction matches monolithic attention to <1e-12 for prime and power-of-2 S."""
    rng = np.random.default_rng(42 + k_splits)
    for s_len in (256, 257):  # 257 is prime
        q = rng.standard_normal((16, 32)).astype(np.float64)
        k = rng.standard_normal((4, s_len, 32)).astype(np.float64)
        v = rng.standard_normal((4, s_len, 32)).astype(np.float64)
        ref_o, ref_lse = monolithic_decode_attention(q, k, v)
        o_fd, lse_fd = flash_decoding_splitkv(q, k, v, num_splits=k_splits)
        assert np.max(np.abs(o_fd - ref_o)) < 1e-12
        assert np.max(np.abs(lse_fd - ref_lse)) < 1e-12


def test_arbitrary_uneven_and_empty_split_sizes() -> None:
    """Arbitrary uneven split sizes (including empty 0-length splits) match monolithic to <1e-12."""
    rng = np.random.default_rng(99)
    s_len = 200
    q = rng.standard_normal((8, 24)).astype(np.float64)
    k = rng.standard_normal((2, s_len, 24)).astype(np.float64)
    v = rng.standard_normal((2, s_len, 24)).astype(np.float64)
    ref_o, ref_lse = monolithic_decode_attention(q, k, v)

    uneven = [1, 0, 17, 3, 129, 0, 49, 1]  # Sums to 200, includes 0-length splits!
    o_fd, lse_fd = flash_decoding_splitkv(q, k, v, split_sizes=uneven)
    assert np.max(np.abs(o_fd - ref_o)) < 1e-12
    assert np.max(np.abs(lse_fd - ref_lse)) < 1e-12


def test_extreme_logit_stability_vs_unstable_overflow() -> None:
    """Shifted LSE stays finite and accurate under extreme +-80..+95 FP32 logits while naive overflows."""
    rng = np.random.default_rng(7)
    q32 = (rng.standard_normal((8, 32)) * 2.5).astype(np.float32)
    k32 = (rng.standard_normal((2, 256, 32)) * 2.5).astype(np.float32)
    k32[:, 42, :] = (q32.reshape(2, 4, 32)[:, 0, :] * 12.0).astype(np.float32)
    k32[:, 100, :] = -(q32.reshape(2, 4, 32)[:, 0, :] * 12.0).astype(np.float32)
    v32 = rng.standard_normal((2, 256, 32)).astype(np.float32)

    o_stable, lse_stable = flash_decoding_splitkv(q32, k32, v32, num_splits=8, scale=1.0)
    o_ref64, _ = monolithic_decode_attention(
        q32.astype(np.float64), k32.astype(np.float64), v32.astype(np.float64), scale=1.0
    )
    _, nan_count = flash_decoding_unstable_lse(q32, k32, v32, num_splits=8, scale=1.0)

    assert np.all(np.isfinite(o_stable))
    assert np.all(np.isfinite(lse_stable))
    assert np.max(np.abs(o_stable.astype(np.float64) - o_ref64)) < 1e-5
    assert nan_count > 0


def test_gqa_head_grouping_broadcast_exactness() -> None:
    """GQA with `H_q = 32, H_kv = 4` (8 query heads/KV head) matches explicit KV expansion."""
    rng = np.random.default_rng(123)
    q = rng.standard_normal((32, 16)).astype(np.float64)
    k = rng.standard_normal((4, 150, 16)).astype(np.float64)
    v = rng.standard_normal((4, 150, 16)).astype(np.float64)

    o_gqa, lse_gqa = flash_decoding_splitkv(q, k, v, num_splits=11)
    # Explicit repeat-interleave to standard MHA (H_q == H_kv == 32)
    k_mha = np.repeat(k, 8, axis=0)
    v_mha = np.repeat(v, 8, axis=0)
    o_mha, lse_mha = monolithic_decode_attention(q, k_mha, v_mha)

    assert np.max(np.abs(o_gqa - o_mha)) < 1e-12
    assert np.max(np.abs(lse_gqa - lse_mha)) < 1e-12


def test_h100_sm_occupancy_scaling_and_saturation() -> None:
    """Monolithic K=1 starves H100 at 6.1% SM util; K=16 hits 97.0% and K=17 hits 100%."""
    r1 = simulate_h100_decode_roofline(seq_len=65536, num_splits=1)
    r16 = simulate_h100_decode_roofline(seq_len=65536, num_splits=16)
    r17 = simulate_h100_decode_roofline(seq_len=65536, num_splits=17)

    assert r1.active_sms == 8 and r1.sm_utilization_pct < 7.0
    assert r16.active_sms == 128 and r16.sm_utilization_pct > 96.0
    assert r17.active_sms == 132 and r17.sm_utilization_pct == 100.0


def test_optimal_k_tradeoff_and_k_equals_s_blowup() -> None:
    """Moderate K=16 beats both monolithic K=1 (>12x) and extreme over-splitting K=S."""
    r1 = simulate_h100_decode_roofline(seq_len=16384, num_splits=1)
    r16 = simulate_h100_decode_roofline(seq_len=16384, num_splits=16)
    r_over = simulate_h100_decode_roofline(seq_len=16384, num_splits=16384)

    assert r1.total_us / r16.total_us > 10.0
    assert r_over.total_us > r16.total_us * 5.0
    assert r_over.stage2_us > r16.total_us  # Stage 2 reduction alone blows up when K = S!


def test_roofline_sweep_speedup_grows_with_context_length() -> None:
    """Speedup at K=16 increases monotonically from S=4096 to S=16384 to S=65536."""
    sweep = run_roofline_sweep(seq_lengths=(4096, 16384, 65536), split_counts=(1, 16))
    sp_4k = sweep[4096][1].speedup_vs_k1
    sp_16k = sweep[16384][1].speedup_vs_k1
    sp_64k = sweep[65536][1].speedup_vs_k1
    assert sp_4k < sp_16k < sp_64k
    assert sp_64k > 12.0


def test_lean_proofs_pure_init_and_compile() -> None:
    """`proofs.lean` compiles cleanly with pure Init (>=12 theorems, 0 Mathlib/sorry/axiom)."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in text
    assert not re.search(r"\bsorry\b", text)
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", text, re.MULTILINE)
    assert len(theorems) >= 12

    proc = subprocess.run([str(LEAN_BIN), str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed: {proc.stderr}"
