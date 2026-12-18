"""
Deterministic Empirical Benchmarks for `sub-1k-exact-sparse-attn`:
  1. 1-Needle and 4-Needle NIAH Exactness & Recall across beta in {1, 4, 8, 12}
  2. Adversarial High-Frequency RoPE Phase-Cancellation Resistance Sweep
  3. Unaligned Token-Level Tensor Core Padding Waste Audit (Dead End 1)
  4. Calibrated H100/B200 Roofline & Sub-1K Crossover Sweep
"""

from __future__ import annotations

from typing import Dict, List, Sequence
import numpy as np

from .rope_utils import dirichlet_attenuation, generate_multi_needle_rope_instance
from .tc_sparse_attn import (
    audit_token_gather_tc_padding,
    exact_fp64_softmax_attention,
    meanpool_rope_block_attention,
    static_local_stride_attention,
    tc_rope_multipole_attention,
    verify_certificate_soundness,
    wb_tc_lowrank_attention,
)


def _rel_l2(approx: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(approx - ref) / max(np.linalg.norm(ref), 1e-12))


def _needle_block_recall(bitmask: np.ndarray, needle_blocks: List[int], query_block_idx: int) -> float:
    """Fraction of planted needle blocks marked exact in the query tile's active bitmask."""
    if not needle_blocks:
        return 1.0
    hits = sum(1 for nb in needle_blocks if bool(bitmask[query_block_idx, nb]))
    return hits / float(len(needle_blocks))


def run_multi_needle_benchmark(
    betas: Sequence[float] = (1.0, 4.0, 8.0, 12.0),
    num_needles: int = 1,
    L: int = 512,
    d: int = 64,
    block_size: int = 64,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """Benchmark 1-needle or 4-needle NIAH recall and relative L2 error across beta."""
    rows: List[Dict[str, float]] = []
    q_blk = (L // block_size) - 1

    for idx, beta in enumerate(betas):
        inst = generate_multi_needle_rope_instance(
            L=L, d=d, beta=beta, num_needles=num_needles, block_size=block_size,
            seed=seed + idx * 17, high_freq_rope_adversarial=False,
        )
        Q, K, V = inst["Q"], inst["K"], inst["V"]
        needle_blocks = inst["needle_blocks"]

        ref_out, _ = exact_fp64_softmax_attention(Q, K, V, causal=True)

        tc_res = tc_rope_multipole_attention(Q, K, V, block_size=block_size, causal=True)
        wb_res = wb_tc_lowrank_attention(Q, K, V, block_size=block_size, rank=32, causal=True)
        static_res = static_local_stride_attention(Q, K, V, block_size=block_size, causal=True)
        cert_check = verify_certificate_soundness(Q, K, tc_res["summaries"])

        # Adversarial needle placement for static mask: check if any needle landed on stride block;
        # we measure static recall directly on the same planted needles.
        rows.append({
            "beta": float(beta),
            "num_needles": int(num_needles),
            "L": int(L),
            "cert_violations": int(cert_check["violations"]),
            "tc_rope_rel_l2": round(_rel_l2(tc_res["output"], ref_out), 6),
            "tc_rope_recall": round(_needle_block_recall(tc_res["bitmask"], needle_blocks, q_blk), 4),
            "tc_rope_exact_frac": round(float(tc_res["exact_fraction"]), 4),
            "wb_tc_rel_l2": round(_rel_l2(wb_res["output"], ref_out), 6),
            "wb_tc_recall": round(_needle_block_recall(wb_res["bitmask"], needle_blocks, q_blk), 4),
            "static_rel_l2": round(_rel_l2(static_res["output"], ref_out), 6),
            "static_recall": round(_needle_block_recall(static_res["bitmask"], needle_blocks, q_blk), 4),
            "meta_overhead_pct": round(float(tc_res["meta_overhead_pct"]), 3),
        })
    return rows


def run_rope_phase_cancellation_benchmark(
    betas: Sequence[float] = (4.0, 8.0, 12.0),
    L: int = 512,
    d: int = 64,
    block_size: int = 64,
    seed: int = 99,
) -> List[Dict[str, float]]:
    """Adversarial high-frequency RoPE phase-cancellation benchmark.

    Compares TC-RoPE-Multipole & WB-TC-Attn (phase-invariant SO(2) envelopes) against
    MeanPool-RoPE-Block (Dead End 3) when needle energy lies in fast-rotating RoPE pairs.
    """
    rows: List[Dict[str, float]] = []
    q_blk = (L // block_size) - 1
    # Theoretical Dirichlet kernel attenuation at highest RoPE frequency theta=1.0 rad/token
    dirichlet_b64 = dirichlet_attenuation(block_size, 1.0)

    for idx, beta in enumerate(betas):
        inst = generate_multi_needle_rope_instance(
            L=L, d=d, beta=beta, num_needles=4, block_size=block_size,
            seed=seed + idx * 31, high_freq_rope_adversarial=True,
        )
        Q, K, V = inst["Q"], inst["K"], inst["V"]
        needle_blocks = inst["needle_blocks"]

        ref_out, _ = exact_fp64_softmax_attention(Q, K, V, causal=True)
        tc_res = tc_rope_multipole_attention(Q, K, V, block_size=block_size, causal=True)
        wb_res = wb_tc_lowrank_attention(Q, K, V, block_size=block_size, rank=32, causal=True)
        mp_res = meanpool_rope_block_attention(Q, K, V, block_size=block_size, top_k_blocks=2, causal=True)
        cert_check = verify_certificate_soundness(Q, K, tc_res["summaries"])

        rows.append({
            "beta": float(beta),
            "dirichlet_attenuation_B64": round(dirichlet_b64, 5),
            "cert_violations": int(cert_check["violations"]),
            "tc_rope_recall": round(_needle_block_recall(tc_res["bitmask"], needle_blocks, q_blk), 4),
            "tc_rope_rel_l2": round(_rel_l2(tc_res["output"], ref_out), 6),
            "wb_tc_recall": round(_needle_block_recall(wb_res["bitmask"], needle_blocks, q_blk), 4),
            "wb_tc_rel_l2": round(_rel_l2(wb_res["output"], ref_out), 6),
            "meanpool_recall": round(_needle_block_recall(mp_res["bitmask"], needle_blocks, q_blk), 4),
            "meanpool_rel_l2": round(_rel_l2(mp_res["output"], ref_out), 6),
        })
    return rows


def run_padding_waste_audit(seq_lengths: Sequence[int] = (512, 1024, 2048, 4096)) -> List[Dict[str, float]]:
    """Audit WGMMA 64x64 zero-padding waste for unaligned token gathering vs aligned 64x64 blocks."""
    return [audit_token_gather_tc_padding(L=L, top_k_tokens=64, seed=42 + L) for L in seq_lengths]
