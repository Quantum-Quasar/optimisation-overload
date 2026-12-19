"""Unit and parity tests for `vit-native-res-pack-seq-attn`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    exact_per_image_attention,
    pack_ffd,
    pack_naive_fifo,
    pack_quad_balanced,
    run_all_benchmarks,
    run_packed_attention,
    run_workload,
)


def test_exact_block_diagonal_fp64_parity():
    rng = np.random.default_rng(7)
    lengths = [64, 128, 256, 96]
    q = [rng.standard_normal((n, 32)) for n in lengths]
    k = [rng.standard_normal((n, 32)) for n in lengths]
    v = [rng.standard_normal((n, 32)) for n in lengths]
    refs = exact_per_image_attention(q, k, v)
    packs = pack_ffd(lengths, capacity=384)
    outs = run_packed_attention(packs, q, k, v, use_block_diag_mask=True)
    for i in range(len(lengths)):
        assert float(np.linalg.norm(outs[i] - refs[i])) < 1e-13


def test_unmasked_concat_causes_leakage():
    rng = np.random.default_rng(11)
    lengths = [64, 64]
    q = [rng.standard_normal((n, 32)) for n in lengths]
    k = [rng.standard_normal((n, 32)) for n in lengths]
    v = [rng.standard_normal((n, 32)) for n in lengths]
    refs = exact_per_image_attention(q, k, v)
    outs = run_packed_attention([[0, 1]], q, k, v, use_block_diag_mask=False)
    err = max(float(np.linalg.norm(outs[i] - refs[i])) for i in range(2))
    assert err > 1.0


def test_quad_balanced_reduces_straggler_work():
    lengths = [512, 512, 128, 128]
    p_ffd = pack_ffd(lengths, capacity=1024)
    p_qb = pack_quad_balanced(lengths, capacity=1024)
    # FFD puts [512, 512] in pack 0 -> 524288; QuadBalanced splits [512, 128] -> 278528
    max_ffd = max(sum(lengths[i] ** 2 for i in p) for p in p_ffd)
    max_qb = max(sum(lengths[i] ** 2 for i in p) for p in p_qb)
    assert max_qb <= max_ffd
    # On 2-pack capacity 768, FFD also splits, so test 2-pack capacity 1024 with explicit 2-pack check
    assert len(p_ffd) == 2
    assert len(p_qb) == 2
    assert max_qb == 512**2 + 128**2
    assert max_ffd == 512**2 + 512**2


def test_ffd_beats_naive_fifo_padding():
    r = run_workload("mixed_ocr_web_32", seed=42)
    assert r["alg1"].padding_waste_pct < r["d3"].padding_waste_pct
    assert r["alg1"].num_packs < r["d3"].num_packs


def test_all_benchmarks_meet_flops_and_exactness_contracts():
    rows = run_all_benchmarks(seed=42)
    assert len(rows) == 3
    for r in rows:
        assert r["alg1"].attn_flops_reduction_pct >= 55.0
        assert r["alg2"].attn_flops_reduction_pct >= 55.0
        assert r["alg1"].max_l2_error_vs_exact < 1e-13
        assert r["alg2"].max_l2_error_vs_exact < 1e-13
        assert r["alg2"].max_pack_quad_ops <= r["alg1"].max_pack_quad_ops


def test_pack_capacity_never_violated():
    lengths = [576, 384, 256, 144, 128, 64, 512, 256]
    cap = 768
    for fn in (pack_ffd, pack_quad_balanced, pack_naive_fifo):
        packs = fn(lengths, capacity=cap)
        seen = []
        for p in packs:
            assert sum(lengths[i] for i in p) <= cap
            seen.extend(p)
        assert sorted(seen) == list(range(len(lengths)))
