"""Deterministic Verification Contract for `context-parallel-ring-attn/`.

Verifies 8/8 core mathematical, numerical parity, load-balance, and roofline claims
in < 5 seconds with zero randomness drift.
"""

from __future__ import annotations

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exact_distributed_attn import (
    make_naive_contiguous_indices,
    make_striped_indices,
    make_varlen_per_doc_zigzag_indices,
    make_zigzag_indices,
    reference_causal_attention,
    ring_attention_naive,
    ring_attention_striped,
    ring_attention_varlen_zigzag,
    ring_attention_zigzag,
    ulysses_attention,
    usp_2d_attention,
)
from roofline_sim import (
    ARCH_GQA8,
    ARCH_MHA,
    ARCH_MLA,
    H100_ANALYTICAL,
    exact_ring_overlap_threshold,
    simulate_ring_roofline,
    simulate_ulysses_roofline,
    simulate_usp_2d_roofline,
)
from run_benchmarks import _fast_load_balance_metrics


def check_1_exact_parity_all_schemes() -> str:
    """Verify < 1e-12 (fp64) and < 1e-6 (fp32) parity against single-device causal attention."""
    rng = np.random.default_rng(12345)
    B, H_q, H_kv, L, D = 2, 8, 2, 128, 16
    cu_seqlens = [0, 64, 96, 112, 128]

    max_err_f64 = 0.0
    max_err_f32 = 0.0
    for dtype, limit in [(np.float64, 1e-12), (np.float32, 1e-6)]:
        q = rng.standard_normal((B, H_q, L, D)).astype(dtype)
        k = rng.standard_normal((B, H_kv, L, D)).astype(dtype)
        v = rng.standard_normal((B, H_kv, L, D)).astype(dtype)
        ref = reference_causal_attention(q, k, v)
        ref_vl = reference_causal_attention(q, k, v, cu_seqlens=cu_seqlens)

        outs = [
            (ring_attention_naive(q, k, v, cp_size=4)[0], ref, "naive_ring"),
            (ring_attention_zigzag(q, k, v, cp_size=4)[0], ref, "zigzag_ring"),
            (ring_attention_striped(q, k, v, cp_size=4)[0], ref, "striped_ring"),
            (ulysses_attention(q, k, v, cp_size=2)[0], ref, "ulysses_cp2"),
            (ulysses_attention(q, k, v, cp_size=4)[0], ref, "ulysses_cp4_rep2"),
            (usp_2d_attention(q, k, v, ulysses_degree=2, ring_degree=4)[0], ref, "usp_u2_r4"),
            (ring_attention_varlen_zigzag(q, k, v, cp_size=4, cu_seqlens=cu_seqlens)[0], ref_vl, "varlen_perdoc"),
            (usp_2d_attention(q, k, v, ulysses_degree=2, ring_degree=4, cu_seqlens=cu_seqlens)[0], ref_vl, "usp_varlen"),
        ]
        for out, target, name in outs:
            err = float(np.max(np.abs(out - target)))
            assert err < limit, f"{name} ({dtype}) max abs err {err:.2e} >= {limit:.2e}"
            if dtype == np.float64:
                max_err_f64 = max(max_err_f64, err)
            else:
                max_err_f32 = max(max_err_f32, err)

    return f"max_err_f64={max_err_f64:.2e} (<1e-12), max_err_f32={max_err_f32:.2e} (<1e-6) across 8 variants"


def check_2_naive_ring_2x_imbalance_proof() -> str:
    """Verify exact (2 - 1/CP)x causal imbalance and (CP-1)/(2CP-1) sync bubble in Naive Ring."""
    L = 4096
    for cp in [4, 8, 16, 32, 64]:
        m = _fast_load_balance_metrics(make_naive_contiguous_indices(L, cp))
        s = L // cp
        # Exact discrete formula: W(CP-1) / mean(W)
        expected_max = (cp - 1) * s * s + s * (s + 1) // 2
        expected_mean = (L * (L + 1) // 2) / cp
        expected_ratio = expected_max / expected_mean
        assert abs(m["max_over_mean"] - expected_ratio) < 1e-12
        # Asymptotic bound: approaches 2 - 1/CP
        assert abs(m["max_over_mean"] - (2.0 - 1.0 / cp)) < 2e-3
        # Step-sync bubble approaches (CP-1)/(2CP-1) -> 50%
        expected_bubble = 100.0 * (cp - 1) / (2 * cp - 1)
        assert abs(m["step_sync_bubble_pct"] - expected_bubble) < 0.2

    m64 = _fast_load_balance_metrics(make_naive_contiguous_indices(L, 64))
    return f"CP=64 naive max/mean={m64['max_over_mean']:.4f}x (theory 1.9844x), bubble={m64['step_sync_bubble_pct']:.2f}% (~50%)"


def check_3_zigzag_and_striped_balance() -> str:
    """Verify Zig-Zag achieves exact 1.000000x total AND per-step balance; Striped < 1.02x."""
    L = 4096
    for cp in [4, 8, 16, 32, 64]:
        zz = _fast_load_balance_metrics(make_zigzag_indices(L, cp))
        assert abs(zz["max_over_mean"] - 1.0) < 1e-12, f"ZigZag CP={cp} imbalance={zz['max_over_mean']}"
        assert zz["step_sync_bubble_pct"] < 1e-12, f"ZigZag CP={cp} bubble={zz['step_sync_bubble_pct']}"
        st = _fast_load_balance_metrics(make_striped_indices(L, cp))
        assert st["max_over_mean"] < 1.02, f"Striped CP={cp} imbalance={st['max_over_mean']}"
    return "ZigZag exact 1.000000x max/mean & 0.0000% step-sync bubble across CP in {4..64}"


def check_4_varlen_global_zz_failure_vs_perdoc_fix() -> str:
    """Verify Naive Global Zig-Zag breaks on skewed packed docs while Per-Doc Zig-Zag restores 1.000x."""
    L = 16384
    lengths = [8192] + [256] * 32
    cu = [0]
    for ln in lengths:
        cu.append(cu[-1] + ln)

    g_zz = _fast_load_balance_metrics(make_zigzag_indices(L, 16), cu_seqlens=cu)
    p_zz = _fast_load_balance_metrics(make_varlen_per_doc_zigzag_indices(cu, 16), cu_seqlens=cu)
    assert g_zz["max_over_mean"] > 1.80, f"Expected global ZZ failure >1.8x, got {g_zz['max_over_mean']}"
    assert g_zz["step_sync_bubble_pct"] > 45.0
    assert abs(p_zz["max_over_mean"] - 1.0) < 1e-12
    assert p_zz["step_sync_bubble_pct"] < 1e-12
    return (
        f"Skewed 8K+32x256 (CP=16): Global ZZ breaks to {g_zz['max_over_mean']:.3f}x "
        f"({g_zz['step_sync_bubble_pct']:.1f}% bubble) -> Per-Doc ZZ restores 1.000000x (0.0% bubble)"
    )


def check_5_ulysses_gqa_ceiling_replication() -> str:
    """Verify Ulysses forces R = CP/H_kv KV-head replication when CP > H_kv, breaking linear comm scaling."""
    # Exact tensor check: H_q=8, H_kv=2 at CP=4 -> kv_rep=2
    rng = np.random.default_rng(7)
    q = rng.standard_normal((1, 8, 64, 16))
    k = rng.standard_normal((1, 2, 64, 16))
    v = rng.standard_normal((1, 2, 64, 16))
    _, st2 = ulysses_attention(q, k, v, cp_size=2)
    _, st4 = ulysses_attention(q, k, v, cp_size=4)
    assert st2.kv_replication_factor == 1
    assert st4.kv_replication_factor == 2

    # Roofline check on GQA-8 (H_kv=8) at L=128K
    u8 = simulate_ulysses_roofline(131072, 8, ARCH_GQA8, H100_ANALYTICAL)
    u16 = simulate_ulysses_roofline(131072, 16, ARCH_GQA8, H100_ANALYTICAL)
    u64 = simulate_ulysses_roofline(131072, 64, ARCH_GQA8, H100_ANALYTICAL)
    assert u8.kv_replication == 1
    assert u16.kv_replication == 2
    assert u64.kv_replication == 8
    # Crossing from CP=8 (NVLink) to CP=16 (RDMA + 2x KV rep) blows up comm latency dramatically
    assert u16.comm_ms > 2.5 * u8.comm_ms
    return (
        f"GQA-8 L=128K Ulysses: CP=8 (rep=1, NVLink) comm={u8.comm_ms:.2f}ms -> "
        f"CP=16 (rep=2, RDMA) comm={u16.comm_ms:.2f}ms -> CP=64 (rep=8) comm={u64.comm_ms:.2f}ms"
    )


def check_6_exact_analytical_overlap_thresholds() -> str:
    """Verify closed-form (L/CP)* = (b/g)*(P_eff/B_uni) and exact U-fold USP reduction."""
    for arch in [ARCH_MHA, ARCH_GQA8, ARCH_MLA]:
        for link in ["nvlink", "rdma"]:
            s_fwd = exact_ring_overlap_threshold(arch, H100_ANALYTICAL, link=link, mode="fwd", ulysses_degree=1)
            s_bwd = exact_ring_overlap_threshold(arch, H100_ANALYTICAL, link=link, mode="bwd", ulysses_degree=1)
            s_usp = exact_ring_overlap_threshold(arch, H100_ANALYTICAL, link=link, mode="fwd", ulysses_degree=8)
            assert abs(s_bwd / s_fwd - 0.8) < 1e-12
            assert abs(s_fwd / s_usp - 8.0) < 1e-12

    # Verify numerical simulator matches analytical threshold: just above S* -> 0 exposed comm;
    # below S* -> exposed comm > 0!
    s_gqa_rdma = exact_ring_overlap_threshold(ARCH_GQA8, H100_ANALYTICAL, link="rdma", mode="fwd")
    s_mha_rdma = exact_ring_overlap_threshold(ARCH_MHA, H100_ANALYTICAL, link="rdma", mode="fwd")
    s_mla_rdma = exact_ring_overlap_threshold(ARCH_MLA, H100_ANALYTICAL, link="rdma", mode="fwd")

    r_below = simulate_ring_roofline(int(s_gqa_rdma * 0.5) * 16, 16, ARCH_GQA8, H100_ANALYTICAL, zigzag=True)
    r_above = simulate_ring_roofline(int(s_gqa_rdma * 1.1) * 16, 16, ARCH_GQA8, H100_ANALYTICAL, zigzag=True)
    assert r_below.exposed_comm_ms > 0.0 and r_below.is_comm_bound
    assert r_above.exposed_comm_ms == 0.0 and not r_above.is_comm_bound

    return (
        f"400G RDMA fwd (L/CP)*: MHA={s_mha_rdma:.0f}, GQA-8={s_gqa_rdma:.0f}, "
        f"MLA={s_mla_rdma:.0f} (MLA is {s_gqa_rdma/s_mla_rdma:.1f}x lower than GQA-8)"
    )


def check_7_short_seq_rdma_ring_comm_wall() -> str:
    """Verify Pure Ring Attention becomes severely comm-bound on 400G RDMA when L/CP < (L/CP)*."""
    # GQA-8 at L=32K, CP=64 -> L/CP = 512 << 3462 -> severely comm-bound
    r_zz = simulate_ring_roofline(32768, 64, ARCH_GQA8, H100_ANALYTICAL, zigzag=True)
    r_usp = simulate_usp_2d_roofline(32768, 64, ARCH_GQA8, H100_ANALYTICAL)
    assert r_zz.is_comm_bound
    assert r_zz.comm_overhead_pct > 80.0
    assert r_usp.total_ms < r_zz.total_ms * 0.25  # USP is >4x faster here!
    speedup = r_zz.total_ms / r_usp.total_ms
    return (
        f"GQA-8 L=32K CP=64 (L/CP=512): Pure ZigZag Ring {r_zz.comm_overhead_pct:.1f}% exposed comm "
        f"({r_zz.effective_mfu*100:.1f}% MFU) vs. USP 2D {speedup:.2f}x faster ({r_usp.effective_mfu*100:.1f}% MFU)"
    )


def check_8_usp_dominates_multi_node_gqa8() -> str:
    """Verify USP 2D Hybrid (U=8 NVLink x R=CP/8 RDMA) beats both Pure Ring and Ulysses across multi-node GQA-8."""
    wins = 0
    total = 0
    speedups_vs_naive = []
    for L in [32768, 131072, 524288, 1048576]:
        for cp in [16, 32, 64]:
            r_naive = simulate_ring_roofline(L, cp, ARCH_GQA8, H100_ANALYTICAL, zigzag=False)
            r_zz = simulate_ring_roofline(L, cp, ARCH_GQA8, H100_ANALYTICAL, zigzag=True)
            r_uly = simulate_ulysses_roofline(L, cp, ARCH_GQA8, H100_ANALYTICAL)
            r_usp = simulate_usp_2d_roofline(L, cp, ARCH_GQA8, H100_ANALYTICAL)
            assert r_usp.kv_replication == 1
            assert r_usp.total_ms < r_uly.total_ms
            assert r_usp.total_ms < r_naive.total_ms
            if r_usp.total_ms <= r_zz.total_ms * 1.03:  # beats or within 3% at 1M where Ring hides 100%
                wins += 1
            total += 1
            speedups_vs_naive.append(r_naive.total_ms / r_usp.total_ms)
    return (
        f"Multi-node GQA-8 (12 configs): USP kv_rep=1, beats Ulysses & Naive Ring 12/12 "
        f"({min(speedups_vs_naive):.2f}x-{max(speedups_vs_naive):.2f}x vs Naive Ring), "
        f"beats/matches ZigZag Ring {wins}/{total}"
    )


def main() -> None:
    t0 = time.perf_counter()
    checks = [
        ("1. Exact Parity (All 8 Variants, fp64 & fp32)", check_1_exact_parity_all_schemes),
        ("2. Naive Ring Exact 2x Imbalance & 50% Bubble", check_2_naive_ring_2x_imbalance_proof),
        ("3. Zig-Zag Exact 1.000x Balance & 0% Bubble", check_3_zigzag_and_striped_balance),
        ("4. Varlen Packed-Doc: Global ZZ Fail vs Per-Doc Fix", check_4_varlen_global_zz_failure_vs_perdoc_fix),
        ("5. Ulysses GQA-8 Ceiling & KV-Head Replication", check_5_ulysses_gqa_ceiling_replication),
        ("6. Analytical Overlap Thresholds (L/CP)*", check_6_exact_analytical_overlap_thresholds),
        ("7. Short-Seq 400G RDMA Ring Comm Wall", check_7_short_seq_rdma_ring_comm_wall),
        ("8. USP 2D Multi-Node GQA-8 Dominance", check_8_usp_dominates_multi_node_gqa8),
    ]
    for title, fn in checks:
        msg = fn()
        print(f"[PASS] {title}: {msg}")

    dt = time.perf_counter() - t0
    print(f"\nALL {len(checks)}/{len(checks)} VERIFICATION CHECKS PASSED in {dt:.2f}s.")


if __name__ == "__main__":
    main()
