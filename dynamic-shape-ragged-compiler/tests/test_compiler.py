"""Unit, numerical-parity, DP-exactness, and falsification tests for
`dynamic-shape-ragged-compiler/`.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from compiler_models import (
    B200_TP2_LLAMA70B,
    H100_TP4_LLAMA70B,
    ServingBatch,
    _build_prefix_sums,
    bucket_interval_cost,
    evaluate_eager_ungraphed,
    evaluate_guardbudget_symjit,
    evaluate_static_2d_padded,
    evaluate_static_pow2_1d,
    evaluate_symbolic_varlen_only,
    evaluate_symgraph_ragged_dp,
    evaluate_unbounded_cudagraph_pool,
    evaluate_unguarded_shapespec_jit,
    generate_serving_traces,
    roofline_launch_cutoff_tokens,
    solve_dp_buckets_dnc,
    solve_dp_buckets_exact,
    verify_fp64_ragged_parity,
)


def test_fp64_ragged_varlen_exact_parity():
    """Ragged CSR-packed varlen attention + 1D bucketed GEMMs match per-sequence FP64 reference."""
    parity = verify_fp64_ragged_parity(seed=42)
    assert parity["max_abs_err"] < 1e-13
    assert parity["varlen_attn_pairs"] == parity["exact_attn_pairs"]
    assert parity["attn_2d_waste_ratio"] > 4.0


@pytest.mark.parametrize("k", [1, 2, 4, 8, 16])
def test_dnc_dp_matches_exact_dp(k: int):
    """O(K N log N) D&C DP matches O(K N^2) exact DP to <1e-10 across synthetic distributions."""
    rng = np.random.default_rng(1234 + k)
    xs = sorted(int(x) for x in rng.choice(np.arange(1, 2000), size=60, replace=False))
    ws = [float(w) for w in rng.integers(1, 50, size=len(xs))]
    exact_cost, exact_buckets = solve_dp_buckets_exact(xs, ws, k)
    dnc_cost, dnc_buckets = solve_dp_buckets_dnc(xs, ws, k)
    assert abs(exact_cost - dnc_cost) < 1e-10
    assert len(dnc_buckets) == k
    assert dnc_buckets[-1] == xs[-1]


def test_quadrangle_inequality_empirical():
    """Verify Monge / Quadrangle inequality C(a,c) + C(b,d) <= C(a,d) + C(b,c) on sorted tokens."""
    xs = np.array([4, 9, 17, 33, 65, 130, 512, 1025], dtype=np.float64)
    ws = np.array([10, 25, 15, 40, 8, 12, 5, 3], dtype=np.float64)
    pw, pwx = _build_prefix_sums(xs, ws)
    n = len(xs)
    for a in range(n):
        for b in range(a, n):
            for c in range(b, n):
                for d in range(c, n):
                    lhs = bucket_interval_cost(a, c, xs, pw, pwx) + bucket_interval_cost(b, d, xs, pw, pwx)
                    rhs = bucket_interval_cost(a, d, xs, pw, pwx) + bucket_interval_cost(b, c, xs, pw, pwx)
                    assert lhs <= rhs + 1e-9


def test_hbm_graph_pool_cap_invariance():
    """SymGraph-RaggedDP and GuardBudget-SymJIT never exceed the HBM graph budget."""
    traces = generate_serving_traces(seed=20261218)
    for hw in (H100_TP4_LLAMA70B, B200_TP2_LLAMA70B):
        for tname, batches in traces.items():
            sg = evaluate_symgraph_ragged_dp(hw, tname, batches, k_buckets=16)
            gb = evaluate_guardbudget_symjit(hw, tname, batches, k_buckets=16, recompile_budget=2)
            assert not sg.oom_violation
            assert not gb.oom_violation
            assert sg.hbm_graph_gb <= hw.graph_hbm_budget_gb + 1e-9
            assert gb.hbm_graph_gb <= hw.graph_hbm_budget_gb + 1e-9


def test_guardbudget_hard_recompile_cap_on_adversarial_stream():
    """GuardBudget-SymJIT strictly bounds recompilations to <= 1 + R_max even on all-unique shapes."""
    # Adversarial stream: 500 consecutive unique token counts
    adv_batches = [
        ServingBatch(batch_size=1, active_tokens=(i,), kv_lengths=(max(128, i),))
        for i in range(1, 501)
    ]
    r_max = 2
    gb = evaluate_guardbudget_symjit(
        H100_TP4_LLAMA70B, "Adversarial-Unique", adv_batches, k_buckets=16, recompile_budget=r_max
    )
    ung = evaluate_unguarded_shapespec_jit(H100_TP4_LLAMA70B, "Adversarial-Unique", adv_batches)
    assert gb.num_recompiles <= 1 + r_max
    assert ung.num_recompiles == 500
    assert ung.jit_stall_pct > 90.0
    assert gb.total_time_ms < ung.total_time_ms * 0.1


def test_falsify_all_four_dead_ends():
    """Explicitly falsify all 4 concrete dead ends with quantitative thresholds."""
    traces = generate_serving_traces(seed=20261218)
    hw = H100_TP4_LLAMA70B

    # 1. Eager ungraphed on small-batch decode loses >40% to CPU launch overhead
    eager_sb = evaluate_eager_ungraphed(hw, "SmallBatch-Decode", traces["SmallBatch-Decode"])
    assert eager_sb.launch_overhead_pct > 40.0

    # 2. Naive pow2 static bucketing wastes >30% tokens on heavy-tailed / Zipfian traces;
    #    Static 2D padded wastes >85% FLOPs on ragged prefill/Pareto traces
    pow2_zipf = evaluate_static_pow2_1d(hw, "Zipfian-Skew", traces["Zipfian-Skew"])
    pad2d_pareto = evaluate_static_2d_padded(hw, "Pareto-HeavyTail", traces["Pareto-HeavyTail"])
    assert pow2_zipf.padding_waste_pct > 33.0
    assert pad2d_pareto.padding_waste_pct > 85.0

    # 3. Unguarded shape-specialized JIT loses >50% to compile storms on heavy-tailed traffic
    jit_pareto = evaluate_unguarded_shapespec_jit(hw, "Pareto-HeavyTail", traces["Pareto-HeavyTail"])
    jit_zipf = evaluate_unguarded_shapespec_jit(hw, "Zipfian-Skew", traces["Zipfian-Skew"])
    assert jit_pareto.jit_stall_pct > 50.0
    assert jit_zipf.jit_stall_pct > 50.0

    # 4. Unbounded CUDA Graph pool exhausts HBM budget (OOM violation)
    unb_pareto = evaluate_unbounded_cudagraph_pool(hw, "Pareto-HeavyTail", traces["Pareto-HeavyTail"])
    unb_zipf = evaluate_unbounded_cudagraph_pool(hw, "Zipfian-Skew", traces["Zipfian-Skew"])
    assert unb_pareto.oom_violation
    assert unb_zipf.oom_violation
    assert unb_pareto.hbm_graph_gb > hw.graph_hbm_budget_gb * 10.0


def test_symgraph_ragged_dp_dominates_all_non_oom_baselines():
    """SymGraph-RaggedDP beats or matches every non-OOM baseline across all traces & GPUs."""
    traces = generate_serving_traces(seed=20261218)
    for hw in (H100_TP4_LLAMA70B, B200_TP2_LLAMA70B):
        assert roofline_launch_cutoff_tokens(hw) > 16
        for tname, batches in traces.items():
            sg = evaluate_symgraph_ragged_dp(hw, tname, batches, k_buckets=16)
            eager = evaluate_eager_ungraphed(hw, tname, batches)
            pow2 = evaluate_static_pow2_1d(hw, tname, batches)
            pad2d = evaluate_static_2d_padded(hw, tname, batches)
            jit = evaluate_unguarded_shapespec_jit(hw, tname, batches)
            sym = evaluate_symbolic_varlen_only(hw, tname, batches)

            assert not sg.oom_violation
            assert sg.total_time_ms <= sym.total_time_ms + 1e-6
            assert sg.total_time_ms <= pow2.total_time_ms + 1e-6
            assert sg.total_time_ms <= pad2d.total_time_ms + 1e-6
            assert sg.total_time_ms <= jit.total_time_ms + 1e-6
            # On Pareto-HeavyTail and SmallBatch-Decode, strictly beats eager & symbolic
            if tname in ("Pareto-HeavyTail", "SmallBatch-Decode"):
                assert sg.total_time_ms < eager.total_time_ms * 0.65
                assert sg.total_time_ms < sym.total_time_ms * 0.85
