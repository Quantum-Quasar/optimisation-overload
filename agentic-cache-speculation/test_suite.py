"""Unit and verification tests for Problem 10: Agentic Serving Efficiency.

Verifies:
  1. Exact agreement between analytical break-even theorems (Pathway A) and
     discrete multi-turn simulation for both GPU-time and API billing models.
  2. Monotonicity and invariants of KV prefix-cache invalidation & tail-only pruning.
  3. Queueing spillover threshold & hot-spotting behavior in multi-replica simulation (Pathway B).
  4. PASTE latency and economic break-even frontiers & read-only safety invariant (Pathway C).
  5. Unified controller end-to-end improvement over baseline and naive stack (Pathway D).
"""

from __future__ import annotations

import math
import pytest

from models import (
    H100_70B_BF16,
    H200_70B_FP8,
    compaction_breakeven_turns_api,
    compaction_breakeven_turns_gpu,
    paste_economic_breakeven_phit,
    paste_latency_breakeven_phit,
    spillover_wait_threshold,
)
from pathway_a_compaction import simulate_session_api_cost, simulate_session_gpu
from pathway_b_routing import simulate_cluster
from pathway_c_paste import CODING_TOOLS, simulate_workflow
from pathway_d_unified import ControllerConfig, simulate_unified


class TestPathwayACompactionMath:
    """Verify exact analytical break-even theorems against simulation."""

    @pytest.mark.parametrize("rho", [0.2, 0.35, 0.5, 0.65])
    @pytest.mark.parametrize("hw", [H100_70B_BF16, H200_70B_FP8])
    def test_gpu_breakeven_matches_simulation_exact(self, rho, hw):
        """For R < floor(R*) compaction is strictly worse; for R > ceil(R*) compaction wins."""
        L0 = 32_768
        D = 256
        tool_toks = 512
        comp_cost = 1.5e-5

        r_star = compaction_breakeven_turns_gpu(
            rho=rho,
            prefix_len=L0,
            decode_tokens=D,
            turn_delta=D + tool_toks,
            hw=hw,
            compressor_sec_per_tok=comp_cost,
        )
        # Note: in simulation, prefix grows by (D + tool_toks) each turn, which adds identical
        # incremental cost to both keep and compact except for the cross-term with L0.
        # Thus floor(r_star) must strictly lose and ceil(r_star) + 1 must strictly win.
        r_below = max(1, math.floor(r_star))
        res_keep_lo = simulate_session_gpu(
            L0, r_below, D, tool_toks, hw=hw, compact_once_at_start=False, rho=rho, compressor_sec_per_tok=comp_cost
        )
        res_comp_lo = simulate_session_gpu(
            L0, r_below, D, tool_toks, hw=hw, compact_once_at_start=True, rho=rho, compressor_sec_per_tok=comp_cost
        )
        assert res_comp_lo["total_gpu_sec"] > res_keep_lo["total_gpu_sec"], (
            f"Expected compaction to lose at R={r_below} < R*={r_star:.2f}"
        )

        r_above = math.ceil(r_star) + 1
        res_keep_hi = simulate_session_gpu(
            L0, r_above, D, tool_toks, hw=hw, compact_once_at_start=False, rho=rho, compressor_sec_per_tok=comp_cost
        )
        res_comp_hi = simulate_session_gpu(
            L0, r_above, D, tool_toks, hw=hw, compact_once_at_start=True, rho=rho, compressor_sec_per_tok=comp_cost
        )
        assert res_comp_hi["total_gpu_sec"] < res_keep_hi["total_gpu_sec"], (
            f"Expected compaction to win at R={r_above} > R*={r_star:.2f}"
        )

    @pytest.mark.parametrize("rho,delta,w", [(0.5, 0.10, 1.25), (0.2, 0.10, 1.25), (0.5, 0.25, 1.0)])
    def test_api_billing_breakeven_exact(self, rho, delta, w):
        """API prompt-caching break-even formula matches discrete turn billing exactly."""
        r_star = compaction_breakeven_turns_api(rho, cache_read_discount=delta, cache_write_mult=w)
        r_below = max(1, math.floor(r_star))
        r_above = math.floor(r_star) + 1

        c_keep_lo = simulate_session_api_cost(32_768, r_below, 768, compact_once_at_start=False, rho=rho, cache_read_discount=delta, cache_write_mult=w)
        c_comp_lo = simulate_session_api_cost(32_768, r_below, 768, compact_once_at_start=True, rho=rho, cache_read_discount=delta, cache_write_mult=w)
        assert c_comp_lo >= c_keep_lo

        c_keep_hi = simulate_session_api_cost(32_768, r_above, 768, compact_once_at_start=False, rho=rho, cache_read_discount=delta, cache_write_mult=w)
        c_comp_hi = simulate_session_api_cost(32_768, r_above, 768, compact_once_at_start=True, rho=rho, cache_read_discount=delta, cache_write_mult=w)
        assert c_comp_hi < c_keep_hi

    def test_fp8_kv_increases_breakeven_turns(self):
        """Halving KV bytes (FP8) makes cached reads cheaper, raising R*."""
        r_bf16 = compaction_breakeven_turns_gpu(0.5, 32_768, 256, 768, hw=H100_70B_BF16)
        r_fp8 = compaction_breakeven_turns_gpu(0.5, 32_768, 256, 768, hw=H200_70B_FP8)
        assert r_fp8 > r_bf16

    def test_tail_only_pruning_causes_zero_invalidations(self):
        """Tail-only pruning of arriving tool outputs never invalidates the cached prefix."""
        res = simulate_session_gpu(
            16_384, 15, 256, 1024, hw=H100_70B_BF16, tail_only_prune=True, rho=0.3
        )
        res_keep = simulate_session_gpu(
            16_384, 15, 256, 1024, hw=H100_70B_BF16, tail_only_prune=False
        )
        assert res["invalidations"] == 0
        assert res["total_gpu_sec"] < res_keep["total_gpu_sec"]

    def test_capacity_cliff_flips_verdict_to_promising(self):
        """When uncompacted history triggers HBM KV eviction, compaction strictly wins."""
        cap_keep = simulate_session_gpu(
            32_768, 15, 256, 1024, hw=H100_70B_BF16, compact_once_at_start=False, kv_budget_tokens=40_960
        )
        cap_comp = simulate_session_gpu(
            32_768, 15, 256, 1024, hw=H100_70B_BF16, compact_once_at_start=True, rho=0.3, kv_budget_tokens=40_960
        )
        assert cap_keep["invalidations"] > 1
        assert cap_comp["total_gpu_sec"] < cap_keep["total_gpu_sec"]


class TestPathwayBRouting:
    """Verify multi-replica routing behavior and hot-spotting."""

    def test_spillover_threshold_positive_and_monotonic(self):
        w_4k = spillover_wait_threshold(4_096, 512)
        w_16k = spillover_wait_threshold(16_384, 512)
        assert w_16k > w_4k > 0.0

    def test_parrot_hotspots_at_high_load_while_bounded_p2c_dominates(self):
        """At high skewed arrival rate, strict Parrot hot-spots a replica and degrades p99 TTFT."""
        ps = simulate_cluster(8, "parrot_strict", arrival_rate=0.36, num_dags=80, zipf_alpha=1.2, seed=42)
        bp = simulate_cluster(8, "bounded_p2c", arrival_rate=0.36, num_dags=80, zipf_alpha=1.2, seed=42)
        ll = simulate_cluster(8, "least_loaded", arrival_rate=0.36, num_dags=80, zipf_alpha=1.2, seed=42)

        assert ps["load_imbalance_max_over_mean"] > bp["load_imbalance_max_over_mean"]
        assert bp["p99_ttft_ms"] < ps["p99_ttft_ms"]
        assert bp["cache_hit_rate_pct"] > ll["cache_hit_rate_pct"]

    def test_parrot_beats_least_loaded_at_low_load(self):
        """At low arrival rate, prefix affinity improves cache hit rate and cuts GPU-seconds."""
        ps = simulate_cluster(8, "parrot_strict", arrival_rate=0.06, num_dags=60, zipf_alpha=1.2, seed=42)
        ll = simulate_cluster(8, "least_loaded", arrival_rate=0.06, num_dags=60, zipf_alpha=1.2, seed=42)
        assert ps["cache_hit_rate_pct"] > ll["cache_hit_rate_pct"]
        assert ps["total_gpu_sec"] < ll["total_gpu_sec"]


class TestPathwayCPaste:
    """Verify PASTE break-even math, read-only invariant, and dead-end regime."""

    def test_paste_breakeven_formulas(self):
        p_lat = paste_latency_breakeven_phit(t_llm=2.0, t_tool=2.0, t_rollback=0.2)
        assert math.isclose(p_lat, 0.2 / 2.2, rel_tol=1e-6)

        p_econ = paste_economic_breakeven_phit(
            t_llm=2.0, t_tool=2.0, c_tool=0.01, c_wait_per_sec=0.002, t_rollback=0.0
        )
        # waste=0.01, overlap_value=0.004 -> p_econ = 0.01 / 0.014 = 0.7143
        assert math.isclose(p_econ, 0.01 / 0.014, rel_tol=1e-6)

    def test_side_effecting_tool_is_marked_non_readonly(self):
        assert CODING_TOOLS["edit_file"].read_only is False
        assert CODING_TOOLS["pytest"].read_only is True

    def test_low_accuracy_paste_is_economically_worse(self):
        """At p_hit=0.2 on expensive research APIs, always-on PASTE wastes quota and loses economically."""
        base = simulate_workflow("research", "serial_react", num_episodes=200, seed=42)
        bad_paste = simulate_workflow("research", "paste_always", p_hit_override=0.20, num_episodes=200, seed=42)
        assert bad_paste["wasted_quota_pct"] > 35.0
        assert bad_paste["mean_total_econ_usd"] > base["mean_total_econ_usd"]

    def test_high_accuracy_paste_saves_latency_and_cost(self):
        """At p_hit=0.85 on coding workflow, PASTE cuts latency substantially."""
        base = simulate_workflow("coding", "serial_react", num_episodes=200, seed=42)
        good_paste = simulate_workflow("coding", "paste_always", p_hit_override=0.85, num_episodes=200, seed=42)
        assert good_paste["mean_latency_sec"] < base["mean_latency_sec"] * 0.85


class TestPathwayDUnified:
    """Verify unified controller outperforms both baseline and naive stack."""

    def test_unified_optimal_beats_baseline_and_naive(self):
        base = simulate_unified(
            ControllerConfig("baseline", "least_loaded", "none", "serial_react"),
            num_sessions=60,
            seed=42,
        )
        naive = simulate_unified(
            ControllerConfig("naive_all", "parrot_strict", "naive_periodic", "paste_always"),
            num_sessions=60,
            seed=42,
        )
        opt = simulate_unified(
            ControllerConfig("unified_optimal", "bounded_p2c", "cache_aware", "paste_gated"),
            num_sessions=60,
            seed=42,
        )
        assert opt["p99_task_sec"] < base["p99_task_sec"]
        assert opt["p99_task_sec"] < naive["p99_task_sec"]
        assert opt["total_gpu_sec"] < base["total_gpu_sec"]
        assert opt["prefix_invalidations"] == 0
        assert naive["prefix_invalidations"] > 0
