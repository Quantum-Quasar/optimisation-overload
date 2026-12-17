"""
Deterministic verification suite for `moe-ep-alltoall-overlap/`.
Runs in < 5 seconds and verifies all mathematical invariants, exactness contracts,
promising breakthroughs, and [NOT PROMISING] failure thresholds.
"""

from __future__ import annotations

import sys
import time
import numpy as np

from routing_sim import (
    MoEConfig,
    compute_load_stats,
    generate_stream_logits,
    plan_eplb_replicas,
    simulate_aux_loss_vs_bias_training,
    simulate_bias_oscillation_and_shift,
    simulate_capacity_factor_routing,
    simulate_node_limited_routing,
    topk_indices_and_values,
    verify_eplb_exact_output_parity,
)
from deepep_overlap import (
    HardwareSpec,
    MoELayerSpec,
    expected_remote_nodes_limited,
    expected_remote_nodes_unconstrained,
    simulate_deepep_layer,
    simulate_fp8_dispatch_vs_combine_precision,
)


def test_1_capacity_factor_conservation_and_drop_collapse() -> None:
    cfg = MoEConfig(num_experts=256, top_k=8, ep_size=32, batch_tokens=4096)
    for mode in ("uniform", "zipf", "domain_shift"):
        rng = np.random.default_rng(101)
        logits, _, _ = generate_stream_logits(cfg, rng, mode=mode, zipf_alpha=1.0)
        prev_drop = 1.0
        for C in (1.0, 1.25, 1.5, 2.0):
            r = simulate_capacity_factor_routing(logits, cfg.top_k, C, cfg.ep_size)
            # Exact slot conservation
            assert r["routed_slots"] + r["dropped_slots"] == r["total_slots"]
            assert r["total_slots"] == float(cfg.batch_tokens * cfg.top_k)
            # Monotonic non-increasing drop rate with C
            assert r["token_drop_rate"] <= prev_drop + 1e-12
            prev_drop = r["token_drop_rate"]
            if mode == "domain_shift" and C == 1.0:
                # Graveyard check: C=1.0 drops > 50% of slots & top-1 tokens under domain shift
                assert r["token_drop_rate"] > 0.50
                assert r["top1_drop_rate"] > 0.50
                assert r["dropped_gate_mass_frac"] > 0.50
            if mode == "zipf" and C == 1.0:
                assert r["token_drop_rate"] > 0.30
                assert r["top1_drop_rate"] > 0.40


def test_2_aux_loss_vs_aux_loss_free_bias() -> None:
    base = simulate_aux_loss_vs_bias_training(aux_alpha=0.0, bias_gamma=0.0, lr=2.0, steps=150, seed=42)
    aux_hi = simulate_aux_loss_vs_bias_training(aux_alpha=5.0, bias_gamma=0.0, lr=2.0, steps=150, seed=42)
    bias_opt = simulate_aux_loss_vs_bias_training(aux_alpha=0.0, bias_gamma=0.02, lr=2.0, steps=150, seed=42)
    bias_osc = simulate_aux_loss_vs_bias_training(aux_alpha=0.0, bias_gamma=0.50, lr=2.0, steps=150, seed=42)

    # Aux-loss high alpha degrades task loss > +0.40 nats & collapses purity while fighting task grad
    assert aux_hi["final_task_loss"] - base["final_task_loss"] > 0.40
    assert aux_hi["final_domain_purity"] < base["final_domain_purity"] - 0.15
    assert aux_hi["mean_grad_cosine"] < -0.50

    # Aux-loss-free optimal gamma achieves MUCH better balance than aux_hi with 0.0 gradient interference
    assert bias_opt["final_expert_imbalance"] < 1.35
    assert bias_opt["final_expert_imbalance"] < aux_hi["final_expert_imbalance"] - 0.70
    assert abs(bias_opt["final_task_loss"] - base["final_task_loss"]) < 1e-12
    assert bias_opt["mean_grad_cosine"] == 0.0
    assert bias_opt["token_drop_rate"] == 0.0

    # Naive large gamma triggers bang-bang oscillation (worse imbalance & >3x higher std)
    assert bias_osc["final_expert_imbalance"] > 2.50
    assert bias_osc["tail_imbalance_std"] > 3.0 * bias_opt["tail_imbalance_std"]


def test_3_bias_gamma_oscillation_256_experts() -> None:
    cfg = MoEConfig(num_experts=256, top_k=8, ep_size=32, batch_tokens=1024)
    r_opt = simulate_bias_oscillation_and_shift(cfg, gamma=0.05, steps_pre=60, steps_post=60, seed=7)
    r_bad = simulate_bias_oscillation_and_shift(cfg, gamma=1.00, steps_pre=60, steps_post=60, seed=7)
    assert r_opt["pre_steady_imbalance"] < 2.0
    assert r_opt["post_steady_imbalance"] < 2.0
    assert r_bad["pre_steady_imbalance"] > 4.0
    assert r_bad["step_to_step_l1_oscillation"] > 4.0 * r_opt["step_to_step_l1_oscillation"]


def test_4_node_limited_routing_hard_invariant() -> None:
    for ep, m_caps in [(16, [1]), (32, [1, 2]), (64, [1, 2, 4])]:
        cfg = MoEConfig(num_experts=256, top_k=8, ep_size=ep, batch_tokens=2048)
        logits, _, _ = generate_stream_logits(
            cfg, np.random.default_rng(202), mode="zipf", zipf_alpha=1.0, cross_node_domains=True
        )
        r_un = simulate_node_limited_routing(logits, cfg, m_nodes=None)
        for m in m_caps:
            r_lim = simulate_node_limited_routing(logits, cfg, m_nodes=m)
            # Exact hard invariant: 0 tokens exceed M_nodes
            assert r_lim["max_distinct_nodes"] <= float(m)
            assert r_lim["mean_remote_nodes_dedup"] < r_un["mean_remote_nodes_dedup"]
            if ep == 64 and m == 4:
                # DeepSeek-V3 sweet spot: >94% affinity retention, ~30% RDMA reduction
                assert r_lim["affinity_mass_retention"] > 0.94
                assert r_lim["mean_remote_nodes_dedup"] <= 3.6


def test_5_eplb_exact_output_parity_and_balance() -> None:
    # Exact bit-level mathematical output parity (0.0 max abs diff)
    max_err = verify_eplb_exact_output_parity(
        num_experts=32, top_k=4, ep_size=8, redundancy_slots=8, d_model=16, batch_tokens=256, seed=123
    )
    assert max_err == 0.0, f"Expected exact 0.0 parity, got {max_err}"

    # Verify imbalance collapse under Zipfian skew with +12.5% HBM (+32 slots on E=256, EP=32)
    cfg = MoEConfig(num_experts=256, top_k=8, ep_size=32, batch_tokens=4096)
    logits, _, _ = generate_stream_logits(cfg, np.random.default_rng(303), mode="zipf", zipf_alpha=1.1)
    topk_idx, _ = topk_indices_and_values(logits, cfg.top_k)
    loads = np.bincount(topk_idx.reshape(-1), minlength=256).astype(np.float64)
    r, slot_to_gpu, m = plan_eplb_replicas(loads, 32, 32)
    assert int(np.sum(r)) == 288
    assert slot_to_gpu.shape[0] == 288
    assert np.all(np.bincount(slot_to_gpu, minlength=32) == 9)
    assert m["baseline_gpu_imbalance"] > 4.0
    assert m["eplb_gpu_imbalance"] <= 1.02


def test_6_deepep_roofline_identities_and_overlap_speedup() -> None:
    hw = HardwareSpec()
    layer = MoELayerSpec()

    # Exact occupancy formula checks
    assert expected_remote_nodes_unconstrained(8, 8) == 0.0
    assert expected_remote_nodes_limited(8, 8, 1) == 0.0
    # For N=8, k=8: 7 * (1 - (7/8)^8) = 4.60208...
    assert abs(expected_remote_nodes_unconstrained(64, 8) - 7.0 * (1.0 - (7.0 / 8.0) ** 8)) < 1e-12
    # For N=8, M=4: 4 * (1 - 1/8) = 3.5
    assert abs(expected_remote_nodes_limited(64, 8, 4) - 3.5) < 1e-12

    # EP=32: Full DeepEP (Ping-Pong + Hierarchical + M<=2 + FP8 Dispatch) >= 4.0x vs Blocking Flat BF16
    r_flat32 = simulate_deepep_layer(
        hw, layer, 32, 1.0, "blocking", 2.0, 2.0, hierarchical_dedup=False, m_nodes_limit=None
    )
    r_opt32 = simulate_deepep_layer(
        hw, layer, 32, 1.0, "pingpong", 1.03125, 2.0, hierarchical_dedup=True, m_nodes_limit=2
    )
    assert r_flat32["t_step_ms"] / r_opt32["t_step_ms"] >= 4.0
    assert r_opt32["mfu_pct"] > 50.0

    # EP=64: Unconstrained Ping-Pong BF16 saturates 400G RDMA (>60% exposed comm, <22% MFU)
    r_un64 = simulate_deepep_layer(
        hw, layer, 64, 1.0, "pingpong", 2.0, 2.0, hierarchical_dedup=True, m_nodes_limit=None
    )
    r_opt64 = simulate_deepep_layer(
        hw, layer, 64, 1.0, "pingpong", 1.03125, 2.0, hierarchical_dedup=True, m_nodes_limit=4
    )
    assert r_un64["exposed_comm_pct"] > 60.0
    assert r_un64["mfu_pct"] < 22.0
    assert r_opt64["t_step_ms"] < r_un64["t_step_ms"] * 0.65
    assert r_opt64["mfu_pct"] > 32.0


def test_7_straggler_tail_amplification_monotonic_and_eplb_recovery() -> None:
    hw = HardwareSpec()
    layer = MoELayerSpec()
    imbs = []
    slowdowns = []
    for ep in (8, 16, 32, 64):
        cfg = MoEConfig(num_experts=256, top_k=8, ep_size=ep, batch_tokens=4096)
        logits, _, _ = generate_stream_logits(cfg, np.random.default_rng(404), mode="zipf", zipf_alpha=1.0)
        topk_idx, _ = topk_indices_and_values(logits, cfg.top_k)
        loads = np.bincount(topk_idx.reshape(-1), minlength=256).astype(np.float64)
        st = compute_load_stats(loads, ep)
        _, _, eplb64 = plan_eplb_replicas(loads, ep, 64)
        m_cap = 2 if ep == 32 else (4 if ep == 64 else max(1, ep // 8))
        sim_id = simulate_deepep_layer(hw, layer, ep, 1.0, "pingpong", 1.03125, 2.0, True, m_cap)
        sim_sk = simulate_deepep_layer(hw, layer, ep, st["gpu_imbalance"], "pingpong", 1.03125, 2.0, True, m_cap)
        sim_ep = simulate_deepep_layer(hw, layer, ep, eplb64["eplb_gpu_imbalance"], "pingpong", 1.03125, 2.0, True, m_cap)
        imbs.append(st["gpu_imbalance"])
        slowdowns.append(sim_sk["t_step_ms"] / sim_id["t_step_ms"])
        # EPLB recovers > 98% of ideal step time
        assert sim_ep["t_step_ms"] <= sim_id["t_step_ms"] * 1.02

    # Straggler tail amplifies strictly monotonically from EP=8 to EP=64
    assert imbs[0] < imbs[1] < imbs[2] < imbs[3]
    assert slowdowns[0] < slowdowns[1] < slowdowns[2] < slowdowns[3]
    assert slowdowns[-1] > 4.5


def test_8_fp8_dispatch_bf16_combine_precision() -> None:
    fp = simulate_fp8_dispatch_vs_combine_precision()
    # BF16+BF16 < FP8-Disp+BF16-Comb < FP8-Disp+FP8-Comb
    assert fp["bf16_disp_bf16_comb_rel_l2"] < fp["fp8_disp_bf16_comb_rel_l2"]
    assert fp["fp8_disp_bf16_comb_rel_l2"] < fp["fp8_disp_fp8_comb_rel_l2"]
    assert fp["fp8_disp_bf16_comb_rel_l2"] < 0.025
    assert fp["fp8_disp_fp8_comb_rel_l2"] > 0.030


def main() -> int:
    tests = [
        test_1_capacity_factor_conservation_and_drop_collapse,
        test_2_aux_loss_vs_aux_loss_free_bias,
        test_3_bias_gamma_oscillation_256_experts,
        test_4_node_limited_routing_hard_invariant,
        test_5_eplb_exact_output_parity_and_balance,
        test_6_deepep_roofline_identities_and_overlap_speedup,
        test_7_straggler_tail_amplification_monotonic_and_eplb_recovery,
        test_8_fp8_dispatch_bf16_combine_precision,
    ]
    t0 = time.perf_counter()
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}")
    elapsed = time.perf_counter() - t0
    print(f"\nALL {len(tests)}/{len(tests)} DETERMINISTIC CHECKS PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
