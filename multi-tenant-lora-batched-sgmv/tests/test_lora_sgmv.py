"""Unit and numerical parity tests for Lab 1: multi-tenant-lora-batched-sgmv."""

import os
import sys
import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from sgmv_kernel import (
    BatchedLoRARequest,
    generate_synthetic_adapters,
    reference_merged_forward,
    tiered_sgmv_prefix_coalesce_forward,
    uniform_pad64_bgmv_forward,
)
from tiered_fair_scheduler import (
    GPUHardwareSpec,
    H100_SXM5,
    adapter_size_mb,
    compute_dual_tier_pinning,
    generate_multitenant_workload,
    jain_fairness_index,
    run_cyclic_thrashing_stress,
    simulate_serving,
)


@pytest.mark.parametrize("outlier_scale,tol", [(0.0, 1e-13), (12.0, 1e-12)])
def test_sgmv_prefix_coalesce_exact_fp64_parity(outlier_scale: float, tol: float) -> None:
    rng = np.random.default_rng(123)
    W0 = rng.standard_normal((48, 48)) * 0.1
    adapters = generate_synthetic_adapters(16, 48, 48, seed=99, outlier_scale=outlier_scale)
    shared = {p: rng.standard_normal((12, 48)) for p in range(3)}
    reqs = [
        BatchedLoRARequest(
            req_id=i,
            adapter_id=i % 3,
            prefix_id=(i % 3) if i < 12 else -1,
            X_prefix=shared[i % 3] if i < 12 else rng.standard_normal((8, 48)),
            X_suffix=rng.standard_normal((4, 48)),
        )
        for i in range(16)
    ]
    ref = reference_merged_forward(W0, adapters, reqs)
    out, acct = tiered_sgmv_prefix_coalesce_forward(W0, adapters, reqs, sram_pinned=[0, 1])
    max_err = max(float(np.max(np.abs(a - b))) for a, b in zip(ref, out))
    assert max_err < tol
    assert acct.padding_waste_ratio == 1.0
    assert acct.prefix_coalesce_factor > 2.0
    assert acct.lora_weight_bytes_sram > 0


def test_uniform_pad64_waste_and_parity() -> None:
    rng = np.random.default_rng(17)
    W0 = rng.standard_normal((32, 32)) * 0.1
    adapters = generate_synthetic_adapters(8, 32, 32, ranks=(4, 8), rank_probs=(0.5, 0.5), seed=5)
    reqs = [
        BatchedLoRARequest(i, i % 8, -1, rng.standard_normal((8, 32)), rng.standard_normal((4, 32)))
        for i in range(8)
    ]
    ref = reference_merged_forward(W0, adapters, reqs)
    out_pad, acct_pad = uniform_pad64_bgmv_forward(W0, adapters, reqs, r_max=64)
    max_err = max(float(np.max(np.abs(a - b))) for a, b in zip(ref, out_pad))
    assert max_err < 1e-13
    assert acct_pad.padding_waste_ratio >= 8.0


def test_dual_tier_pinning_respects_capacities() -> None:
    profs, _ = generate_multitenant_workload(num_requests=200, num_adapters=120, seed=11)
    sram_pin, hbm_pin = compute_dual_tier_pinning(profs, H100_SXM5)
    by_id = {p.adapter_id: p for p in profs}
    assert sram_pin.issubset(hbm_pin)
    assert sum(by_id[a].size_mb for a in sram_pin) <= H100_SXM5.sram_cap_mb + 1e-6
    assert sum(by_id[a].size_mb for a in hbm_pin) <= H100_SXM5.hbm_cap_mb + 1e-6
    assert len(sram_pin) > 0


def test_jain_fairness_bounds() -> None:
    assert abs(jain_fairness_index([10.0, 10.0, 10.0, 10.0]) - 1.0) < 1e-12
    assert jain_fairness_index([100.0, 1.0, 1.0, 1.0]) < 0.30


def test_cyclic_lru_thrashing_vs_pinning() -> None:
    res = run_cyclic_thrashing_stress(cache_capacity=16, cycles=8)
    assert res["lru_hit_rate"] == 0.0
    assert abs(res["pinned_hit_rate"] - 16.0 / 17.0) < 1e-12
    assert res["swap_reduction_factor"] == 17.0


def test_overload_fairness_guard_prevents_cold_starvation() -> None:
    hw = GPUHardwareSpec(
        name="H100-SXM5-80GB",
        bw_sram_gbps=12000.0,
        bw_hbm_gbps=3350.0,
        bw_pcie_gbps=64.0,
        t_dma_fixed_ms=0.25,
        sram_cap_mb=32.0,
        hbm_cap_mb=1024.0,
        base_step_ms=2.0,
        base_prefill_ms_per_tok=0.015,
        flops_tflops=989.0,
    )
    profs, reqs = generate_multitenant_workload(
        num_requests=1200, num_adapters=260, zipf_s=1.20,
        arrival_rate_rps=320.0, prefix_share_prob=0.75, slo_ttft_ms=450.0, seed=2026
    )
    m_fair = simulate_serving(profs, reqs, hw, "DualTier-CSF-DRF", max_batch_size=24)
    m_greedy = simulate_serving(profs, reqs, hw, "Greedy-SRAM-NoFairness", max_batch_size=24)
    assert m_fair.cold_tenant_p99_ms < 0.25 * m_greedy.cold_tenant_p99_ms
    assert m_fair.jain_fairness > m_greedy.jain_fairness
    assert adapter_size_mb(8) == 2.0 * adapter_size_mb(4)
