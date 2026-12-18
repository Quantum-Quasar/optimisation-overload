"""Unit and parity tests for `ten-million-ctx-memory-fabric/`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from fabric_model import (
    DEEPSEEK_671B_MOE_MLA,
    LLAMA3_70B_GQA8,
    FabricHardwareSpec,
    cxl_queueing_latency_ms,
    hbm_only_min_gpus,
    pim_sketch_scan_ms,
    verify_pim_sketch_exactness,
)
from simulator import simulate_pathway


def test_kv_and_sketch_footprints_10m() -> None:
    # 70B-GQA-8: 320 KiB/tok -> 3,276.8 GB at 10M tokens; sketch 128x smaller (25.6 GB)
    assert LLAMA3_70B_GQA8.kv_bytes_per_token == 327_680
    assert abs(LLAMA3_70B_GQA8.total_kv_gb(10_000_000) - 3276.8) < 1e-6
    assert abs(LLAMA3_70B_GQA8.sketch_compression_ratio - 128.0) < 1e-9
    assert abs(LLAMA3_70B_GQA8.total_sketch_gb(10_000_000) - 25.6) < 1e-6

    # 671B-MoE-MLA: 70,272 B/tok -> 702.72 GB at 10M; sketch 64x smaller (~10.98 GB)
    assert DEEPSEEK_671B_MOE_MLA.kv_bytes_per_token == 70_272
    assert abs(DEEPSEEK_671B_MOE_MLA.total_kv_gb(10_000_000) - 702.72) < 1e-6
    assert abs(DEEPSEEK_671B_MOE_MLA.sketch_compression_ratio - 64.0) < 1e-9
    assert DEEPSEEK_671B_MOE_MLA.total_sketch_gb(10_000_000) < 11.0


def test_hbm_only_oom_wall() -> None:
    hw = FabricHardwareSpec()
    assert hbm_only_min_gpus(LLAMA3_70B_GQA8, 10_000_000, hw) == 18
    assert hbm_only_min_gpus(DEEPSEEK_671B_MOE_MLA, 10_000_000, hw) == 4


def test_pim_sketch_admissibility_and_fp64_parity() -> None:
    for seed in (42, 101, 202):
        ex = verify_pim_sketch_exactness(n_pages=256, page_tokens=64, d_head=64, top_k=16, seed=seed)
        assert ex["admissibility_violations"] == 0
        assert ex["min_upper_bound_slack"] >= -1e-12
        assert ex["max_abs_err"] < 1e-13
        assert ex["rel_l2_err"] < 1e-13


def test_cxl_queueing_monotonicity() -> None:
    hw = FabricHardwareSpec()
    l_low = cxl_queueing_latency_ms(20_000_000, 0.20, hw)
    l_mid = cxl_queueing_latency_ms(20_000_000, 0.72, hw)
    l_sat = cxl_queueing_latency_ms(20_000_000, 0.98, hw)
    assert 0.0 < l_low < l_mid < l_sat
    assert l_sat > l_mid * 5.0


def test_pim_scan_subms() -> None:
    hw = FabricHardwareSpec()
    assert pim_sketch_scan_ms(DEEPSEEK_671B_MOE_MLA, 10_000_000, hw, n_gpus=1) < 0.20
    assert pim_sketch_scan_ms(LLAMA3_70B_GQA8, 10_000_000, hw, n_gpus=2) <= 0.201


def test_omnitier_conservation_and_subms_10m() -> None:
    hw = FabricHardwareSpec()
    res_mla = simulate_pathway("omnitier_hysteresis", DEEPSEEK_671B_MOE_MLA, 10_000_000, "RepoAgent-10M", 100, 42, hw, n_gpus=1)
    assert res_mla.capacity_conservation_violations == 0
    assert res_mla.disjointness_violations == 0
    assert res_mla.byte_conservation_error == 0.0
    assert res_mla.p99_fabric_overhead_ms < 1.0
    assert res_mla.waf == 1.0
    assert res_mla.cxl_bi_traffic_gb == 0.0
    assert res_mla.zns_max_open_zones_used <= hw.zns_max_open_zones
    assert res_mla.zns_open_zone_rejections == 0

    res_70b = simulate_pathway("omnitier_hysteresis", LLAMA3_70B_GQA8, 10_000_000, "EnterpriseRAG-10M", 100, 101, hw, n_gpus=2)
    assert res_70b.capacity_conservation_violations == 0
    assert res_70b.disjointness_violations == 0
    assert res_70b.p99_fabric_overhead_ms < 1.0
    assert res_70b.waf == 1.0
    assert res_70b.cxl_bi_traffic_gb == 0.0


def test_hysteresis_beats_no_hysteresis_and_lru() -> None:
    hw = FabricHardwareSpec()
    r_hyst = simulate_pathway("omnitier_hysteresis", LLAMA3_70B_GQA8, 10_000_000, "AdversarialDrift-10M", 100, 202, hw, n_gpus=2)
    r_no = simulate_pathway("omnitier_no_hysteresis", LLAMA3_70B_GQA8, 10_000_000, "AdversarialDrift-10M", 100, 202, hw, n_gpus=2)
    r_lru = simulate_pathway("uncoordinated_4tier_lru", LLAMA3_70B_GQA8, 10_000_000, "AdversarialDrift-10M", 100, 202, hw, n_gpus=2)

    assert r_hyst.migration_amplification < r_no.migration_amplification
    assert r_hyst.p99_fabric_overhead_ms < r_no.p99_fabric_overhead_ms
    assert r_hyst.p99_fabric_overhead_ms < r_lru.p99_fabric_overhead_ms
    assert r_hyst.direct_bypass_reads > 0
    assert r_lru.cxl_bi_traffic_gb > 0.0


def test_dead_ends_falsified() -> None:
    hw = FabricHardwareSpec()
    r_2tier = simulate_pathway("naive_2tier_conv_nvme", LLAMA3_70B_GQA8, 10_000_000, "EnterpriseRAG-10M", 100, 101, hw, n_gpus=2)
    assert r_2tier.p99_fabric_overhead_ms > 400.0
    assert r_2tier.waf > 3.2

    r_nopim = simulate_pathway("full_10m_cxl_nopim", LLAMA3_70B_GQA8, 10_000_000, "RepoAgent-10M", 100, 42, hw, n_gpus=2)
    assert r_nopim.p99_fabric_overhead_ms > 10_000.0
