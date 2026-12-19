"""Unit and fault-injection parity tests for `ecc-sram-scrubbing-silent-error`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    DEFAULT_WORKLOADS,
    eval_full_dmr_baseline,
    eval_passive_secded_noscrub,
    eval_proactive_scrub_only,
    eval_scrub_plus_layernorm_guard,
    eval_unfused_full_crc32,
    verify_layernorm_checksum_fault_injection,
)


def test_clean_zero_false_positives_and_high_detection() -> None:
    for seed in (9, 42, 123):
        fi = verify_layernorm_checksum_fault_injection(seed=seed, trials=300, dim=64)
        assert fi["false_positives"] == 0.0
        assert fi["max_clean_sum_err"] < 1e-12
        assert fi["detection_rate"] >= 0.99


def test_combined_alg2_achieves_100x_sdc_reduction_under_03pct() -> None:
    for w in DEFAULT_WORKLOADS:
        a2 = eval_scrub_plus_layernorm_guard(w)
        assert a2.sdc_reduction_factor >= 100.0
        assert a2.compute_overhead_pct < 0.3
        assert a2.extra_hbm_passes == 0


def test_proactive_scrub_beats_passive_secded() -> None:
    for w in DEFAULT_WORKLOADS:
        a1 = eval_proactive_scrub_only(w)
        d1 = eval_passive_secded_noscrub(w)
        assert a1.undetected_sdc_per_kh < d1.undetected_sdc_per_kh / 5.0
        assert a1.compute_overhead_pct < 0.1


def test_combined_alg2_strictly_beats_scrub_only() -> None:
    for w in DEFAULT_WORKLOADS:
        a1 = eval_proactive_scrub_only(w)
        a2 = eval_scrub_plus_layernorm_guard(w)
        assert a2.undetected_sdc_per_kh < a1.undetected_sdc_per_kh / 20.0


def test_dmr_and_unfused_crc32_violate_overhead_budget() -> None:
    for w in DEFAULT_WORKLOADS:
        a2 = eval_scrub_plus_layernorm_guard(w)
        d2 = eval_full_dmr_baseline(w)
        d3 = eval_unfused_full_crc32(w)
        assert d2.compute_overhead_pct / a2.compute_overhead_pct >= 300.0
        assert d3.compute_overhead_pct / a2.compute_overhead_pct >= 10.0
        assert d3.extra_hbm_passes >= 1


def test_passive_secded_has_100x_higher_sdc_than_alg2() -> None:
    for w in DEFAULT_WORKLOADS:
        a2 = eval_scrub_plus_layernorm_guard(w)
        d1 = eval_passive_secded_noscrub(w)
        assert d1.undetected_sdc_per_kh / a2.undetected_sdc_per_kh >= 100.0
