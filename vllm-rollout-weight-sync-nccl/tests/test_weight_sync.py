"""Unit & parity tests for `vllm-rollout-weight-sync-nccl`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    default_workloads,
    eval_alg1_zerocopy_cudaipc_fp8_nccl,
    eval_alg2_pipelined_bucket_overlap_refit,
    eval_d1_disk_checkpoint_reload,
    eval_d2_host_cpu_staging_bf16,
    eval_d3_serialized_unfused_bf16_nccl,
    verify_fp8_zerocopy_sync_parity,
)


def test_fp8_zerocopy_sync_parity():
    p = verify_fp8_zerocopy_sync_parity(seed=101, n_elems=4096)
    assert p["sync_drift"] == 0.0
    assert p["rel_quant_err"] < 0.015


def test_both_novel_algs_under_500ms_slo():
    for w in default_workloads():
        a1 = eval_alg1_zerocopy_cudaipc_fp8_nccl(w)
        a2 = eval_alg2_pipelined_bucket_overlap_refit(w)
        assert a1.meets_500ms_slo and a1.total_sync_ms < 500.0
        assert a2.meets_500ms_slo and a2.total_sync_ms < 500.0


def test_alg2_pipelining_strictly_beats_alg1():
    for w in default_workloads():
        a1 = eval_alg1_zerocopy_cudaipc_fp8_nccl(w)
        a2 = eval_alg2_pipelined_bucket_overlap_refit(w)
        assert a2.total_sync_ms < a1.total_sync_ms


def test_d1_and_d2_violate_500ms_slo():
    for w in default_workloads():
        d1 = eval_d1_disk_checkpoint_reload(w)
        d2 = eval_d2_host_cpu_staging_bf16(w)
        assert not d1.meets_500ms_slo
        assert not d2.meets_500ms_slo
        assert d1.total_sync_ms > 2500.0
        assert d2.total_sync_ms > 1000.0


def test_d3_fails_500ms_on_internode_and_slower_than_alg2():
    for w in default_workloads():
        a2 = eval_alg2_pipelined_bucket_overlap_refit(w)
        d3 = eval_d3_serialized_unfused_bf16_nccl(w)
        assert d3.total_sync_ms / a2.total_sync_ms >= 2.2
        if "InterNode" in w.name:
            assert not d3.meets_500ms_slo


def test_fp8_cuts_wire_payload_nearly_2x():
    for w in default_workloads():
        a1 = eval_alg1_zerocopy_cudaipc_fp8_nccl(w)
        d3 = eval_d3_serialized_unfused_bf16_nccl(w)
        assert d3.payload_gb_per_rank / a1.payload_gb_per_rank > 1.90
