"""Unit and parity tests for `async-checkpoint-pinned-ringbuf`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    DEFAULT_WORKLOADS,
    LockFreeSPSCRingBuffer,
    eval_lockfree_pinned_ringbuf,
    eval_pageable_host_async,
    eval_pipelined_nvme_s3_drainer,
    eval_single_slot_backpressure,
    eval_sync_storage_checkpoint,
    verify_bit_exact_ringbuf_integrity,
)


def test_bit_exact_spsc_ringbuf_integrity() -> None:
    for seed in (5, 42, 88):
        p = verify_bit_exact_ringbuf_integrity(seed=seed, num_snapshots=20, payload_bytes=2048)
        assert p["byte_mismatches"] == 0
        assert p["verified_snapshots"] == 20


def test_spsc_ringbuf_rejects_overflow_safely() -> None:
    rb = LockFreeSPSCRingBuffer(capacity=2)
    assert rb.try_enqueue(b"slot0")
    assert rb.try_enqueue(b"slot1")
    assert not rb.try_enqueue(b"overflow")
    assert rb.occupancy == 2
    out0 = rb.try_dequeue()
    assert out0 is not None and out0[0] == b"slot0"
    assert rb.try_enqueue(b"slot2")


def test_both_novel_algs_under_200ms_stall() -> None:
    for w in DEFAULT_WORKLOADS:
        a1 = eval_lockfree_pinned_ringbuf(w)
        a2 = eval_pipelined_nvme_s3_drainer(w)
        assert a1.step_stall_ms < 200.0
        assert a2.step_stall_ms < 200.0
        assert a1.ring_overflows == 0
        assert a2.ring_overflows == 0


def test_pipelined_drainer_cuts_total_durability_vs_sequential() -> None:
    for w in DEFAULT_WORKLOADS:
        a1 = eval_lockfree_pinned_ringbuf(w)
        a2 = eval_pipelined_nvme_s3_drainer(w)
        assert a2.total_durability_ms < a1.total_durability_ms


def test_beats_sync_storage_by_15x() -> None:
    for w in DEFAULT_WORKLOADS:
        a2 = eval_pipelined_nvme_s3_drainer(w)
        d1 = eval_sync_storage_checkpoint(w)
        assert d1.step_stall_ms / a2.step_stall_ms >= 15.0


def test_beats_pageable_and_single_slot_dead_ends() -> None:
    for w in DEFAULT_WORKLOADS:
        a2 = eval_pipelined_nvme_s3_drainer(w)
        d2 = eval_pageable_host_async(w)
        d3 = eval_single_slot_backpressure(w)
        assert d2.step_stall_ms / a2.step_stall_ms >= 4.0
        assert d3.step_stall_ms / a2.step_stall_ms >= 6.0
