"""Unit and bit-exact GF(2^8) parity tests for `erasure-coded-rdma-kv-failover/`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    SystematicCauchyRS,
    find_f3_subms_break_context,
    gf_inv_scalar,
    gf_mul_scalar,
    simulate_failover_scenario,
    verify_exhaustive_rs_parity,
)


def test_gf256_field_inverses_exact() -> None:
    for a in range(1, 256):
        inv_a = gf_inv_scalar(a)
        assert gf_mul_scalar(a, inv_a) == 1
    with pytest.raises(ZeroDivisionError):
        gf_inv_scalar(0)


@pytest.mark.parametrize("k,m", [(4, 2), (6, 2), (8, 2), (8, 3)])
def test_systematic_cauchy_rs_exhaustive_recovery(k: int, m: int) -> None:
    res = verify_exhaustive_rs_parity(k=k, m=m, shard_bytes=512, seed=20261218 + k)
    assert res["total_byte_mismatches"] == 0
    assert res["mds_barrier_enforced"] == 1


def test_rs82_fp16_kv_tensor_bit_exact_failover() -> None:
    rng = np.random.default_rng(42)
    # Realistic FP16 KV-cache payload viewed as raw uint8 bytes across k=8 stripes
    kv_fp16 = rng.standard_normal((8, 256)).astype(np.float16)
    raw = kv_fp16.view(np.uint8)
    rs = SystematicCauchyRS(k=8, m=2)
    encoded = rs.encode(raw)
    # Fail two data shards (0 and 5) simultaneously
    surv_idx = [1, 2, 3, 4, 6, 7, 8, 9]
    recovered = rs.decode(surv_idx, encoded[surv_idx])
    assert np.array_equal(recovered, raw)
    assert np.array_equal(recovered.view(np.float16), kv_fp16)


@pytest.mark.parametrize("ctx", [8192, 32768, 65536, 131072])
def test_failover_scenario_dominance(ctx: int) -> None:
    r = simulate_failover_scenario(context_tokens=ctx, sessions_per_failed_node=64, k=8, m=2)
    assert abs(r.storage_reduction_vs_rep3_x - 2.40) < 1e-12
    assert abs(r.write_reduction_vs_rep3_x - 8.00) < 1e-12
    assert r.layer_parity_hidden_behind_compute is True
    assert r.recomputed_prefill_tokens_rs == 0
    assert r.speedup_vs_f1_recompute_x > 18000.0
    assert r.speedup_vs_f3_serial_x > 170.0


def test_subms_and_f3_boundaries() -> None:
    assert find_f3_subms_break_context() == 128
    r32k = simulate_failover_scenario(context_tokens=32768)
    assert r32k.sub_ms_failover_achieved is True
    assert r32k.rs_layer0_resume_ms < 1.0
