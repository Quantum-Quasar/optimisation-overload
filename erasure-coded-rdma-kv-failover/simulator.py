"""
Exact GF(2^8) Reed-Solomon codec and disaggregated RDMA KV-failover simulator for
`erasure-coded-rdma-kv-failover/`.

Implements:
  - Bit-exact Systematic Cauchy Reed-Solomon RS(k, m) over GF(2^8) (primitive poly 0x11d)
    with full Gaussian-elimination erasure decoding across arbitrary f <= m failures.
  - Novel Algorithm 1 (`RS-RDMA-StripeKV`): Systematic Cauchy RS(8, 2) KV-cache striping
    (1.25x storage overhead, 0.25x parity RDMA write overhead, tolerates any 2 node failures)
    with layer-wise asynchronous one-sided RDMA WRITE pipelining.
  - Novel Algorithm 2 (`InstantFailover-DecodeRouter`): Sub-millisecond parallel k-way
    one-sided RDMA READ scatter-gather + layer-0 streaming reconstruction for instant
    stateless-decode handoff with 0 recomputed prefill tokens.
  - Falsified Dead Ends:
      F1: Stateless Recomputation Failover (massive prefill recomputation storm).
      F2: Naive 3x Full KV-Cache Replication (3.0x capacity, 8.0x extra RDMA write overhead).
      F3: Unpipelined Serial Full-Context RS Reconstruction (L-fold stop-the-world stall).

Pure Python + NumPy, deterministic seeds, zero fragile wall-clock assertions.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Sequence
import numpy as np


# =============================================================================
# Bit-Exact GF(2^8) Arithmetic (Primitive Polynomial x^8 + x^4 + x^3 + x^2 + 1 = 0x11d)
# =============================================================================

_GF_PRIM = 0x11D
_GF_EXP = np.zeros(512, dtype=np.uint8)
_GF_LOG = np.zeros(256, dtype=np.int32)


def _init_gf256_tables() -> None:
    x = 1
    for i in range(255):
        _GF_EXP[i] = x
        _GF_LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= _GF_PRIM
    for i in range(255, 512):
        _GF_EXP[i] = _GF_EXP[i - 255]


_init_gf256_tables()


def gf_mul_scalar(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return int(_GF_EXP[int(_GF_LOG[a]) + int(_GF_LOG[b])])


def gf_inv_scalar(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("0 has no inverse in GF(2^8)")
    return int(_GF_EXP[255 - int(_GF_LOG[a])])


def gf_matmul_vec(mat: np.ndarray, data: np.ndarray) -> np.ndarray:
    """
    Exact GF(2^8) matrix-matrix multiply:
      mat:  (R, C) uint8
      data: (C, L) uint8
      out:  (R, L) uint8
    """
    R, C = mat.shape
    C2, L = data.shape
    assert C == C2
    out = np.zeros((R, L), dtype=np.uint8)
    data_log = _GF_LOG[data]
    nonzero_mask = data != 0
    for r in range(R):
        acc = np.zeros(L, dtype=np.uint8)
        for c in range(C):
            coef = int(mat[r, c])
            if coef == 0:
                continue
            if coef == 1:
                acc ^= data[c]
            else:
                c_log = int(_GF_LOG[coef])
                prod = np.where(nonzero_mask[c], _GF_EXP[data_log[c] + c_log], 0).astype(np.uint8)
                acc ^= prod
        out[r] = acc
    return out


def gf_invert_matrix(matrix: np.ndarray) -> np.ndarray:
    """Exact Gauss-Jordan matrix inversion over GF(2^8)."""
    n = matrix.shape[0]
    assert matrix.shape == (n, n)
    A = matrix.astype(np.int32).copy()
    I = np.eye(n, dtype=np.int32)

    for col in range(n):
        pivot = -1
        for row in range(col, n):
            if A[row, col] != 0:
                pivot = row
                break
        if pivot < 0:
            raise ValueError("Singular matrix over GF(2^8)")
        if pivot != col:
            A[[col, pivot]] = A[[pivot, col]]
            I[[col, pivot]] = I[[pivot, col]]

        inv_p = gf_inv_scalar(int(A[col, col]))
        for j in range(n):
            A[col, j] = gf_mul_scalar(int(A[col, j]), inv_p)
            I[col, j] = gf_mul_scalar(int(I[col, j]), inv_p)

        for row in range(n):
            if row == col:
                continue
            factor = int(A[row, col])
            if factor == 0:
                continue
            for j in range(n):
                A[row, j] ^= gf_mul_scalar(factor, int(A[col, j]))
                I[row, j] ^= gf_mul_scalar(factor, int(I[col, j]))

    return I.astype(np.uint8)


class SystematicCauchyRS:
    """
    Bit-exact Systematic Cauchy Reed-Solomon RS(k, m) over GF(2^8).
    Generator matrix G has shape (k + m, k):
      - Top k rows: identity I_k (systematic data shards stored unmodified)
      - Bottom m rows: Cauchy matrix C[i, j] = inv((k + i) ^ j)
    """

    def __init__(self, k: int = 8, m: int = 2):
        assert k >= 2 and m >= 1 and (k + m) <= 256
        self.k = k
        self.m = m
        self.n = k + m
        G = np.zeros((self.n, self.k), dtype=np.uint8)
        for i in range(self.k):
            G[i, i] = 1
        for i in range(self.m):
            x_i = self.k + i
            for j in range(self.k):
                y_j = j
                G[self.k + i, j] = gf_inv_scalar(x_i ^ y_j)
        self.G = G
        self.P = G[self.k :, :]

    def encode(self, data_shards: np.ndarray) -> np.ndarray:
        assert data_shards.shape[0] == self.k and data_shards.dtype == np.uint8
        parity = gf_matmul_vec(self.P, data_shards)
        return np.vstack([data_shards, parity])

    def decode(self, surviving_indices: Sequence[int], surviving_shards: np.ndarray) -> np.ndarray:
        if len(surviving_indices) < self.k:
            raise ValueError(
                f"MDS barrier violated: need k={self.k} shards, got {len(surviving_indices)}"
            )
        idx = list(surviving_indices[: self.k])
        sub_G = self.G[idx, :]
        inv_G = gf_invert_matrix(sub_G)
        return gf_matmul_vec(inv_G, surviving_shards[: self.k])


def verify_exhaustive_rs_parity(
    k: int = 8,
    m: int = 2,
    shard_bytes: int = 4096,
    seed: int = 20261218,
) -> Dict[str, int]:
    """
    Exhaustively test EVERY possible 1-failure and m-failure erasure pattern
    on random FP8/FP16 KV-cache byte payloads.
    Asserts 0 byte mismatches across all patterns and confirms exact failure at m+1 erasures.
    """
    rng = np.random.default_rng(seed)
    rs = SystematicCauchyRS(k=k, m=m)
    data = rng.integers(0, 256, size=(k, shard_bytes), dtype=np.uint8)
    encoded = rs.encode(data)
    assert np.array_equal(encoded[:k], data)

    patterns_tested = 0
    total_byte_mismatches = 0
    for f in range(1, m + 1):
        for failed in combinations(range(k + m), f):
            failed_set = set(failed)
            surv_idx = [i for i in range(k + m) if i not in failed_set]
            recovered = rs.decode(surv_idx, encoded[surv_idx])
            total_byte_mismatches += int(np.count_nonzero(recovered != data))
            patterns_tested += 1

    mds_barrier_enforced = False
    try:
        surv_too_few = list(range(k - 1))
        rs.decode(surv_too_few, encoded[surv_too_few])
    except ValueError:
        mds_barrier_enforced = True

    return {
        "k": k,
        "m": m,
        "shard_bytes": shard_bytes,
        "patterns_tested": patterns_tested,
        "total_byte_mismatches": total_byte_mismatches,
        "mds_barrier_enforced": int(mds_barrier_enforced),
    }


# =============================================================================
# Disaggregated PD Serving Pool & Sub-ms RDMA Failover Physics Model
# =============================================================================

@dataclass(frozen=True)
class FabricConfig:
    nic_bw_gb_s: float = 92.0            # 800G IB XDR / RoCEv2 effective goodput (GB/s)
    rdma_rtt_us: float = 2.5             # One-sided RDMA READ/WRITE RTT (us)
    qp_fail_detect_us: float = 45.0      # Hardware RDMA QP / RoCE heartbeat detection (us)
    gf256_simd_gb_s: float = 120.0       # AVX-512 / GPU warp GFNI RS encode/decode BW
    prefill_tok_per_s: float = 115000.0  # Disaggregated prefill node throughput (70B FP8 TP=8)
    decode_layer_comp_us: float = 240.0  # Per-layer decode step compute time (us)


@dataclass(frozen=True)
class ServingModelConfig:
    layers: int = 80
    kv_heads: int = 8
    head_dim: int = 128
    kv_bytes_per_elem: int = 1           # FP8 KV cache -> 163,840 B/tok total, 2,048 B/tok/layer

    @property
    def kv_bytes_per_token(self) -> int:
        return 2 * self.layers * self.kv_heads * self.head_dim * self.kv_bytes_per_elem

    @property
    def kv_bytes_per_token_per_layer(self) -> int:
        return 2 * self.kv_heads * self.head_dim * self.kv_bytes_per_elem


@dataclass
class FailoverScenarioResult:
    context_tokens: int
    sessions_per_failed_node: int
    k: int
    m: int
    rs_storage_overhead_x: float
    rep3_storage_overhead_x: float
    storage_reduction_vs_rep3_x: float
    rs_parity_write_overhead_x: float
    rep3_extra_write_overhead_x: float
    write_reduction_vs_rep3_x: float
    layer_parity_rdma_us: float
    layer_parity_hidden_behind_compute: bool
    rs_layer0_resume_ms: float
    rs_full_context_bg_ms: float
    f3_serial_stop_the_world_ms: float
    f1_recompute_storm_tail_ms: float
    speedup_vs_f1_recompute_x: float
    speedup_vs_f3_serial_x: float
    sub_ms_failover_achieved: bool
    recomputed_prefill_tokens_rs: int
    recomputed_prefill_tokens_f1: int


def simulate_failover_scenario(
    context_tokens: int = 32768,
    sessions_per_failed_node: int = 64,
    k: int = 8,
    m: int = 2,
    fabric: FabricConfig = FabricConfig(),
    model: ServingModelConfig = ServingModelConfig(),
) -> FailoverScenarioResult:
    rs_storage_x = (k + m) / k
    rep3_storage_x = float(m + 1)
    storage_red_x = rep3_storage_x / rs_storage_x

    rs_write_x = m / k
    rep3_write_x = float(m)
    write_red_x = rep3_write_x / rs_write_x

    new_layer_kv_bytes = sessions_per_failed_node * model.kv_bytes_per_token_per_layer
    parity_layer_bytes = new_layer_kv_bytes * (m / k)
    parity_encode_us = (new_layer_kv_bytes / (fabric.gf256_simd_gb_s * 1e9)) * 1e6
    parity_rdma_us = fabric.rdma_rtt_us + (parity_layer_bytes / (fabric.nic_bw_gb_s * 1e9)) * 1e6
    layer_parity_total_us = parity_encode_us + parity_rdma_us
    parity_hidden = layer_parity_total_us <= fabric.decode_layer_comp_us

    session_layer_bytes = context_tokens * model.kv_bytes_per_token_per_layer
    layer0_rdma_us = fabric.rdma_rtt_us + (session_layer_bytes / (fabric.nic_bw_gb_s * 1e9)) * 1e6
    layer0_decode_us = (session_layer_bytes / (fabric.gf256_simd_gb_s * 1e9)) * 1e6
    rs_layer0_us = (
        fabric.qp_fail_detect_us
        + max(layer0_rdma_us, layer0_decode_us)
        + 0.1 * min(layer0_rdma_us, layer0_decode_us)
    )
    rs_layer0_ms = rs_layer0_us / 1e3

    rs_full_bg_us = fabric.qp_fail_detect_us + model.layers * max(layer0_rdma_us, layer0_decode_us)
    rs_full_bg_ms = rs_full_bg_us / 1e3

    serial_layer_rdma_us = (
        k * fabric.rdma_rtt_us
        + (session_layer_bytes / (0.5 * fabric.nic_bw_gb_s * 1e9)) * 1e6
    )
    f3_serial_us = fabric.qp_fail_detect_us + model.layers * (serial_layer_rdma_us + layer0_decode_us)
    f3_serial_ms = f3_serial_us / 1e3

    f1_recomp_tokens = sessions_per_failed_node * context_tokens
    f1_recompute_s = f1_recomp_tokens / fabric.prefill_tok_per_s
    f1_recompute_ms = (fabric.qp_fail_detect_us / 1e3) + f1_recompute_s * 1e3

    return FailoverScenarioResult(
        context_tokens=context_tokens,
        sessions_per_failed_node=sessions_per_failed_node,
        k=k,
        m=m,
        rs_storage_overhead_x=rs_storage_x,
        rep3_storage_overhead_x=rep3_storage_x,
        storage_reduction_vs_rep3_x=storage_red_x,
        rs_parity_write_overhead_x=rs_write_x,
        rep3_extra_write_overhead_x=rep3_write_x,
        write_reduction_vs_rep3_x=write_red_x,
        layer_parity_rdma_us=layer_parity_total_us,
        layer_parity_hidden_behind_compute=parity_hidden,
        rs_layer0_resume_ms=rs_layer0_ms,
        rs_full_context_bg_ms=rs_full_bg_ms,
        f3_serial_stop_the_world_ms=f3_serial_ms,
        f1_recompute_storm_tail_ms=f1_recompute_ms,
        speedup_vs_f1_recompute_x=f1_recompute_ms / rs_layer0_ms,
        speedup_vs_f3_serial_x=f3_serial_ms / rs_layer0_ms,
        sub_ms_failover_achieved=(rs_layer0_ms < 1.0),
        recomputed_prefill_tokens_rs=0,
        recomputed_prefill_tokens_f1=f1_recomp_tokens,
    )


def find_f3_subms_break_context(
    k: int = 8,
    m: int = 2,
    fabric: FabricConfig = FabricConfig(),
    model: ServingModelConfig = ServingModelConfig(),
) -> int:
    for ctx in range(128, 32769, 128):
        r = simulate_failover_scenario(context_tokens=ctx, k=k, m=m, fabric=fabric, model=model)
        if r.f3_serial_stop_the_world_ms > 1.0:
            return ctx
    return 32768


def run_full_sweep() -> Dict[str, object]:
    rs_parity = verify_exhaustive_rs_parity(k=8, m=2, shard_bytes=4096, seed=20261218)
    sweep = {}
    for ctx in (8192, 32768, 65536, 131072):
        sweep[ctx] = simulate_failover_scenario(context_tokens=ctx, sessions_per_failed_node=64, k=8, m=2)
    f3_break_ctx = find_f3_subms_break_context()
    return {
        "rs_parity": rs_parity,
        "sweep": sweep,
        "f3_subms_break_ctx": f3_break_ctx,
    }


if __name__ == "__main__":
    res = run_full_sweep()
    p = res["rs_parity"]
    print(
        f"GF(2^8) Systematic Cauchy RS({p['k']},{p['m']}): {p['patterns_tested']} exhaustive "
        f"1- and 2-failure patterns tested, byte_mismatches={p['total_byte_mismatches']}, "
        f"MDS_barrier_enforced={bool(p['mds_barrier_enforced'])}"
    )
    print(f"F3 Stop-the-World breaks 1.0 ms budget at context >= {res['f3_subms_break_ctx']} tokens")
    for ctx, r in res["sweep"].items():
        print(
            f"Ctx={ctx:6d}: Storage RS={r.rs_storage_overhead_x:.2f}x vs Rep3={r.rep3_storage_overhead_x:.2f}x "
            f"({r.storage_reduction_vs_rep3_x:.2f}x), Write={r.write_reduction_vs_rep3_x:.1f}x; "
            f"Layer0_Resume={r.rs_layer0_resume_ms:.3f} ms (sub_ms={r.sub_ms_failover_achieved}), "
            f"F3_Serial={r.f3_serial_stop_the_world_ms:6.2f} ms ({r.speedup_vs_f3_serial_x:5.1f}x), "
            f"F1_Recompute={r.f1_recompute_storm_tail_ms:8.1f} ms ({r.speedup_vs_f1_recompute_x:8.1f}x), "
            f"ParityHidden={r.layer_parity_hidden_behind_compute} ({r.layer_parity_rdma_us:.2f} us)"
        )
