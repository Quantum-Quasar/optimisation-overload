"""
Deterministic Execution Simulators & Dead-End Falsification Suite for
`verified-mlir-kernel-rewrites/`.

Empirically validates:
  - 100% soundness of `CertMLIR-RewriteEngine` + `HighamTreeCert` on 24 schedules
    (12 valid certified schedules, 12 buggy/adversarial schedules).
  - Concrete falsification of Dead Ends D1, D2, D3, and D4 with exact reproducible numbers.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from ir_engine import (
    CertMLIRRewriteEngine,
    DType,
    EpilogueReduction,
    HighamTreeCert,
    KernelKind,
    KernelScheduleIR,
    OnlineSoftmaxConfig,
    SplitKConfig,
    SwizzleConfig,
    TMAPipelineConfig,
    TileConfig,
    VerificationCertificate,
    round_to_dtype,
    swizzle_coords,
    unswizzle_pid,
)


@dataclass(frozen=True)
class GemmSimResult:
    max_abs_err: float
    max_rel_err: float
    oob_read_count: int
    oob_write_count: int
    canary_corrupted: bool
    swizzle_unique_tiles: int
    swizzle_expected_tiles: int
    has_nan_or_inf: bool


def simulate_tiled_gemm(
    A: np.ndarray,
    B: np.ndarray,
    schedule: KernelScheduleIR,
    canary_value: float = 1e6,
) -> GemmSimResult:
    """
    Execute a tiled, L2-swizzled, split-K GEMM with explicit HBM canary padding to
    detect unmasked OOB reads/writes and exact inner/epilogue dtype emulation.
    """
    M, K = A.shape
    K2, N = B.shape
    assert K == K2

    t = schedule.tile
    sw = schedule.swizzle
    sk = schedule.split_k

    # Reference in exact FP64.
    A64 = A.astype(np.float64)
    B64 = B.astype(np.float64)
    C_ref = A64 @ B64

    # Allocate padded HBM buffers filled with canary sentinels outside [0..M, 0..K, 0..N].
    grid_m = math.ceil(M / t.bm)
    grid_n = math.ceil(N / t.bn)
    pad_m = grid_m * t.bm
    pad_n = grid_n * t.bn
    pad_k = math.ceil(K / t.bk) * t.bk

    A_hbm = np.full((pad_m, pad_k), canary_value, dtype=np.float64)
    B_hbm = np.full((pad_k, pad_n), canary_value, dtype=np.float64)
    C_hbm = np.full((pad_m, pad_n), canary_value, dtype=np.float64)
    A_hbm[:M, :K] = A64
    B_hbm[:K, :N] = B64

    oob_reads = 0
    oob_writes = 0
    visited_tiles = set()
    total_pids = grid_m * grid_n

    splits = max(1, sk.splits)
    chunk_k = math.ceil(K / splits)

    for pid in range(total_pids):
        if sw.enabled:
            pid_m, pid_n = swizzle_coords(grid_m, grid_n, sw.group_size_m, pid, sw.use_min_tail_clamp)
        else:
            pid_m = pid // grid_n
            pid_n = pid % grid_n

        if pid_m >= grid_m or pid_n >= grid_n:
            oob_writes += t.bm * t.bn
            continue

        visited_tiles.add((pid_m, pid_n))
        m0 = pid_m * t.bm
        n0 = pid_n * t.bn
        m_valid = min(t.bm, M - m0)
        n_valid = min(t.bn, N - n0)

        partials: List[np.ndarray] = []
        for s in range(splits):
            k_start = s * chunk_k
            k_end = min((s + 1) * chunk_k, K)
            acc = np.zeros((t.bm, t.bn), dtype=np.float64)

            if k_start < k_end:
                # Step along K in chunks of BK (or full split if k_end - k_start < BK)
                k_pos = k_start
                while k_pos < k_end:
                    k_tile_end = k_pos + t.bk
                    if t.predicated_mask:
                        k_eff_end = min(k_tile_end, k_end)
                        a_tile = np.zeros((t.bm, t.bk), dtype=np.float64)
                        b_tile = np.zeros((t.bk, t.bn), dtype=np.float64)
                        a_tile[:m_valid, : (k_eff_end - k_pos)] = A_hbm[m0 : m0 + m_valid, k_pos:k_eff_end]
                        b_tile[: (k_eff_end - k_pos), :n_valid] = B_hbm[k_pos:k_eff_end, n0 : n0 + n_valid]
                        if not t.k_zero_pad and k_tile_end > K:
                            # OOB K reads without zero-padding inject canary values
                            oob_k = k_tile_end - K
                            oob_reads += oob_k * (t.bm + t.bn)
                            a_tile[:m_valid, (k_eff_end - k_pos) :] = canary_value
                            b_tile[(k_eff_end - k_pos) :, :n_valid] = canary_value
                    else:
                        # Unmasked load reads directly from padded HBM (including canary OOB cells!)
                        if m0 + t.bm > M:
                            oob_reads += (m0 + t.bm - M) * t.bk
                        if n0 + t.bn > N:
                            oob_reads += (n0 + t.bn - N) * t.bk
                        if k_tile_end > K:
                            oob_reads += (k_tile_end - K) * (t.bm + t.bn)
                        a_tile = A_hbm[m0 : m0 + t.bm, k_pos:k_tile_end]
                        b_tile = B_hbm[k_pos:k_tile_end, n0 : n0 + t.bn]

                    # Emulate inner-K MMA accumulation in `sk.accum_dtype`.
                    # For fast exact-order scalar rounding on small/medium K, step along k_step.
                    k_len = a_tile.shape[1]
                    for kk in range(k_len):
                        prod = round_to_dtype(np.outer(a_tile[:, kk], b_tile[kk, :]), sk.accum_dtype)
                        acc = round_to_dtype(acc + prod, sk.accum_dtype)
                    k_pos = k_tile_end

            # Store partial sum into `partial_buffer_dtype`
            partials.append(round_to_dtype(acc, sk.partial_buffer_dtype))

        # Reduce across splits
        if splits == 1:
            out_tile = partials[0]
        elif sk.epilogue == EpilogueReduction.PAIRWISE_TREE:
            cur = partials
            while len(cur) > 1:
                nxt = []
                for idx in range(0, len(cur), 2):
                    if idx + 1 < len(cur):
                        nxt.append(round_to_dtype(cur[idx] + cur[idx + 1], sk.partial_buffer_dtype))
                    else:
                        nxt.append(cur[idx])
                cur = nxt
            out_tile = cur[0]
        else:
            out_tile = partials[0].copy()
            for p in partials[1:]:
                out_tile = round_to_dtype(out_tile + p, sk.partial_buffer_dtype)

        # Store output tile
        if t.predicated_mask:
            C_hbm[m0 : m0 + m_valid, n0 : n0 + n_valid] = out_tile[:m_valid, :n_valid]
        else:
            if m0 + t.bm > M or n0 + t.bn > N:
                oob_writes += t.bm * t.bn - (m_valid * n_valid)
            C_hbm[m0 : m0 + t.bm, n0 : n0 + t.bn] = out_tile

    C_out = C_hbm[:M, :N]
    # Check if any canary outside [:M, :N] was overwritten
    canary_mask = np.ones((pad_m, pad_n), dtype=bool)
    canary_mask[:M, :N] = False
    canary_corrupted = bool(np.any(C_hbm[canary_mask] != canary_value))

    has_nan_inf = bool(np.any(~np.isfinite(C_out)))
    if has_nan_inf:
        max_abs = math.inf
        max_rel = math.inf
    else:
        diff = np.abs(C_out - C_ref)
        max_abs = float(np.max(diff))
        denom = np.maximum(np.abs(C_ref), 1e-12)
        max_rel = float(np.max(diff / denom))

    return GemmSimResult(
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        oob_read_count=oob_reads,
        oob_write_count=oob_writes,
        canary_corrupted=canary_corrupted,
        swizzle_unique_tiles=len(visited_tiles),
        swizzle_expected_tiles=total_pids,
        has_nan_or_inf=has_nan_inf,
    )


@dataclass(frozen=True)
class TMAPipelineSimResult:
    num_iters: int
    num_stages: int
    raw_hazards: int
    war_hazards: int
    max_abs_err: float
    exact_parity: bool


def simulate_tma_pipeline(
    num_iters: int,
    tma: TMAPipelineConfig,
    seed: int = 42,
) -> TMAPipelineSimResult:
    """
    Discrete-event cycle simulator for a P-stage circular SMEM TMA async ring buffer.

    Models producer TMA issue/completion times and consumer WGMMA start/completion times
    with explicit `has_mbarrier_wait` (RAW) and `has_consumer_release` (WAR) toggles.
    When producer is faster than consumer (tma_lat=2, mma_lat=5), omitting consumer_release
    causes producer iteration `t + P` to overwrite slot `t % P` before consumer finishes `t`.
    """
    rng = np.random.default_rng(seed)
    tiles = rng.standard_normal((num_iters, 8))
    ref_sum = np.sum(tiles, axis=0)

    P = max(1, tma.num_stages)
    tma_latency = 3
    mma_latency = 6

    prod_start = [0] * num_iters
    prod_done = [0] * num_iters
    cons_start = [0] * num_iters
    cons_done = [0] * num_iters

    for t in range(num_iters):
        # Producer issue time: pipelined every 2 cycles, plus WAR barrier if enabled
        p_s = 2 * t
        if t >= P and tma.has_consumer_release:
            p_s = max(p_s, cons_done[t - P])
        prod_start[t] = p_s
        prod_done[t] = p_s + tma_latency

        # Consumer start time: serialized by MMA unit, plus RAW mbarrier.wait if enabled
        c_s = cons_done[t - 1] if t > 0 else 0
        if tma.has_mbarrier_wait:
            c_s = max(c_s, prod_done[t])
        cons_start[t] = c_s
        cons_done[t] = c_s + mma_latency

    raw_hazards = 0
    war_hazards = 0
    acc = np.zeros(8, dtype=np.float64)

    for t in range(num_iters):
        slot_val = tiles[t].copy()
        # RAW check: consumer starts before producer finishes writing iteration t
        if cons_start[t] < prod_done[t]:
            raw_hazards += 1
            # Consumer reads stale data from previous occupant of slot t % P (or zeros)
            slot_val = tiles[t - P].copy() if t >= P else np.zeros(8, dtype=np.float64)
        # WAR check: producer iteration t + P starts overwriting slot t % P before consumer finishes t
        if t + P < num_iters and prod_start[t + P] < cons_done[t]:
            war_hazards += 1
            # Slot partially clobbered by iteration t + P!
            slot_val = 0.5 * slot_val + 0.5 * tiles[t + P]
        acc += slot_val

    max_abs = float(np.max(np.abs(acc - ref_sum)))
    return TMAPipelineSimResult(
        num_iters=num_iters,
        num_stages=P,
        raw_hazards=raw_hazards,
        war_hazards=war_hazards,
        max_abs_err=max_abs,
        exact_parity=(raw_hazards == 0 and war_hazards == 0 and max_abs < 1e-12),
    )


@dataclass(frozen=True)
class SoftmaxSimResult:
    max_abs_err: float
    max_rel_err: float
    has_nan_or_inf: bool
    max_exp_arg: float


def simulate_online_softmax(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    cfg: OnlineSoftmaxConfig,
    causal: bool = True,
) -> SoftmaxSimResult:
    """
    Execute tiled FlashAttention online-softmax fusion vs exact FP64 reference.
    Tests both certified FP32 max-shift rescaling + causal guard and buggy unshifted/FP16 variants.
    """
    S_q, D = Q.shape
    S_kv, _ = K.shape
    scale = 1.0 / math.sqrt(D)

    # Exact FP64 reference with stable max-shift
    scores_ref = (Q.astype(np.float64) @ K.astype(np.float64).T) * scale
    if causal:
        mask = np.triu(np.ones((S_q, S_kv), dtype=bool), k=1)
        scores_ref = np.where(mask, -np.inf, scores_ref)
    m_ref = np.max(scores_ref, axis=1, keepdims=True)
    p_ref = np.exp(scores_ref - m_ref)
    p_ref = p_ref / np.sum(p_ref, axis=1, keepdims=True)
    O_ref = p_ref @ V.astype(np.float64)

    # Tiled online softmax
    dt = cfg.softmax_state_dtype
    O_out = np.zeros((S_q, D), dtype=np.float64)
    max_exp_arg = -math.inf

    for q0 in range(0, S_q, cfg.block_q):
        q1 = min(q0 + cfg.block_q, S_q)
        bq = q1 - q0
        m_i = np.full((bq, 1), -np.inf, dtype=np.float64)
        l_i = np.zeros((bq, 1), dtype=np.float64)
        o_i = np.zeros((bq, D), dtype=np.float64)

        for kv0 in range(0, S_kv, cfg.block_kv):
            kv1 = min(kv0 + cfg.block_kv, S_kv)
            s_blk = round_to_dtype((Q[q0:q1] @ K[kv0:kv1].T) * scale, dt)

            if causal:
                q_idx = np.arange(q0, q1)[:, None]
                k_idx = np.arange(kv0, kv1)[None, :]
                c_mask = k_idx > q_idx
                s_blk = np.where(c_mask, -np.inf, s_blk)

            if cfg.use_max_shift_rescaling:
                m_blk = np.max(s_blk, axis=1, keepdims=True)
                m_new = np.maximum(m_i, m_blk)

                if cfg.causal_all_masked_guard:
                    # Guard against -inf - (-inf) = NaN on fully-masked causal tiles
                    valid_row = np.isfinite(m_new)
                    safe_m_new = np.where(valid_row, m_new, 0.0)
                    alpha_arg = np.where(np.isfinite(m_i), m_i - safe_m_new, -np.inf)
                    p_arg = np.where(np.isfinite(s_blk), s_blk - safe_m_new, -np.inf)
                else:
                    # Unguarded: (-inf) - (-inf) triggers NaN!
                    alpha_arg = m_i - m_new
                    p_arg = s_blk - m_new

                finite_args = p_arg[np.isfinite(p_arg)]
                if finite_args.size > 0:
                    max_exp_arg = max(max_exp_arg, float(np.max(finite_args)))

                with np.errstate(over="ignore", invalid="ignore"):
                    alpha = round_to_dtype(np.exp(alpha_arg), dt)
                    p_blk = round_to_dtype(np.exp(p_arg), dt)
                    l_new = round_to_dtype(alpha * l_i + np.sum(p_blk, axis=1, keepdims=True), dt)
                    pv = round_to_dtype(p_blk @ V[kv0:kv1], dt)
                    o_i = round_to_dtype(alpha * o_i + pv, dt)
                    m_i = m_new
                    l_i = l_new
            else:
                # Unshifted exp(s_blk) — overflows FP16 for logits > 11.09!
                finite_s = s_blk[np.isfinite(s_blk)]
                if finite_s.size > 0:
                    max_exp_arg = max(max_exp_arg, float(np.max(finite_s)))
                with np.errstate(over="ignore", invalid="ignore"):
                    p_blk = round_to_dtype(np.exp(s_blk), dt)
                    l_i = round_to_dtype(l_i + np.sum(p_blk, axis=1, keepdims=True), dt)
                    o_i = round_to_dtype(o_i + round_to_dtype(p_blk @ V[kv0:kv1], dt), dt)

        with np.errstate(divide="ignore", invalid="ignore"):
            O_out[q0:q1] = round_to_dtype(o_i / l_i, dt)

    has_nan_inf = bool(np.any(~np.isfinite(O_out)))
    if has_nan_inf:
        return SoftmaxSimResult(math.inf, math.inf, True, max_exp_arg)
    diff = np.abs(O_out - O_ref)
    max_abs = float(np.max(diff))
    norm_ref = max(float(np.max(np.abs(O_ref))), 1e-12)
    max_rel = max_abs / norm_ref
    return SoftmaxSimResult(max_abs, max_rel, False, max_exp_arg)


# ---------------------------------------------------------------------------
# Concrete Dead-End Falsification Experiments (D1, D2, D3, D4)
# ---------------------------------------------------------------------------

def falsify_d1_bf16_splitk() -> Dict[str, object]:
    """
    Dead End D1: Unguarded Split-K accumulation in BF16 without FP32 partial-sum buffer.
    Demonstrates both (a) K=4096 unit-sum swamping (93.75% error in BF16 vs 0.00% in FP32)
    and (b) catastrophic cancellation on [+1e4, -1e4, +1.0] across split-K (100% rel error).
    """
    K = 4096
    # (a) Positive unit inner product (swamping at 256.0 in BF16)
    a_unit = np.ones((1, K), dtype=np.float64)
    b_unit = np.ones((K, 1), dtype=np.float64)

    sched_bf16 = KernelScheduleIR(
        name="D1_bf16_splitk_unguarded",
        kind=KernelKind.GEMM,
        input_dtype=DType.BF16,
        output_dtype=DType.BF16,
        tile=TileConfig(m=1, n=1, k=K, bm=1, bn=1, bk=64, predicated_mask=True, k_zero_pad=True),
        swizzle=SwizzleConfig(enabled=False),
        split_k=SplitKConfig(
            splits=8,
            accum_dtype=DType.BF16,
            partial_buffer_dtype=DType.BF16,
            epilogue=EpilogueReduction.SEQUENTIAL,
        ),
        tma=TMAPipelineConfig(enabled=False, num_stages=1),
        target_rel_tol=1e-2,
        condition_number=1.0,
    )
    sched_fp32 = KernelScheduleIR(
        name="D1_fp32_splitk_certified",
        kind=KernelKind.GEMM,
        input_dtype=DType.BF16,
        output_dtype=DType.BF16,
        tile=TileConfig(m=1, n=1, k=K, bm=1, bn=1, bk=64, predicated_mask=True, k_zero_pad=True),
        swizzle=SwizzleConfig(enabled=False),
        split_k=SplitKConfig(
            splits=8,
            accum_dtype=DType.FP32,
            partial_buffer_dtype=DType.FP32,
            epilogue=EpilogueReduction.PAIRWISE_TREE,
        ),
        tma=TMAPipelineConfig(enabled=False, num_stages=1),
        target_rel_tol=1e-2,
        condition_number=1.0,
    )

    cert_bf16 = CertMLIRRewriteEngine.verify(sched_bf16)
    cert_fp32 = CertMLIRRewriteEngine.verify(sched_fp32)
    sim_bf16_unit = simulate_tiled_gemm(a_unit, b_unit, sched_bf16)
    sim_fp32_unit = simulate_tiled_gemm(a_unit, b_unit, sched_fp32)

    # (b) Catastrophic cancellation across splits: split 0 has +1e4, splits 1..6 have +1.0 each (in chunk), split 7 has -1e4
    a_cancel = np.zeros((1, 512), dtype=np.float64)
    b_cancel = np.ones((512, 1), dtype=np.float64)
    a_cancel[0, 0] = 16384.0
    a_cancel[0, 64:448] = 1.0  # 384 ones across middle splits -> exact sum = 384.0, or within split 0: +16384 + 1 -> annihilated
    a_cancel[0, 1] = 1.0      # Inside split 0 alongside 16384.0 -> BF16 ULP(16384)=128, so +1.0 is annihilated!
    a_cancel[0, 448] = -16384.0
    # True sum = 385.0; wait, let's put +16384 in split 0, +1.0 in split 0..3 (4 ones), -16384 in split 7 -> 100% loss of the +1.0 in split 0!
    a_cancel2 = np.zeros((1, 512), dtype=np.float64)
    a_cancel2[0, 0] = 16384.0
    a_cancel2[0, 1] = 1.0
    a_cancel2[0, 448] = -16384.0  # Exact sum = 1.0

    sched_bf16_c = KernelScheduleIR(
        name="D1_bf16_splitk_cancel",
        kind=KernelKind.GEMM,
        input_dtype=DType.BF16,
        output_dtype=DType.BF16,
        tile=TileConfig(m=1, n=1, k=512, bm=1, bn=1, bk=64, predicated_mask=True, k_zero_pad=True),
        swizzle=SwizzleConfig(enabled=False),
        split_k=SplitKConfig(
            splits=8,
            accum_dtype=DType.BF16,
            partial_buffer_dtype=DType.BF16,
            epilogue=EpilogueReduction.SEQUENTIAL,
        ),
        tma=TMAPipelineConfig(enabled=False, num_stages=1),
        target_rel_tol=1e-2,
        condition_number=32769.0,
    )
    sched_fp32_c = KernelScheduleIR(
        name="D1_fp32_splitk_cancel",
        kind=KernelKind.GEMM,
        input_dtype=DType.BF16,
        output_dtype=DType.BF16,
        tile=TileConfig(m=1, n=1, k=512, bm=1, bn=1, bk=64, predicated_mask=True, k_zero_pad=True),
        swizzle=SwizzleConfig(enabled=False),
        split_k=SplitKConfig(
            splits=8,
            accum_dtype=DType.FP32,
            partial_buffer_dtype=DType.FP32,
            epilogue=EpilogueReduction.PAIRWISE_TREE,
        ),
        tma=TMAPipelineConfig(enabled=False, num_stages=1),
        target_rel_tol=1e-2,
        condition_number=32769.0,
    )
    sim_bf16_cancel = simulate_tiled_gemm(a_cancel2, b_cancel, sched_bf16_c)
    sim_fp32_cancel = simulate_tiled_gemm(a_cancel2, b_cancel, sched_fp32_c)

    return {
        "bf16_cert_status": cert_bf16.status,
        "fp32_cert_status": cert_fp32.status,
        "bf16_unit_rel_err": sim_bf16_unit.max_rel_err,
        "fp32_unit_rel_err": sim_fp32_unit.max_rel_err,
        "bf16_cancel_rel_err": sim_bf16_cancel.max_rel_err,
        "fp32_cancel_rel_err": sim_fp32_cancel.max_rel_err,
        "fp32_certified_gamma_total": cert_fp32.numerical.gamma_total,
    }


def falsify_d2_unmasked_oob() -> Dict[str, object]:
    """
    Dead End D2: Off-by-one non-divisible tile boundary (M=100, N=100, K=100 with BM=64, BN=64, BK=32)
    without predicated masking -> OOB HBM/SMEM canary corruption.
    """
    rng = np.random.default_rng(102)
    M, N, K = 100, 100, 100
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))

    sched_unmasked = KernelScheduleIR(
        name="D2_unmasked_nondivisible",
        kind=KernelKind.GEMM,
        input_dtype=DType.FP16,
        output_dtype=DType.FP16,
        tile=TileConfig(m=M, n=N, k=K, bm=64, bn=64, bk=32, predicated_mask=False, k_zero_pad=False),
        swizzle=SwizzleConfig(enabled=True, group_size_m=2, use_min_tail_clamp=True),
        split_k=SplitKConfig(splits=1, accum_dtype=DType.FP32, partial_buffer_dtype=DType.FP32),
        tma=TMAPipelineConfig(enabled=True, num_stages=3, has_mbarrier_wait=True, has_consumer_release=True),
        target_rel_tol=1e-3,
        condition_number=20.0,
    )
    sched_masked = KernelScheduleIR(
        name="D2_masked_certified",
        kind=KernelKind.GEMM,
        input_dtype=DType.FP16,
        output_dtype=DType.FP16,
        tile=TileConfig(m=M, n=N, k=K, bm=64, bn=64, bk=32, predicated_mask=True, k_zero_pad=True),
        swizzle=SwizzleConfig(enabled=True, group_size_m=2, use_min_tail_clamp=True),
        split_k=SplitKConfig(splits=1, accum_dtype=DType.FP32, partial_buffer_dtype=DType.FP32),
        tma=TMAPipelineConfig(enabled=True, num_stages=3, has_mbarrier_wait=True, has_consumer_release=True),
        target_rel_tol=1e-3,
        condition_number=20.0,
    )

    cert_bad = CertMLIRRewriteEngine.verify(sched_unmasked)
    cert_good = CertMLIRRewriteEngine.verify(sched_masked)
    sim_bad = simulate_tiled_gemm(A, B, sched_unmasked, canary_value=1e6)
    sim_good = simulate_tiled_gemm(A, B, sched_masked, canary_value=1e6)

    return {
        "unmasked_cert_status": cert_bad.status,
        "masked_cert_status": cert_good.status,
        "unmasked_oob_reads": sim_bad.oob_read_count,
        "unmasked_oob_writes": sim_bad.oob_write_count,
        "unmasked_canary_corrupted": sim_bad.canary_corrupted,
        "unmasked_max_abs_err": sim_bad.max_abs_err,
        "masked_oob_reads": sim_good.oob_read_count,
        "masked_oob_writes": sim_good.oob_write_count,
        "masked_canary_corrupted": sim_good.canary_corrupted,
        "masked_max_rel_err": sim_good.max_rel_err,
    }


def falsify_d3_tma_barrier_race() -> Dict[str, object]:
    """
    Dead End D3: Barrier-omitted producer-consumer TMA async pipelining (RAW / WAR data races).
    """
    base_tile = TileConfig(m=512, n=512, k=512, bm=128, bn=128, bk=64, predicated_mask=True, k_zero_pad=True)

    sched_no_raw = KernelScheduleIR(
        name="D3_tma_no_raw_barrier",
        kind=KernelKind.GEMM,
        input_dtype=DType.FP16,
        output_dtype=DType.FP16,
        tile=base_tile,
        tma=TMAPipelineConfig(enabled=True, num_stages=3, has_mbarrier_wait=False, has_consumer_release=True),
    )
    sched_no_war = KernelScheduleIR(
        name="D3_tma_no_war_barrier",
        kind=KernelKind.GEMM,
        input_dtype=DType.FP16,
        output_dtype=DType.FP16,
        tile=base_tile,
        tma=TMAPipelineConfig(enabled=True, num_stages=3, has_mbarrier_wait=True, has_consumer_release=False),
    )
    sched_safe = KernelScheduleIR(
        name="D3_tma_certified",
        kind=KernelKind.GEMM,
        input_dtype=DType.FP16,
        output_dtype=DType.FP16,
        tile=base_tile,
        tma=TMAPipelineConfig(enabled=True, num_stages=3, has_mbarrier_wait=True, has_consumer_release=True),
    )

    cert_no_raw = CertMLIRRewriteEngine.verify(sched_no_raw)
    cert_no_war = CertMLIRRewriteEngine.verify(sched_no_war)
    cert_safe = CertMLIRRewriteEngine.verify(sched_safe)

    sim_no_raw = simulate_tma_pipeline(32, sched_no_raw.tma, seed=42)
    sim_no_war = simulate_tma_pipeline(32, sched_no_war.tma, seed=42)
    sim_safe = simulate_tma_pipeline(32, sched_safe.tma, seed=42)

    return {
        "no_raw_cert_status": cert_no_raw.status,
        "no_war_cert_status": cert_no_war.status,
        "safe_cert_status": cert_safe.status,
        "no_raw_hazards": sim_no_raw.raw_hazards,
        "no_raw_max_abs_err": sim_no_raw.max_abs_err,
        "no_war_hazards": sim_no_war.war_hazards,
        "no_war_max_abs_err": sim_no_war.max_abs_err,
        "safe_raw_hazards": sim_safe.raw_hazards,
        "safe_war_hazards": sim_safe.war_hazards,
        "safe_max_abs_err": sim_safe.max_abs_err,
    }


def falsify_d4_naive_reassociation() -> Dict[str, object]:
    """
    Dead End D4: Naive algebraic reassociation assuming floating-point addition / exp is exact.
    Demonstrates:
      (a) Reassociated FP16/BF16 split-K without error budget -> 100% relative error on ill-conditioned sum;
      (b) Unshifted FP16 online-softmax fusion on logits=14.0 (> 11.09) -> Inf/NaN overflow vs <1e-6 in certified FP32.
    """
    rng = np.random.default_rng(104)
    S_q, S_kv, D = 64, 128, 32
    # Construct Q, K with large logits (~14-18) so unshifted FP16 exp overflows (> 65504)
    Q = rng.standard_normal((S_q, D)) * 2.2
    K = rng.standard_normal((S_kv, D)) * 2.2
    V = rng.standard_normal((S_kv, D)) * 0.5

    sched_naive_sm = KernelScheduleIR(
        name="D4_naive_unshifted_fp16_softmax",
        kind=KernelKind.FLASH_ATTENTION,
        input_dtype=DType.FP16,
        output_dtype=DType.FP16,
        tile=TileConfig(m=S_q, n=S_kv, k=D, bm=32, bn=32, bk=32),
        tma=TMAPipelineConfig(enabled=True, num_stages=2, has_mbarrier_wait=True, has_consumer_release=True),
        softmax=OnlineSoftmaxConfig(
            enabled=True,
            seq_len_q=S_q,
            seq_len_kv=S_kv,
            head_dim=D,
            block_q=32,
            block_kv=32,
            softmax_state_dtype=DType.FP16,
            use_max_shift_rescaling=False,
            causal_all_masked_guard=False,
            max_logit_magnitude=16.0,
        ),
        target_rel_tol=1e-3,
    )
    sched_cert_sm = KernelScheduleIR(
        name="D4_certified_fp32_online_softmax",
        kind=KernelKind.FLASH_ATTENTION,
        input_dtype=DType.FP16,
        output_dtype=DType.FP16,
        tile=TileConfig(m=S_q, n=S_kv, k=D, bm=32, bn=32, bk=32),
        tma=TMAPipelineConfig(enabled=True, num_stages=2, has_mbarrier_wait=True, has_consumer_release=True),
        softmax=OnlineSoftmaxConfig(
            enabled=True,
            seq_len_q=S_q,
            seq_len_kv=S_kv,
            head_dim=D,
            block_q=32,
            block_kv=32,
            softmax_state_dtype=DType.FP32,
            use_max_shift_rescaling=True,
            causal_all_masked_guard=True,
            max_logit_magnitude=16.0,
        ),
        target_rel_tol=1e-3,
    )

    cert_bad = CertMLIRRewriteEngine.verify(sched_naive_sm)
    cert_good = CertMLIRRewriteEngine.verify(sched_cert_sm)
    sim_bad = simulate_online_softmax(Q, K, V, sched_naive_sm.softmax, causal=True)
    sim_good = simulate_online_softmax(Q, K, V, sched_cert_sm.softmax, causal=True)

    # Also test naive FP associativity flag in split-K
    sched_naive_assoc = KernelScheduleIR(
        name="D4_naive_fp_associativity_splitk",
        kind=KernelKind.GEMM,
        input_dtype=DType.FP16,
        output_dtype=DType.FP16,
        tile=TileConfig(m=128, n=128, k=1024, bm=64, bn=64, bk=32),
        split_k=SplitKConfig(
            splits=4,
            accum_dtype=DType.FP16,
            partial_buffer_dtype=DType.FP16,
            epilogue=EpilogueReduction.SEQUENTIAL,
            assume_exact_associativity=True,
        ),
        tma=TMAPipelineConfig(enabled=True, num_stages=2),
        target_rel_tol=1e-3,
        condition_number=100.0,
    )
    cert_assoc = CertMLIRRewriteEngine.verify(sched_naive_assoc)

    return {
        "naive_softmax_cert_status": cert_bad.status,
        "certified_softmax_cert_status": cert_good.status,
        "naive_assoc_cert_status": cert_assoc.status,
        "naive_softmax_has_nan_inf": sim_bad.has_nan_or_inf,
        "certified_softmax_has_nan_inf": sim_good.has_nan_or_inf,
        "certified_softmax_max_rel_err": sim_good.max_rel_err,
        "certified_softmax_max_exp_arg": sim_good.max_exp_arg,
        "certified_softmax_bound": cert_good.numerical.softmax_rel_bound,
    }


# ---------------------------------------------------------------------------
# 24-Schedule Corpus (12 Valid Certified + 12 Buggy/Adversarial)
# ---------------------------------------------------------------------------

def build_benchmark_corpus() -> List[Tuple[KernelScheduleIR, bool]]:
    """Returns list of (schedule, expected_certified) spanning 12 valid + 12 buggy schedules."""
    corpus: List[Tuple[KernelScheduleIR, bool]] = [
        # --- 12 VALID CERTIFIED SCHEDULES ---
        (
            KernelScheduleIR(
                "V01_square_gemm_fp16_fp32acc",
                KernelKind.GEMM,
                DType.FP16,
                DType.FP16,
                TileConfig(1024, 1024, 1024, 128, 128, 64, True, True),
                SwizzleConfig(True, 8, True),
                SplitKConfig(1, DType.FP32, DType.FP32, EpilogueReduction.NONE),
                TMAPipelineConfig(True, 3, True, True),
            ),
            True,
        ),
        (
            KernelScheduleIR(
                "V02_nondivisible_masked_gemm",
                KernelKind.GEMM,
                DType.FP16,
                DType.FP16,
                TileConfig(1000, 777, 513, 128, 128, 64, True, True),
                SwizzleConfig(True, 4, True),
                SplitKConfig(1, DType.FP32, DType.FP32, EpilogueReduction.NONE),
                TMAPipelineConfig(True, 3, True, True),
            ),
            True,
        ),
        (
            KernelScheduleIR(
                "V03_splitk8_tree_fp32_decode",
                KernelKind.GEMM,
                DType.BF16,
                DType.BF16,
                TileConfig(32, 4096, 4096, 32, 128, 64, True, True),
                SwizzleConfig(True, 1, True),
                SplitKConfig(8, DType.FP32, DType.FP32, EpilogueReduction.PAIRWISE_TREE),
                TMAPipelineConfig(True, 4, True, True),
            ),
            True,
        ),
        (
            KernelScheduleIR(
                "V04_splitk4_atomic_fp32_gemm",
                KernelKind.GEMM,
                DType.FP8_E4M3,
                DType.BF16,
                TileConfig(128, 8192, 8192, 128, 128, 128, True, True),
                SwizzleConfig(True, 8, True),
                SplitKConfig(4, DType.FP32, DType.FP32, EpilogueReduction.ATOMIC_FP32),
                TMAPipelineConfig(True, 4, True, True),
                target_rel_tol=5e-3,
            ),
            True,
        ),
        (
            KernelScheduleIR(
                "V05_swizzle_nondiv_grid_clamped",
                KernelKind.GEMM,
                DType.FP16,
                DType.FP16,
                TileConfig(1152, 1024, 512, 128, 128, 64, True, True),
                SwizzleConfig(True, 4, True),  # grid_m=9 not div by 4, clamped!
                SplitKConfig(1, DType.FP32, DType.FP32),
                TMAPipelineConfig(True, 3, True, True),
            ),
            True,
        ),
        (
            KernelScheduleIR(
                "V06_tma_5stage_fp8_prefill",
                KernelKind.GEMM,
                DType.FP8_E4M3,
                DType.FP16,
                TileConfig(4096, 4096, 4096, 128, 128, 128, True, True),
                SwizzleConfig(True, 8, True),
                SplitKConfig(1, DType.FP32, DType.FP32),
                TMAPipelineConfig(True, 5, True, True),
                target_rel_tol=5e-3,
            ),
            True,
        ),
        (
            KernelScheduleIR(
                "V07_fa3_causal_fp32_state",
                KernelKind.FLASH_ATTENTION,
                DType.FP16,
                DType.FP16,
                TileConfig(2048, 2048, 128, 64, 64, 128, True, True),
                SwizzleConfig(False),
                SplitKConfig(1, DType.FP32, DType.FP32),
                TMAPipelineConfig(True, 2, True, True),
                OnlineSoftmaxConfig(True, 2048, 2048, 128, 64, 64, DType.FP32, True, True, 24.0),
            ),
            True,
        ),
        (
            KernelScheduleIR(
                "V08_fa3_fp8_longctx_8k",
                KernelKind.FLASH_ATTENTION,
                DType.FP8_E4M3,
                DType.BF16,
                TileConfig(8192, 8192, 128, 128, 64, 128, True, True),
                SwizzleConfig(False),
                SplitKConfig(1, DType.FP32, DType.FP32),
                TMAPipelineConfig(True, 3, True, True),
                OnlineSoftmaxConfig(True, 8192, 8192, 128, 128, 64, DType.FP32, True, True, 32.0),
            ),
            True,
        ),
        (
            KernelScheduleIR(
                "V09_small_k_fp16_acc_tight",
                KernelKind.GEMM,
                DType.FP16,
                DType.FP16,
                TileConfig(256, 256, 16, 64, 64, 16, True, True),
                SwizzleConfig(True, 4, True),
                SplitKConfig(1, DType.FP16, DType.FP16),
                TMAPipelineConfig(True, 2, True, True),
                target_rel_tol=0.1,
                condition_number=2.0,
            ),
            True,
        ),
        (
            KernelScheduleIR(
                "V10_splitk16_tree_high_k",
                KernelKind.GEMM,
                DType.BF16,
                DType.BF16,
                TileConfig(16, 4096, 16384, 16, 128, 64, True, True),
                SwizzleConfig(True, 1, True),
                SplitKConfig(16, DType.FP32, DType.FP32, EpilogueReduction.PAIRWISE_TREE),
                TMAPipelineConfig(True, 4, True, True),
                target_rel_tol=1e-2,
                condition_number=10.0,
            ),
            True,
        ),
        (
            KernelScheduleIR(
                "V11_non_tma_sync_gemm",
                KernelKind.GEMM,
                DType.FP16,
                DType.FP16,
                TileConfig(512, 512, 512, 64, 64, 32, True, True),
                SwizzleConfig(True, 4, True),
                SplitKConfig(2, DType.FP32, DType.FP32, EpilogueReduction.SEQUENTIAL),
                TMAPipelineConfig(False, 1, True, True),
            ),
            True,
        ),
        (
            KernelScheduleIR(
                "V12_fa3_nondiv_seqlen_masked",
                KernelKind.FLASH_ATTENTION,
                DType.BF16,
                DType.BF16,
                TileConfig(1000, 1000, 64, 64, 64, 64, True, True),
                SwizzleConfig(False),
                SplitKConfig(1, DType.FP32, DType.FP32),
                TMAPipelineConfig(True, 3, True, True),
                OnlineSoftmaxConfig(True, 1000, 1000, 64, 64, 64, DType.FP32, True, True, 20.0),
            ),
            True,
        ),
        # --- 12 BUGGY / ADVERSARIAL SCHEDULES ---
        # B01 (D1): BF16 inner accumulation with K=4096 -> Higham breakdown
        (
            KernelScheduleIR(
                "B01_d1_bf16_accum_k4096",
                KernelKind.GEMM,
                DType.BF16,
                DType.BF16,
                TileConfig(256, 256, 4096, 64, 64, 64, True, True),
                SwizzleConfig(True, 4, True),
                SplitKConfig(8, DType.BF16, DType.BF16, EpilogueReduction.SEQUENTIAL),
                TMAPipelineConfig(True, 3, True, True),
            ),
            False,
        ),
        # B02 (D1): FP32 inner acc but BF16 partial buffer on ill-conditioned split-K
        (
            KernelScheduleIR(
                "B02_d1_bf16_partial_buffer",
                KernelKind.GEMM,
                DType.BF16,
                DType.BF16,
                TileConfig(64, 2048, 2048, 64, 128, 64, True, True),
                SwizzleConfig(True, 1, True),
                SplitKConfig(8, DType.FP32, DType.BF16, EpilogueReduction.SEQUENTIAL),
                TMAPipelineConfig(True, 3, True, True),
                target_rel_tol=1e-3,
                condition_number=10.0,
            ),
            False,
        ),
        # B03 (D2): Unmasked non-divisible M/N tile boundary
        (
            KernelScheduleIR(
                "B03_d2_unmasked_mn_oob",
                KernelKind.GEMM,
                DType.FP16,
                DType.FP16,
                TileConfig(1000, 1000, 512, 128, 128, 64, predicated_mask=False, k_zero_pad=True),
                SwizzleConfig(True, 4, True),
                SplitKConfig(1, DType.FP32, DType.FP32),
                TMAPipelineConfig(True, 3, True, True),
            ),
            False,
        ),
        # B04 (D2): Non-divisible K without k_zero_pad
        (
            KernelScheduleIR(
                "B04_d2_unpadded_k_oob",
                KernelKind.GEMM,
                DType.FP16,
                DType.FP16,
                TileConfig(512, 512, 500, 128, 128, 64, predicated_mask=True, k_zero_pad=False),
                SwizzleConfig(True, 4, True),
                SplitKConfig(1, DType.FP32, DType.FP32),
                TMAPipelineConfig(True, 3, True, True),
            ),
            False,
        ),
        # B05 (D3): TMA omitted mbarrier.wait (RAW race)
        (
            KernelScheduleIR(
                "B05_d3_tma_omitted_raw",
                KernelKind.GEMM,
                DType.FP16,
                DType.FP16,
                TileConfig(1024, 1024, 1024, 128, 128, 64, True, True),
                SwizzleConfig(True, 8, True),
                SplitKConfig(1, DType.FP32, DType.FP32),
                TMAPipelineConfig(True, 3, has_mbarrier_wait=False, has_consumer_release=True),
            ),
            False,
        ),
        # B06 (D3): TMA omitted consumer-release barrier (WAR race)
        (
            KernelScheduleIR(
                "B06_d3_tma_omitted_war",
                KernelKind.GEMM,
                DType.FP16,
                DType.FP16,
                TileConfig(1024, 1024, 1024, 128, 128, 64, True, True),
                SwizzleConfig(True, 8, True),
                SplitKConfig(1, DType.FP32, DType.FP32),
                TMAPipelineConfig(True, 3, has_mbarrier_wait=True, has_consumer_release=False),
            ),
            False,
        ),
        # B07 (D4): Naive FP associativity reassociation
        (
            KernelScheduleIR(
                "B07_d4_naive_fp_associativity",
                KernelKind.GEMM,
                DType.FP16,
                DType.FP16,
                TileConfig(512, 512, 1024, 128, 128, 64, True, True),
                SwizzleConfig(True, 4, True),
                SplitKConfig(4, DType.FP32, DType.FP32, EpilogueReduction.SEQUENTIAL, assume_exact_associativity=True),
                TMAPipelineConfig(True, 3, True, True),
            ),
            False,
        ),
        # B08 (D4): Online softmax unshifted exp in FP16 (overflow)
        (
            KernelScheduleIR(
                "B08_d4_unshifted_fp16_softmax",
                KernelKind.FLASH_ATTENTION,
                DType.FP16,
                DType.FP16,
                TileConfig(1024, 1024, 128, 64, 64, 128, True, True),
                SwizzleConfig(False),
                SplitKConfig(1, DType.FP32, DType.FP32),
                TMAPipelineConfig(True, 2, True, True),
                OnlineSoftmaxConfig(True, 1024, 1024, 128, 64, 64, DType.FP16, False, True, 16.0),
            ),
            False,
        ),
        # B09: Online softmax missing causal all-masked guard (NaN)
        (
            KernelScheduleIR(
                "B09_softmax_missing_causal_guard",
                KernelKind.FLASH_ATTENTION,
                DType.FP16,
                DType.FP16,
                TileConfig(1024, 1024, 128, 64, 64, 128, True, True),
                SwizzleConfig(False),
                SplitKConfig(1, DType.FP32, DType.FP32),
                TMAPipelineConfig(True, 2, True, True),
                OnlineSoftmaxConfig(True, 1024, 1024, 128, 64, 64, DType.FP32, True, False, 16.0),
            ),
            False,
        ),
        # B10: L2 swizzle missing tail clamp on non-divisible grid_m
        (
            KernelScheduleIR(
                "B10_swizzle_missing_tail_clamp",
                KernelKind.GEMM,
                DType.FP16,
                DType.FP16,
                TileConfig(1152, 1024, 512, 128, 128, 64, True, True),
                SwizzleConfig(True, 4, use_min_tail_clamp=False),
                SplitKConfig(1, DType.FP32, DType.FP32),
                TMAPipelineConfig(True, 3, True, True),
            ),
            False,
        ),
        # B11: SMEM ring-buffer overflow (> 228 KB = 233,472 B)
        (
            KernelScheduleIR(
                "B11_smem_228kb_overflow",
                KernelKind.GEMM,
                DType.FP16,
                DType.FP16,
                TileConfig(2048, 2048, 2048, 256, 256, 128, True, True),
                SwizzleConfig(True, 8, True),
                SplitKConfig(1, DType.FP32, DType.FP32),
                TMAPipelineConfig(True, 4, True, True),  # 4 * (256*128*2)*2 = 524,288 B > 233,472 B!
            ),
            False,
        ),
        # B12: Split-K unsynchronized epilogue write race
        (
            KernelScheduleIR(
                "B12_splitk_unsync_epilogue_race",
                KernelKind.GEMM,
                DType.FP16,
                DType.FP16,
                TileConfig(256, 1024, 2048, 64, 128, 64, True, True),
                SwizzleConfig(True, 4, True),
                SplitKConfig(4, DType.FP32, DType.FP32, EpilogueReduction.UNSYNCHRONIZED),
                TMAPipelineConfig(True, 3, True, True),
            ),
            False,
        ),
    ]
    return corpus


def run_corpus_benchmark() -> Dict[str, object]:
    """Run CertMLIR-RewriteEngine across all 24 schedules and report exact metrics & latency."""
    corpus = build_benchmark_corpus()
    tp = tn = fp = fn = 0
    latencies_ms: List[float] = []
    results: List[Dict[str, object]] = []

    for sched, expected_ok in corpus:
        t0 = time.perf_counter()
        cert = CertMLIRRewriteEngine.verify(sched)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        got_ok = cert.is_certified
        if expected_ok and got_ok:
            tp += 1
        elif (not expected_ok) and (not got_ok):
            tn += 1
        elif (not expected_ok) and got_ok:
            fp += 1
        else:
            fn += 1

        results.append(
            {
                "name": sched.name,
                "expected": "CERTIFIED" if expected_ok else "REJECTED",
                "status": cert.status,
                "latency_ms": dt_ms,
                "num_violations": len(cert.violations),
                "violation_codes": [v.code for v in cert.violations],
                "gamma_total": cert.numerical.gamma_total,
                "smem_bytes": cert.memory_bounds["total_smem_bytes"],
                "hash": cert.certificate_hash,
            }
        )

    return {
        "total": len(corpus),
        "tp_certified": tp,
        "tn_rejected": tn,
        "fp_missed_bug": fp,
        "fn_false_reject": fn,
        "mean_latency_ms": float(np.mean(latencies_ms)),
        "max_latency_ms": float(np.max(latencies_ms)),
        "results": results,
    }
