"""
Distributed FP8/BF16 Muon Optimizer Simulator & Exact Spectral-Norm Analysis
Lab: muon-newton-schulz-fp8-comm/

Implements:
  - Exact BF16 (RTN & Stochastic Rounding) and FP8-E4M3 (blockwise UE8M0, block=16) quantizers
  - Strong Baselines:
      * FP32-Master-AdamW (14 B/param state)
      * Full-Rank-BF16-NS5-Muon (FP32 master, 10 B/param state)
  - Novel Algorithm 1: Subspace-NS-FP8-SR
      * Master-weight-free BF16 weights with Stochastic Rounding (SR)
      * Blockwise FP8-E4M3 momentum (1.0625 B/param; total 3.0625 B/param = 4.57x vs AdamW)
      * Low-rank randomized polar subspace Newton-Schulz (NS5) with 3-step r x r spectral
        normalization, blockwise FP8-E4M3 GEMM inputs, and BF16/FP32 accumulation
  - Novel Algorithm 2: ZeRO2-Muon-Overlap
      * Layer-pipelined FP8 Reduce-Scatter + overlapped low-rank NS5 + low-rank factor All-Gather
  - Dead-End Baselines (Falsified):
      * Dead End D1: Naive-BF16-RTN-Muon (master-free BF16 with deterministic RTN -> update vanishing)
      * Dead End D2: Pure-FP8-Accum-NS5 (FP8 inputs AND FP8 intermediate accumulators -> spectral collapse)
      * Dead End D3: Distributed-Full-NS5-Per-Iter-AllReduce (5x All-Reduce/step -> comm-bound stall)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


# Standard quintic Newton-Schulz coefficients (Jordan et al., 2024)
NS5_A = 3.4445
NS5_B = -4.7750
NS5_C = 2.0315


# ---------------------------------------------------------------------------
# 1. Exact Low-Precision Arithmetic Models (BF16 RTN, BF16 SR, FP8-E4M3)
# ---------------------------------------------------------------------------

def bf16_rtn(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-style BF16 round-to-nearest-even via uint32 bit manipulation."""
    arr = np.asarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    rounded = (u + rounding_bias) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32).astype(np.float64)


def bf16_sr(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Unbiased BF16 stochastic rounding via exact 16-bit fractional dither."""
    arr = np.asarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    sign = u & np.uint32(0x80000000)
    mag = u & np.uint32(0x7FFFFFFF)
    rand16 = rng.integers(0, 1 << 16, size=arr.shape, dtype=np.uint32)
    rounded_mag = (mag + rand16) & np.uint32(0x7FFF0000)
    out = (sign | rounded_mag).view(np.float32)
    return out.astype(np.float64)


def fp8_e4m3_quantize(x: np.ndarray, max_val: float = 448.0) -> np.ndarray:
    """Simulated IEEE/OCP FP8-E4M3 (1 sign, 4 exp, 3 mantissa bits, max=448)."""
    arr = np.asarray(x, dtype=np.float64)
    sign = np.sign(arr)
    abs_x = np.clip(np.abs(arr), 0.0, max_val)
    out = np.zeros_like(abs_x)
    sub_mask = abs_x < (2.0 ** -6)
    norm_mask = ~sub_mask & (abs_x > 0.0)
    if np.any(sub_mask):
        step_sub = 2.0 ** -9
        out[sub_mask] = np.round(abs_x[sub_mask] / step_sub) * step_sub
    if np.any(norm_mask):
        v = abs_x[norm_mask]
        exp = np.floor(np.log2(v))
        step = (2.0 ** exp) / 8.0
        q = np.round(v / step) * step
        out[norm_mask] = np.minimum(q, max_val)
    return sign * out


def blockwise_fp8_e4m3(x: np.ndarray, block_size: int = 16) -> np.ndarray:
    """Blockwise FP8-E4M3 with power-of-two UE8M0 micro-scaling (1 scale byte per 16 elems)."""
    orig_shape = x.shape
    flat = np.asarray(x, dtype=np.float64).ravel()
    pad = (-len(flat)) % block_size
    if pad:
        flat = np.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    safe_amax = np.where(amax > 1e-30, amax, 1.0)
    exp = np.ceil(np.log2(safe_amax / 240.0))
    scale = np.where(amax > 1e-30, 2.0 ** exp, 1.0)
    q_blocks = fp8_e4m3_quantize(blocks / scale) * scale
    res = q_blocks.ravel()
    if pad:
        res = res[:-pad]
    return res.reshape(orig_shape)


def _fp8_tiled_matmul(A: np.ndarray, B: np.ndarray, k_tile: int = 8) -> np.ndarray:
    """Simulate GEMM with FP8-E4M3 tile-level accumulation (no FP32/BF16 accumulator)."""
    m, k = A.shape
    _, n = B.shape
    acc = np.zeros((m, n), dtype=np.float64)
    for k0 in range(0, k, k_tile):
        k1 = min(k0 + k_tile, k)
        partial = fp8_e4m3_quantize(A[:, k0:k1] @ B[k0:k1, :])
        acc = fp8_e4m3_quantize(acc + partial)
    return acc


def _spectral_norm_est(C: np.ndarray, iters: int = 4) -> float:
    """Fast O(r^2) power-iteration spectral norm upper estimate on small r x n matrix."""
    r = C.shape[0]
    G = C @ C.T
    v = np.ones(r, dtype=np.float64) / math.sqrt(r)
    for _ in range(iters):
        w = G @ v
        nw = float(np.linalg.norm(w))
        if nw < 1e-15:
            return 0.0
        v = w / nw
    return math.sqrt(max(float(v @ (G @ v)), 0.0))


# ---------------------------------------------------------------------------
# 2. Newton-Schulz Orthogonalization Variants & Spectral Bounds
# ---------------------------------------------------------------------------

def exact_polar(G: np.ndarray) -> np.ndarray:
    """Exact polar factor U V^T via FP64 SVD."""
    U, _, Vt = np.linalg.svd(G, full_matrices=False)
    return U @ Vt


def ns5_polynomial(s: np.ndarray, steps: int = 5) -> np.ndarray:
    """Exact scalar quintic Newton-Schulz polynomial applied `steps` times."""
    x = np.asarray(s, dtype=np.float64).copy()
    for _ in range(steps):
        x2 = x * x
        x = NS5_A * x + NS5_B * (x2 * x) + NS5_C * (x2 * x2 * x)
    return x


def ns5_full_bf16(G: np.ndarray, steps: int = 5) -> np.ndarray:
    """Full-rank quintic NS5 with BF16 inputs and FP32/FP64 accumulation."""
    X = G.astype(np.float64)
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    s_max = _spectral_norm_est(X, iters=4)
    if s_max < 1e-12:
        return np.zeros_like(G)
    X = X / (s_max * 1.02 + 1e-7)
    for _ in range(steps):
        X_q = bf16_rtn(X)
        A = X_q @ X_q.T
        B = NS5_B * A + NS5_C * (A @ A)
        X = NS5_A * X_q + B @ X_q
    return X.T if transposed else X


def ns5_pure_fp8_accum(G: np.ndarray, steps: int = 5) -> np.ndarray:
    """
    Dead End D2: Pure FP8-E4M3 Newton-Schulz where both inputs AND tile-level
    accumulators / polynomial updates are quantized to FP8-E4M3 at every op.
    """
    X = G.astype(np.float64)
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    s_max = _spectral_norm_est(X, iters=4)
    if s_max < 1e-12:
        return np.zeros_like(G)
    X = fp8_e4m3_quantize(X / (s_max * 1.02 + 1e-7))
    for _ in range(steps):
        A = _fp8_tiled_matmul(X, X.T, k_tile=8)
        A2 = _fp8_tiled_matmul(A, A, k_tile=8)
        B = fp8_e4m3_quantize(fp8_e4m3_quantize(NS5_B * A) + fp8_e4m3_quantize(NS5_C * A2))
        BX = _fp8_tiled_matmul(B, X, k_tile=8)
        X = fp8_e4m3_quantize(fp8_e4m3_quantize(NS5_A * X) + BX)
    return X.T if transposed else X


def ns5_low_rank_fp8_mixed(
    G: np.ndarray,
    rank: int,
    rng: np.random.Generator,
    steps: int = 5,
    power_iters: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Novel Algorithm 1 core: Low-Rank Spectral-Sketch Newton-Schulz with
    blockwise FP8-E4M3 GEMM inputs and BF16/FP32 accumulation.
    Returns (U_approx, Q, C_orth) where U_approx = Q @ C_orth.
    """
    X = G.astype(np.float64)
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    m, n = X.shape
    r = min(rank, m)
    # 1. Randomized range sketch with 1 subspace iteration for tight spectral capture
    omega = rng.standard_normal((n, r))
    Y = X @ omega
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(power_iters):
        Z = X.T @ Q
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = X @ Qz
        Q, _ = np.linalg.qr(Y, mode="reduced")
    # 2. Project to compressed r x n matrix C = Q^T X & normalize by tight r x r spectral norm
    C = Q.T @ X
    s_max = _spectral_norm_est(C, iters=4)
    if s_max < 1e-12:
        zero = np.zeros_like(G)
        return zero, Q, np.zeros((r, n))
    C = C / (s_max * 1.02 + 1e-7)
    # 3. Quintic NS5 on r x n with blockwise FP8-E4M3 inputs & high-precision accum
    for _ in range(steps):
        C_q = blockwise_fp8_e4m3(C, block_size=16)
        A = C_q @ C_q.T
        B = NS5_B * A + NS5_C * (A @ A)
        C = NS5_A * C_q + B @ C_q
    U_lr = Q @ C
    if transposed:
        return U_lr.T, C.T, Q.T
    return U_lr, Q, C


def orthogonality_error(X: np.ndarray) -> float:
    """Relative orthogonality error ||X X^T - I||_F / sqrt(m) for m <= n."""
    if X.shape[0] > X.shape[1]:
        X = X.T
    m = X.shape[0]
    gram = X @ X.T
    return float(np.linalg.norm(gram - np.eye(m), ord="fro") / math.sqrt(m))


def subspace_orthogonality_error(C: np.ndarray) -> float:
    """Orthogonality error within the captured r-dimensional subspace."""
    r = min(C.shape)
    gram = (C @ C.T) if C.shape[0] <= C.shape[1] else (C.T @ C)
    return float(np.linalg.norm(gram - np.eye(r), ord="fro") / math.sqrt(r))


def run_spectral_orthogonalization_stress(
    m: int = 128,
    n: int = 128,
    rank: int = 32,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Exact spectral-norm benchmark on a 128x128 gradient matrix with rank-32
    dominant spectrum [10.0 -> 2.0] + tail [0.05 -> 0.001].
    Directly falsifies Dead End D2 (Pure-FP8-Accum-NS5) vs Subspace-NS-FP8-SR.
    """
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.concatenate([np.geomspace(10.0, 2.0, rank), np.geomspace(0.05, 0.001, m - rank)])
    G = U @ np.diag(s) @ V.T
    P_top = U[:, :rank] @ V[:, :rank].T

    O_full = ns5_full_bf16(G, steps=5)
    O_lr, _, C_orth = ns5_low_rank_fp8_mixed(G, rank=rank, rng=rng, steps=5, power_iters=1)
    O_pure_fp8 = ns5_pure_fp8_accum(G, steps=5)

    # Theoretical scalar NS5 polynomial bound on [sigma_r/sigma_1, 1.0] = [0.2, 1.0]
    grid = np.linspace(s[rank - 1] / s[0], 1.0, 200)
    poly_max_dev = float(np.max(np.abs(ns5_polynomial(grid, steps=5) - 1.0)))

    return {
        "Subspace-NS-FP8-SR": {
            "subspace_orth_err": subspace_orthogonality_error(C_orth),
            "top_r_polar_rel_err": float(np.linalg.norm(O_lr - P_top) / np.linalg.norm(P_top)),
            "spec_norm": float(np.linalg.norm(O_lr, 2)),
            "poly_bound": poly_max_dev,
        },
        "Full-Rank-BF16-NS5": {
            "orth_err": orthogonality_error(O_full),
            "spec_norm": float(np.linalg.norm(O_full, 2)),
        },
        "Pure-FP8-Accum-NS5": {
            "orth_err": orthogonality_error(O_pure_fp8),
            "top_r_polar_rel_err": float(np.linalg.norm(O_pure_fp8 - P_top) / np.linalg.norm(P_top)),
            "spec_norm": float(np.linalg.norm(O_pure_fp8, 2)),
        },
    }


# ---------------------------------------------------------------------------
# 3. End-to-End Optimizer Convergence Simulation (Ill-Conditioned Matrix Reg.)
# ---------------------------------------------------------------------------

@dataclass
class ConvergenceResult:
    name: str
    state_bytes_per_param: float
    initial_loss: float
    final_loss: float
    loss_ratio: float
    zero_update_fraction: float
    orth_err_mean: float


def run_optimizer_comparison(
    m: int = 64,
    n: int = 64,
    rank: int = 16,
    steps: int = 140,
    lr_adamw: float = 0.0015,
    momentum: float = 0.85,
    seed: int = 42,
) -> Dict[str, ConvergenceResult]:
    """
    Compare 5 optimizers on an ill-conditioned low-rank + spectral-tail matrix
    regression task: min_W 0.5 * ||A W - B||_F^2 where W starts at O(1) scale
    so BF16 ULP (~0.0078125) directly tests master-weight-free rounding regimes.
    Muon uses RMS-aligned learning rate lr_muon = lr_adamw * 0.5 * sqrt(m).
    """
    rng = np.random.default_rng(seed)
    U_a, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V_a, _ = np.linalg.qr(rng.standard_normal((m, m)))
    s_a = np.concatenate([np.geomspace(4.0, 0.8, 12), np.geomspace(0.05, 0.005, m - 12)])
    A = U_a @ np.diag(s_a) @ V_a.T

    W_star = rng.standard_normal((m, n)) * 0.5 + 1.0
    W_init = W_star + rng.standard_normal((m, n)) * 0.08
    B_target = A @ W_star

    # RMS-aligned Muon LR: entrywise step ~ lr_muon / sqrt(m) = 0.0012 < half-ULP(1.0)=0.0039
    # This sits right in the realistic fine-tuning / late-pretraining BF16 ULP danger zone!
    lr_muon = lr_adamw * 0.8 * math.sqrt(m)

    def loss_fn(W: np.ndarray) -> float:
        R = A @ W - B_target
        return 0.5 * float(np.sum(R * R)) / (m * n)

    def grad_fn(W: np.ndarray) -> np.ndarray:
        return (A.T @ (A @ W - B_target)) / (m * n)

    init_loss = loss_fn(W_init)
    results: Dict[str, ConvergenceResult] = {}

    # 1. Strong Baseline: FP32-Master-AdamW (14 B/param)
    W = W_init.copy()
    m1 = np.zeros_like(W)
    v1 = np.zeros_like(W)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        g = grad_fn(W)
        m1 = b1 * m1 + (1.0 - b1) * g
        v1 = b2 * v1 + (1.0 - b2) * (g * g)
        m_hat = m1 / (1.0 - b1 ** t)
        v_hat = v1 / (1.0 - b2 ** t)
        W = W - lr_adamw * m_hat / (np.sqrt(v_hat) + eps)
    fl = loss_fn(W)
    results["FP32-Master-AdamW"] = ConvergenceResult(
        "FP32-Master-AdamW", 14.0, init_loss, fl, fl / init_loss, 0.0, 0.0
    )

    # 2. Strong Baseline: Full-Rank-BF16-NS5-Muon (FP32 master, 10 B/param)
    W = W_init.copy()
    B_mom = np.zeros_like(W)
    orth_errs = []
    for t in range(steps):
        lr_t = lr_muon * (0.5 * (1.0 + math.cos(math.pi * t / steps)))
        g = grad_fn(W)
        B_mom = momentum * B_mom + g
        O = ns5_full_bf16(B_mom, steps=5)
        orth_errs.append(orthogonality_error(O))
        W = W - lr_t * O
    fl = loss_fn(W)
    results["Full-Rank-BF16-NS5-Muon"] = ConvergenceResult(
        "Full-Rank-BF16-NS5-Muon", 10.0, init_loss, fl, fl / init_loss, 0.0, float(np.mean(orth_errs))
    )

    # 3. Novel Algorithm 1: Subspace-NS-FP8-SR (Master-free BF16+SR + Blockwise FP8 mom, 3.0625 B/param)
    rng_sr = np.random.default_rng(seed + 1)
    W = bf16_rtn(W_init)
    B_mom = np.zeros_like(W)
    orth_errs = []
    zero_fracs = []
    for t in range(steps):
        lr_t = lr_muon * (0.5 * (1.0 + math.cos(math.pi * t / steps)))
        g = grad_fn(W)
        B_mom = blockwise_fp8_e4m3(momentum * B_mom + g, block_size=16)
        O, _, C_orth = ns5_low_rank_fp8_mixed(B_mom, rank=rank, rng=rng_sr, steps=5, power_iters=1)
        orth_errs.append(subspace_orthogonality_error(C_orth))
        W_next = bf16_sr(W - lr_t * O, rng_sr)
        zero_fracs.append(float(np.mean(W_next == W)))
        W = W_next
    fl = loss_fn(W)
    results["Subspace-NS-FP8-SR"] = ConvergenceResult(
        "Subspace-NS-FP8-SR", 3.0625, init_loss, fl, fl / init_loss,
        float(np.mean(zero_fracs)), float(np.mean(orth_errs))
    )

    # 4. Dead End D1: Naive-BF16-RTN-Muon (Master-free BF16 with deterministic RTN)
    W = bf16_rtn(W_init)
    B_mom = np.zeros_like(W)
    zero_fracs = []
    for t in range(steps):
        lr_t = lr_muon * (0.5 * (1.0 + math.cos(math.pi * t / steps)))
        g = grad_fn(W)
        B_mom = momentum * B_mom + g
        O = ns5_full_bf16(B_mom, steps=5)
        W_next = bf16_rtn(W - lr_t * O)
        zero_fracs.append(float(np.mean(W_next == W)))
        W = W_next
    fl = loss_fn(W)
    results["Naive-BF16-RTN-Muon"] = ConvergenceResult(
        "Naive-BF16-RTN-Muon", 4.0, init_loss, fl, fl / init_loss,
        float(np.mean(zero_fracs)), 0.0
    )

    # 5. Dead End D2: Pure-FP8-Accum-NS5 (Pure FP8-E4M3 intermediate accumulation)
    W = W_init.copy()
    B_mom = np.zeros_like(W)
    orth_errs = []
    for t in range(steps):
        lr_t = lr_muon * (0.5 * (1.0 + math.cos(math.pi * t / steps)))
        g = grad_fn(W)
        B_mom = momentum * B_mom + g
        O = ns5_pure_fp8_accum(B_mom, steps=5)
        orth_errs.append(orthogonality_error(O))
        W = W - lr_t * O
    fl = loss_fn(W)
    results["Pure-FP8-Accum-NS5"] = ConvergenceResult(
        "Pure-FP8-Accum-NS5", 3.0625, init_loss, fl, fl / init_loss,
        0.0, float(np.mean(orth_errs))
    )

    return results


# ---------------------------------------------------------------------------
# 4. Exact FLOP, State Memory, and ZeRO-2/FSDP Overlap Communication Model
# ---------------------------------------------------------------------------

def ns5_full_flops(m: int, n: int, steps: int = 5) -> int:
    """Exact FLOPs for full-rank quintic NS5 (assuming m <= n)."""
    lo, hi = min(m, n), max(m, n)
    return steps * (4 * lo * lo * hi + 2 * lo * lo * lo)


def ns5_low_rank_flops(m: int, n: int, r: int, steps: int = 5, power_iters: int = 1) -> int:
    """Exact FLOPs for low-rank subspace NS5 with `power_iters` subspace iterations."""
    lo, hi = min(m, n), max(m, n)
    sketch = (2 * lo * hi * r + 2 * lo * r * r) + power_iters * (
        4 * lo * hi * r + 2 * (lo + hi) * r * r
    )
    proj_lift = 4 * lo * hi * r
    ns_small = steps * (4 * r * r * hi + 2 * r * r * r)
    return sketch + proj_lift + ns_small


@dataclass
class DistributedStepMetrics:
    strategy: str
    n_dp: int
    total_step_ms: float
    exposed_comm_ms: float
    ns_compute_ms: float
    comm_volume_gb: float
    hbm_state_gb_per_gpu: float
    overlap_efficiency: float


def simulate_zero2_muon_step(
    n_layers: int = 64,
    m: int = 4096,
    n: int = 4096,
    rank: int = 256,
    n_dp: int = 64,
    batch_tokens_per_gpu: int = 16384,
    gpu_tflops_bf16: float = 989.0,
    gpu_tflops_fp8: float = 1979.0,
    allreduce_bw_gbps: float = 400.0,
    collective_latency_us: float = 45.0,
) -> Dict[str, DistributedStepMetrics]:
    """
    Exact discrete-event layer-pipelined ZeRO-2/FSDP step simulator for a
    64-layer (4096x4096 x 4 matrices/layer = 4.29B matrix params) Transformer.
    """
    mats_per_layer = 4
    params_per_mat = m * n
    total_params = n_layers * mats_per_layer * params_per_mat

    layer_params = mats_per_layer * params_per_mat
    t_fwd_layer_ms = (2.0 * layer_params * batch_tokens_per_gpu) / (gpu_tflops_bf16 * 1e9)
    t_bwd_layer_ms = (4.0 * layer_params * batch_tokens_per_gpu) / (gpu_tflops_bf16 * 1e9)
    t_fwd_total = n_layers * t_fwd_layer_ms
    t_bwd_total = n_layers * t_bwd_layer_ms

    ring_factor = (n_dp - 1) / n_dp
    lat_ms = collective_latency_us / 1e3

    def comm_time_ms(bytes_per_rank: float, num_collectives: int = 1) -> float:
        return (bytes_per_rank / (allreduce_bw_gbps * 1e6)) + num_collectives * lat_ms

    results: Dict[str, DistributedStepMetrics] = {}

    # 1. Baseline: Unoverlapped Full-Rank BF16 Muon (ZeRO-2, FP32 master)
    rs_bytes_bf16 = total_params * 2.0 * ring_factor
    ag_bytes_bf16 = total_params * 2.0 * ring_factor
    ns_full_ms = (n_layers * mats_per_layer / n_dp) * ns5_full_flops(m, n, 5) / (gpu_tflops_bf16 * 1e9)
    comm_unoverlapped = comm_time_ms(rs_bytes_bf16, n_layers) + comm_time_ms(ag_bytes_bf16, n_layers)
    total_base = t_fwd_total + t_bwd_total + comm_unoverlapped + ns_full_ms
    hbm_base = (total_params * (4.0 + 8.0 / n_dp)) / 1e9
    results["Unoverlapped-Full-Muon"] = DistributedStepMetrics(
        "Unoverlapped-Full-Muon", n_dp, total_base, comm_unoverlapped, ns_full_ms,
        (rs_bytes_bf16 + ag_bytes_bf16) / 1e9, hbm_base, 0.0
    )

    # 2. Novel Algorithm 2: ZeRO2-Muon-Overlap (FP8 RS + Overlapped Low-Rank NS5 + Low-Rank FP8 AG)
    rs_layer_bytes = layer_params * 1.0625 * ring_factor
    lr_factor_elems_per_layer = mats_per_layer * rank * (m + n)
    ag_layer_bytes = lr_factor_elems_per_layer * 1.0625 * ring_factor
    ns_lr_layer_ms = (mats_per_layer / n_dp) * ns5_low_rank_flops(m, n, rank, 5, 1) / (gpu_tflops_fp8 * 1e9)

    t_rs_layer = comm_time_ms(rs_layer_bytes, 1)
    t_ag_layer = comm_time_ms(ag_layer_bytes, 1)

    comp_end = t_fwd_total
    comm_end = t_fwd_total
    for _ in range(n_layers):
        bwd_done = comp_end + t_bwd_layer_ms
        rs_start = max(bwd_done, comm_end)
        rs_done = rs_start + t_rs_layer
        comp_end = bwd_done
        comm_end = rs_done + t_ag_layer

    tail_end = max(comp_end, comm_end) + ns_lr_layer_ms + t_ag_layer
    exposed_comm = max(0.0, tail_end - (t_fwd_total + t_bwd_total))
    raw_comm = n_layers * (t_rs_layer + t_ag_layer)
    overlap_eff = max(0.0, 1.0 - exposed_comm / max(raw_comm, 1e-9))
    hbm_novel = (total_params * (2.0 + 1.0625 + 1.0625 / n_dp)) / 1e9
    results["ZeRO2-Muon-Overlap"] = DistributedStepMetrics(
        "ZeRO2-Muon-Overlap", n_dp, tail_end, exposed_comm, n_layers * ns_lr_layer_ms,
        n_layers * (rs_layer_bytes + ag_layer_bytes) / 1e9, hbm_novel, overlap_eff
    )

    # 3. Dead End D3: Distributed-Full-NS5-Per-Iter-AllReduce
    ar_grad_bytes = total_params * 2.0 * 2.0 * ring_factor
    gram_ar_bytes = n_layers * mats_per_layer * 5 * (m * m * 2.0) * 2.0 * ring_factor
    comm_d3 = comm_time_ms(ar_grad_bytes, n_layers) + comm_time_ms(gram_ar_bytes, 5 * n_layers)
    total_d3 = t_fwd_total + t_bwd_total + comm_d3 + ns_full_ms
    results["Distributed-Full-NS5-AllReduce"] = DistributedStepMetrics(
        "Distributed-Full-NS5-AllReduce", n_dp, total_d3, comm_d3, ns_full_ms,
        (ar_grad_bytes + gram_ar_bytes) / 1e9, hbm_base, 0.0
    )

    return results
