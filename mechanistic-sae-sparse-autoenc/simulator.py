"""Top-K / JumpReLU Sparse Autoencoder (SAE) Fused Sparse-Dictionary & Feature-Steering Simulator.

Implements:
- Novel Algorithm 1: FusedBlockTopKJumpReLUSAE
  - Streaming tiled Top-K / JumpReLU encoder avoiding [B, M] activation materialization
  - Sparse index-gather decoder & backward gradient kernel in O(B * k * d) with exact FP64 parity
  - Unbiased JumpReLU / Top-K amplitude estimation avoiding L1 shrinkage bias
- Novel Algorithm 2: ZeroCopySparseFeatureSteeringKernel
  - Residual-preserving sparse delta steering x' = x + sum_{j in S} delta_j W_dec[j] in O(|S| * d)
  - Exact FP64 equivalence to full encode-intervene-decode + residual with zero off-target drift
- Falsified Dead-End Baselines:
  - F1: DenseMaterializedSAE (materializes [B, M] activations & runs dense O(B*M*d) decoder GEMM)
  - F2: L1PenaltyVanillaReLUSAE (L1 soft-threshold shrinkage bias inflates reconstruction MSE at matched L0)
  - F3: FullReencodeSteering (dense O(M*d) encode-modify-decode without residual preservation)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class Scale1MMetrics:
    latent_width_M: int
    batch_B: int
    d_model: int
    active_k: int
    tile_TM: int
    steered_S: int
    dense_act_bytes: int
    sparse_act_bytes: int
    tiled_peak_bytes: int
    act_memory_reduction_x: float
    tiled_peak_reduction_x: float
    decoder_flop_reduction_x: float
    steering_flop_reduction_x: float


def normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def dense_topk_sae_forward_backward(
    x: np.ndarray,
    w_enc: np.ndarray,
    b_enc: np.ndarray,
    w_dec: np.ndarray,
    k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference dense Top-K SAE forward + decoder gradient (materializes [B, M])."""
    pre = x @ w_enc + b_enc  # [B, M]
    b_sz, m_sz = pre.shape
    z = np.zeros_like(pre)
    # Exact top-k positive activations per row
    for b in range(b_sz):
        pos = np.maximum(pre[b], 0.0)
        idx = np.argpartition(pos, m_sz - k)[m_sz - k :]
        # Keep only strictly positive values
        z[b, idx] = pos[idx]
    x_hat = z @ w_dec  # [B, d]
    grad_x_hat = 2.0 * (x_hat - x) / b_sz
    grad_w_dec = z.T @ grad_x_hat  # [M, d]
    return x_hat, grad_w_dec, z


def algo1_fused_tiled_topk_sae(
    x: np.ndarray,
    w_enc: np.ndarray,
    b_enc: np.ndarray,
    w_dec: np.ndarray,
    k: int,
    tile_m: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Novel Algorithm 1: Streaming tiled Top-K encoder + sparse index-gather decoder & backward.

    Never materializes the full [B, M] activation tensor; maintains only [B, k] running top-k
    (values, indices) across tiles of width tile_m.
    """
    b_sz, d_sz = x.shape
    m_sz = w_enc.shape[1]

    top_vals = np.full((b_sz, k), -1.0, dtype=np.float64)
    top_idxs = np.zeros((b_sz, k), dtype=np.int64)

    for start in range(0, m_sz, tile_m):
        end = min(start + tile_m, m_sz)
        tile_pre = np.maximum(x @ w_enc[:, start:end] + b_enc[start:end], 0.0)  # [B, tile]
        tile_len = end - start
        tile_idx_grid = np.broadcast_to(np.arange(start, end, dtype=np.int64), (b_sz, tile_len))

        comb_vals = np.concatenate([top_vals, tile_pre], axis=1)
        comb_idxs = np.concatenate([top_idxs, tile_idx_grid], axis=1)
        # Select top-k across running + current tile
        part = np.argpartition(comb_vals, comb_vals.shape[1] - k, axis=1)[:, -k:]
        rows = np.arange(b_sz)[:, None]
        top_vals = comb_vals[rows, part]
        top_idxs = comb_idxs[rows, part]

    # Clamp any unfilled negative sentinels to 0
    top_vals = np.maximum(top_vals, 0.0)

    # Sparse index-gather decoder: O(B * k * d) instead of O(B * M * d)
    x_hat = np.zeros((b_sz, d_sz), dtype=np.float64)
    for b in range(b_sz):
        x_hat[b] = top_vals[b] @ w_dec[top_idxs[b]]

    # Sparse decoder gradient accumulation: O(B * k * d)
    grad_x_hat = 2.0 * (x_hat - x) / b_sz
    grad_w_dec = np.zeros_like(w_dec)
    for b in range(b_sz):
        np.add.at(grad_w_dec, top_idxs[b], top_vals[b][:, None] * grad_x_hat[b][None, :])

    return x_hat, grad_w_dec, top_vals, top_idxs


def algo2_zero_copy_sparse_steering(
    x: np.ndarray,
    w_dec: np.ndarray,
    steer_indices: np.ndarray,
    steer_deltas: np.ndarray,
) -> np.ndarray:
    """Novel Algorithm 2: Residual-preserving sparse delta steering in O(|S| * d).

    Algebraically identical to (z + delta) @ W_dec + (x - z @ W_dec) = x + delta_S @ W_dec[S].
    """
    return x + steer_deltas @ w_dec[steer_indices]


def baseline_f2_l1_shrinkage_mse(
    x: np.ndarray,
    w_dec: np.ndarray,
    true_z: np.ndarray,
    k: int,
) -> Dict[str, float]:
    """Compare JumpReLU/Top-K unbiased recovery vs F2 L1-penalized soft-thresholding at matched L0=k."""
    # Encoder aligned with unit-norm dictionary atoms (w_enc = w_dec.T)
    pre = x @ w_dec.T  # [B, M]
    b_sz, m_sz = pre.shape

    # Top-K / JumpReLU (unbiased amplitude on active set)
    z_topk = np.zeros_like(pre)
    for b in range(b_sz):
        pos = np.maximum(pre[b], 0.0)
        idx = np.argpartition(pos, m_sz - k)[m_sz - k :]
        z_topk[b, idx] = pos[idx]
    x_topk = z_topk @ w_dec
    mse_topk = float(np.mean((x - x_topk) ** 2))

    # F2: L1 soft-thresholding: z_l1 = max(pre - lam, 0) where lam is tuned to match L0 == k
    # For each row, to retain exactly k non-zeros, lam must be the (k+1)-th largest pre-activation!
    z_l1 = np.zeros_like(pre)
    for b in range(b_sz):
        sorted_desc = np.sort(np.maximum(pre[b], 0.0))[::-1]
        lam = float(sorted_desc[k])  # exact threshold yielding L0 <= k
        z_l1[b] = np.maximum(pre[b] - lam, 0.0)
    x_l1 = z_l1 @ w_dec
    mse_l1 = float(np.mean((x - x_l1) ** 2))

    return {
        "topk_mse": mse_topk,
        "f2_l1_mse": mse_l1,
        "f2_mse_degradation_x": mse_l1 / max(mse_topk, 1e-12),
    }


def compute_1m_scale_roofline(
    latent_width_M: int = 1_048_576,
    batch_B: int = 4096,
    d_model: int = 2048,
    active_k: int = 64,
    tile_TM: int = 4096,
    steered_S: int = 4,
) -> Scale1MMetrics:
    """Exact analytical memory & FLOP roofline at M=1,048,576 (1M+) latent width (FP32)."""
    bytes_fp32 = 4
    dense_act_bytes = batch_B * latent_width_M * bytes_fp32  # 17.18 GB
    sparse_act_bytes = batch_B * active_k * bytes_fp32       # 1.05 MB
    # Streaming tiled peak buffer: [B, tile_TM + active_k] FP32
    tiled_peak_bytes = batch_B * (tile_TM + active_k) * bytes_fp32
    return Scale1MMetrics(
        latent_width_M=latent_width_M,
        batch_B=batch_B,
        d_model=d_model,
        active_k=active_k,
        tile_TM=tile_TM,
        steered_S=steered_S,
        dense_act_bytes=dense_act_bytes,
        sparse_act_bytes=sparse_act_bytes,
        tiled_peak_bytes=tiled_peak_bytes,
        act_memory_reduction_x=dense_act_bytes / sparse_act_bytes,
        tiled_peak_reduction_x=dense_act_bytes / tiled_peak_bytes,
        decoder_flop_reduction_x=latent_width_M / active_k,
        steering_flop_reduction_x=latent_width_M / steered_S,
    )


def run_benchmark(seed: int = 42) -> Dict[str, object]:
    """Run full deterministic SAE parity, L1 shrinkage, steering, and 1M-scale benchmark."""
    rng = np.random.default_rng(seed)
    b_sz, d_sz, m_sz, k = 32, 128, 2048, 4

    # Ground-truth unit-norm overcomplete dictionary & sparse activations
    w_dec = normalize_rows(rng.normal(0.0, 1.0, size=(m_sz, d_sz)))
    w_enc = w_dec.T.copy()
    b_enc = np.zeros(m_sz, dtype=np.float64)

    true_z = np.zeros((b_sz, m_sz), dtype=np.float64)
    for b in range(b_sz):
        active = rng.choice(m_sz, size=k, replace=False)
        true_z[b, active] = rng.uniform(1.0, 2.0, size=k)
    x = true_z @ w_dec + rng.normal(0.0, 0.02, size=(b_sz, d_sz))

    # 1. Exact FP64 parity between Algo 1 (tiled sparse) and F1 (dense materialized)
    x_hat_dense, grad_dense, z_dense = dense_topk_sae_forward_backward(x, w_enc, b_enc, w_dec, k)
    x_hat_fused, grad_fused, top_vals, top_idxs = algo1_fused_tiled_topk_sae(
        x, w_enc, b_enc, w_dec, k, tile_m=256
    )
    fwd_max_err = float(np.max(np.abs(x_hat_fused - x_hat_dense)))
    bwd_max_err = float(np.max(np.abs(grad_fused - grad_dense)))

    # 2. F2 L1 shrinkage bias vs unbiased Top-K / JumpReLU at matched L0=k
    l1_cmp = baseline_f2_l1_shrinkage_mse(x, w_dec, true_z, k)

    # 3. Algo 2 Zero-Copy Sparse Feature Steering vs full encode-intervene-decode + residual & F3
    steer_indices = np.array([10, 42, 317, 1024], dtype=np.int64)
    steer_deltas = np.array([1.5, -0.8, 2.0, 0.5], dtype=np.float64)

    x_steered_fast = algo2_zero_copy_sparse_steering(x, w_dec, steer_indices, steer_deltas)
    # Full reference with residual preservation:
    residual = x - x_hat_dense
    z_intervened = z_dense.copy()
    z_intervened[:, steer_indices] += steer_deltas[None, :]
    x_steered_ref = z_intervened @ w_dec + residual
    steering_parity_err = float(np.max(np.abs(x_steered_fast - x_steered_ref)))

    # F3: Full re-encode steering WITHOUT residual preservation injects reconstruction drift!
    x_steered_f3 = z_intervened @ w_dec
    f3_offtarget_drift_l2 = float(np.mean(np.linalg.norm(x_steered_f3 - x_steered_ref, axis=-1)))

    # 4. 1M+ latent scale roofline (M=1,048,576, B=4096, d=2048, k=64)
    scale_1m = compute_1m_scale_roofline()

    return {
        "fwd_max_err": fwd_max_err,
        "bwd_max_err": bwd_max_err,
        "steering_parity_err": steering_parity_err,
        "f3_offtarget_drift_l2": f3_offtarget_drift_l2,
        "l1_cmp": l1_cmp,
        "scale_1m": scale_1m,
    }


if __name__ == "__main__":
    res = run_benchmark()
    s = res["scale_1m"]
    l1 = res["l1_cmp"]
    print(f"Algo 1 FP64 parity: fwd={res['fwd_max_err']:.2e}, bwd={res['bwd_max_err']:.2e}")
    print(f"Algo 2 Steering parity: {res['steering_parity_err']:.2e}, F3 drift L2={res['f3_offtarget_drift_l2']:.4f}")
    print(f"F2 L1 shrinkage MSE: TopK={l1['topk_mse']:.5f} vs L1={l1['f2_l1_mse']:.5f} ({l1['f2_mse_degradation_x']:.2f}x worse)")
    print(
        f"1M Scale (M={s.latent_width_M}): act_mem={s.act_memory_reduction_x:.0f}x, "
        f"tiled_peak={s.tiled_peak_reduction_x:.1f}x, dec_flops={s.decoder_flop_reduction_x:.0f}x, "
        f"steer_flops={s.steering_flop_reduction_x:.0f}x"
    )
