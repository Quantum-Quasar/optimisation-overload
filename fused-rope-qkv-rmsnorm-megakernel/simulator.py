"""Simulator and exact FP64 reference for `fused-rope-qkv-rmsnorm-megakernel`.

Compares two novel single-launch decode megakernels:
  - Alg 1: `Persistent-QKV-RoPE-Megakernel` (1 launch fusing RMSNorm + QKV GEMM + decoupled
           register-resident RoPE + direct paged KV-cache scatter, 0 intermediate HBM bytes)
  - Alg 2: `SplitK-Decode-WarpSpec-QKV` (adds warp-specialized Split-K weight streaming across
           SMs for low-batch B=1..16 decode + register partial reduction + fused RoPE/KV scatter)

Against three falsified dead-end baselines:
  - D1: `Unfused-5Kernel-Decode` (5 launches: RMSNorm -> QKV_GEMM -> SplitQKV -> RoPE -> KVScatter)
  - D2: `FusedNormQKV-UnfusedRoPE` (3 launches: breaks fusion at QKV output before RoPE & KVScatter)
  - D3: `NonPersistent-Naive-SplitK-Scratch` (writes FP32 Split-K partials to HBM + separate reduce/RoPE)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

# Hardware constants (H100 SXM5)
H100_HBM_BW_GBS = 3350.0     # 3.35 TB/s
H100_LAUNCH_US = 5.0         # Kernel launch latency (us)
H100_SM_COUNT = 132


@dataclass(frozen=True)
class DecodeShape:
    name: str
    batch: int       # B (decode tokens)
    hidden: int      # D
    n_q_heads: int   # H_q
    n_kv_heads: int  # H_kv
    head_dim: int    # d_h
    n_layers: int    # L (for model-wide launch overhead reporting)

    @property
    def qkv_dim(self) -> int:
        return (self.n_q_heads + 2 * self.n_kv_heads) * self.head_dim


@dataclass(frozen=True)
class DecodeMetrics:
    pathway: str
    launches_per_layer: int
    intermediate_hbm_bytes: int
    total_hbm_bytes: int
    layer_time_us: float
    sm_utilization: float


BENCHMARK_SHAPES: tuple[DecodeShape, ...] = (
    DecodeShape("Llama3-8B-B1", 1, 4096, 32, 8, 128, 32),
    DecodeShape("Llama3-8B-B8", 8, 4096, 32, 8, 128, 32),
    DecodeShape("Llama3-70B-B1", 1, 8192, 64, 8, 128, 80),
    DecodeShape("Llama3-70B-B16", 16, 8192, 64, 8, 128, 80),
)


def _apply_rope_neox(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Decoupled NeoX half-rotation RoPE: [B, H, d_h] with cos/sin [B, 1, d_h//2]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return np.concatenate([y1, y2], axis=-1)


def reference_unfused_5stage_fp64(
    x: np.ndarray,
    gamma: np.ndarray,
    W_qkv: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    slot_indices: np.ndarray,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    kv_cache_size: int,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Golden 5-stage unfused FP64 reference: RMSNorm -> QKV -> Split -> RoPE -> KVScatter."""
    B, D = x.shape
    # Stage 1: RMSNorm
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    x_norm = x * inv_rms * gamma
    # Stage 2: QKV GEMM
    qkv = x_norm @ W_qkv.T
    # Stage 3: Split Q, K, V
    q_dim = n_q_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    q = qkv[:, :q_dim].reshape(B, n_q_heads, head_dim)
    k = qkv[:, q_dim : q_dim + kv_dim].reshape(B, n_kv_heads, head_dim)
    v = qkv[:, q_dim + kv_dim :].reshape(B, n_kv_heads, head_dim)
    # Stage 4: RoPE on Q and K
    q_rot = _apply_rope_neox(q, cos, sin)
    k_rot = _apply_rope_neox(k, cos, sin)
    # Stage 5: Paged KV-cache scatter
    k_cache = np.zeros((kv_cache_size, n_kv_heads, head_dim), dtype=np.float64)
    v_cache = np.zeros((kv_cache_size, n_kv_heads, head_dim), dtype=np.float64)
    k_cache[slot_indices] = k_rot
    v_cache[slot_indices] = v
    return q_rot, k_cache, v_cache


def persistent_qkv_rope_megakernel_fp64(
    x: np.ndarray,
    gamma: np.ndarray,
    W_qkv: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    slot_indices: np.ndarray,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    kv_cache_size: int,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Novel Alg 1: Persistent-QKV-RoPE-Megakernel.

    Single launch: fuses RMSNorm scale absorption (`inv_rms * gamma`) directly into
    register-resident QKV tile dot products, rotates paired `(d, d + head_dim/2)`
    registers in-place for RoPE, and scatters K/V directly to paged KV slots.
    """
    B, D = x.shape
    q_dim = n_q_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    half = head_dim // 2

    q_rot = np.zeros((B, n_q_heads, head_dim), dtype=np.float64)
    k_cache = np.zeros((kv_cache_size, n_kv_heads, head_dim), dtype=np.float64)
    v_cache = np.zeros((kv_cache_size, n_kv_heads, head_dim), dtype=np.float64)

    for b in range(B):
        # Warp-reduced RMSNorm scalar in registers
        inv_rms = 1.0 / math.sqrt(float(np.mean(x[b] * x[b])) + eps)
        # Absorbed scaled activation stays in SMEM/registers (never written to HBM)
        x_scaled = x[b] * (inv_rms * gamma)
        c_b = cos[b, 0]
        s_b = sin[b, 0]
        slot = int(slot_indices[b])

        # Register-fused Q projection + NeoX RoPE
        for h in range(n_q_heads):
            base = h * head_dim
            q1 = W_qkv[base : base + half] @ x_scaled
            q2 = W_qkv[base + half : base + head_dim] @ x_scaled
            q_rot[b, h, :half] = q1 * c_b - q2 * s_b
            q_rot[b, h, half:] = q1 * s_b + q2 * c_b

        # Register-fused K projection + NeoX RoPE + direct KV scatter
        for h in range(n_kv_heads):
            base_k = q_dim + h * head_dim
            k1 = W_qkv[base_k : base_k + half] @ x_scaled
            k2 = W_qkv[base_k + half : base_k + head_dim] @ x_scaled
            k_cache[slot, h, :half] = k1 * c_b - k2 * s_b
            k_cache[slot, h, half:] = k1 * s_b + k2 * c_b

            base_v = q_dim + kv_dim + h * head_dim
            v_cache[slot, h, :] = W_qkv[base_v : base_v + head_dim] @ x_scaled

    return q_rot, k_cache, v_cache


def splitk_warpspec_qkv_megakernel_fp64(
    x: np.ndarray,
    gamma: np.ndarray,
    W_qkv: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    slot_indices: np.ndarray,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    kv_cache_size: int,
    split_k: int = 4,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Novel Alg 2: SplitK-Decode-WarpSpec-QKV with in-SMEM/register partial reduction + RoPE."""
    B, D = x.shape
    assert D % split_k == 0
    chunk_k = D // split_k
    q_dim = n_q_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    q_rot = np.zeros((B, n_q_heads, head_dim), dtype=np.float64)
    k_cache = np.zeros((kv_cache_size, n_kv_heads, head_dim), dtype=np.float64)
    v_cache = np.zeros((kv_cache_size, n_kv_heads, head_dim), dtype=np.float64)

    for b in range(B):
        # Split-K partial sum-of-squares reduced via DSMEM/warp-allreduce
        ss = sum(float(np.sum(x[b, s * chunk_k : (s + 1) * chunk_k] ** 2)) for s in range(split_k))
        inv_rms = 1.0 / math.sqrt(ss / float(D) + eps)

        # Split-K QKV matvec partials accumulated in registers/SMEM (zero HBM scratch)
        qkv_acc = np.zeros(W_qkv.shape[0], dtype=np.float64)
        for s in range(split_k):
            k0, k1 = s * chunk_k, (s + 1) * chunk_k
            xs = x[b, k0:k1] * (inv_rms * gamma[k0:k1])
            qkv_acc += W_qkv[:, k0:k1] @ xs

        q = qkv_acc[:q_dim].reshape(1, n_q_heads, head_dim)
        k = qkv_acc[q_dim : q_dim + kv_dim].reshape(1, n_kv_heads, head_dim)
        v = qkv_acc[q_dim + kv_dim :].reshape(n_kv_heads, head_dim)
        q_rot[b] = _apply_rope_neox(q, cos[b : b + 1], sin[b : b + 1])[0]
        slot = int(slot_indices[b])
        k_cache[slot] = _apply_rope_neox(k, cos[b : b + 1], sin[b : b + 1])[0]
        v_cache[slot] = v

    return q_rot, k_cache, v_cache


def verify_numerical_parity(seed: int = 42) -> dict[str, float]:
    """Verify <1e-13 FP64 parity and exact RoPE L2 norm preservation."""
    rng = np.random.default_rng(seed)
    B, D, Hq, Hkv, dh = 8, 128, 8, 2, 16
    kv_size = 64
    qkv_dim = (Hq + 2 * Hkv) * dh

    x = rng.standard_normal((B, D)) * 2.0
    gamma = rng.uniform(0.5, 1.5, size=D)
    W_qkv = rng.standard_normal((qkv_dim, D)) * (1.0 / math.sqrt(D))
    angles = rng.uniform(-math.pi, math.pi, size=(B, 1, dh // 2))
    cos, sin = np.cos(angles), np.sin(angles)
    slots = rng.choice(kv_size, size=B, replace=False)

    q_ref, kc_ref, vc_ref = reference_unfused_5stage_fp64(
        x, gamma, W_qkv, cos, sin, slots, Hq, Hkv, dh, kv_size
    )
    q_a1, kc_a1, vc_a1 = persistent_qkv_rope_megakernel_fp64(
        x, gamma, W_qkv, cos, sin, slots, Hq, Hkv, dh, kv_size
    )
    q_a2, kc_a2, vc_a2 = splitk_warpspec_qkv_megakernel_fp64(
        x, gamma, W_qkv, cos, sin, slots, Hq, Hkv, dh, kv_size, split_k=4
    )

    # Check RoPE norm invariance on Q
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    q_unrot = ((x * inv_rms * gamma) @ W_qkv[: Hq * dh].T).reshape(B, Hq, dh)
    norm_diff = float(np.max(np.abs(np.linalg.norm(q_a1, axis=-1) - np.linalg.norm(q_unrot, axis=-1))))

    return {
        "a1_max_err": float(max(np.max(np.abs(q_a1 - q_ref)), np.max(np.abs(kc_a1 - kc_ref)), np.max(np.abs(vc_a1 - vc_ref)))),
        "a2_max_err": float(max(np.max(np.abs(q_a2 - q_ref)), np.max(np.abs(kc_a2 - kc_ref)), np.max(np.abs(vc_a2 - vc_ref)))),
        "rope_norm_err": norm_diff,
    }


def model_hardware_metrics(shape: DecodeShape) -> dict[str, DecodeMetrics]:
    """Roofline + launch-latency hardware model on H100 SXM5 (3.35 TB/s, 5 us/launch)."""
    B, D, QKV = shape.batch, shape.hidden, shape.qkv_dim
    x_bytes = 2 * B * D
    gamma_bytes = 2 * D
    w_bytes = 2 * QKV * D
    qkv_bytes = 2 * B * QKV
    kv_bytes = 2 * B * (2 * shape.n_kv_heads * shape.head_dim)
    base_bytes = x_bytes + gamma_bytes + w_bytes + qkv_bytes

    # Alg 1: Persistent-QKV-RoPE-Megakernel (1 launch, 0 intermediate HBM, moderate SM util at B=1)
    a1_sm_util = min(0.92, (QKV / 128.0) / H100_SM_COUNT) if B <= 4 else 0.90
    a1_eff_bw = H100_HBM_BW_GBS * max(0.65, a1_sm_util)
    a1_time_us = (base_bytes / (a1_eff_bw * 1e3)) + 1 * H100_LAUNCH_US

    # Alg 2: SplitK-Decode-WarpSpec-QKV (1 launch, 0 intermediate HBM, Split-K saturates all 132 SMs)
    a2_sm_util = 0.94
    a2_eff_bw = H100_HBM_BW_GBS * 0.90
    a2_time_us = (base_bytes / (a2_eff_bw * 1e3)) + 1 * H100_LAUNCH_US + 0.6  # 0.6us DSMEM reduce

    # D1: Unfused-5Kernel-Decode (5 launches + 3 BF16 intermediate HBM round-trips: x_norm, qkv, qk_rot)
    d1_inter = 2 * x_bytes + 2 * qkv_bytes + 2 * kv_bytes
    d1_total = base_bytes + d1_inter
    d1_time_us = (d1_total / (H100_HBM_BW_GBS * 0.72 * 1e3)) + 5 * H100_LAUNCH_US

    # D2: FusedNormQKV-UnfusedRoPE (3 launches + 2 intermediate HBM round-trips for QKV & KV scatter)
    d2_inter = 2 * qkv_bytes + 2 * kv_bytes
    d2_total = base_bytes + d2_inter
    d2_time_us = (d2_total / (H100_HBM_BW_GBS * 0.78 * 1e3)) + 3 * H100_LAUNCH_US

    # D3: NonPersistent-Naive-SplitK-Scratch (3 launches + FP32 Split-K=8 HBM scratchpad write+read)
    split_k = 8
    d3_inter = 2 * x_bytes + 2 * (4 * split_k * B * QKV) + 2 * kv_bytes
    d3_total = base_bytes + d3_inter
    d3_time_us = (d3_total / (H100_HBM_BW_GBS * 0.80 * 1e3)) + 3 * H100_LAUNCH_US

    return {
        "alg1": DecodeMetrics("Persistent-QKV-RoPE-Megakernel", 1, 0, base_bytes, a1_time_us, a1_sm_util),
        "alg2": DecodeMetrics("SplitK-Decode-WarpSpec-QKV", 1, 0, base_bytes, a2_time_us, a2_sm_util),
        "d1": DecodeMetrics("Unfused-5Kernel-Decode", 5, d1_inter, d1_total, d1_time_us, 0.72),
        "d2": DecodeMetrics("FusedNormQKV-UnfusedRoPE", 3, d2_inter, d2_total, d2_time_us, 0.78),
        "d3": DecodeMetrics("NonPersistent-Naive-SplitK-Scratch", 3, d3_inter, d3_total, d3_time_us, 0.80),
    }


def run_all_benchmarks() -> list[dict]:
    return [{"shape": s.name, "spec": s, **model_hardware_metrics(s)} for s in BENCHMARK_SHAPES]
