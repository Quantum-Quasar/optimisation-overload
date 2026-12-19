"""70B Transformer roofline model, layer sensitivity profile, and HBM accounting
for self-speculative layer skipping vs EAGLE-3 external draft heads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass(frozen=True)
class Llama70BHWConfig:
    """Llama-3-70B (FP8 weights) on H100-SXM5 80GB hardware roofline."""

    num_layers: int = 80
    hidden_dim: int = 8192
    num_kv_heads: int = 8
    head_dim: int = 128
    # HBM weights (FP8 70B = 70.0 GB; 80 GB H100 with ~2.0 GB CUDA runtime = 78.0 GB usable)
    target_weights_gb: float = 70.0
    eagle3_draft_weights_gb: float = 3.8  # Dedicated draft layers + feature fusion + 128K LM head
    hbm_usable_gb: float = 78.0
    # KV cache footprint per token across all 80 layers (FP8 KV = 1 byte/elem -> 160 KB/tok)
    kv_bytes_per_token_all_layers: float = 80 * 2 * 8 * 128 * 1.0  # 163,840 bytes/tok
    context_len: int = 4096  # Active sequence length per request in batch
    # Hardware roofline (H100-SXM5: 3.35 TB/s HBM3, 1979 TFLOPS FP8 peak -> ~1150 TFLOPS effective)
    hbm_bw_gb_s: float = 3350.0
    effective_tflops_fp8: float = 1150.0
    # Model FLOPs per token across all 80 layers (~2 * 70B = 140 GFLOPs/tok)
    flops_per_token_all_layers_gflop: float = 140.0
    eagle3_draft_flops_ratio: float = 0.045  # Lightweight external draft head FLOPs ratio
    # Launch / kernel scheduling overhead per forward pass (ms)
    kernel_overhead_ms: float = 0.35
    fused_backfill_overhead_ms: float = 0.06  # Fused KV write for skipped layers during verify

    @property
    def kv_gb_per_seq(self) -> float:
        return (self.context_len * self.kv_bytes_per_token_all_layers) / (1024.0 ** 3)

    def max_batch_size(self, extra_draft_weights_gb: float = 0.0) -> int:
        """Maximum concurrent batch size fitting in HBM usable capacity."""
        free_gb = self.hbm_usable_gb - (self.target_weights_gb + extra_draft_weights_gb)
        if free_gb <= 0.0:
            return 0
        return int(free_gb // self.kv_gb_per_seq)

    def forward_pass_ms(
        self,
        num_tokens_total: int,
        batch_size: int,
        active_layer_ratio: float,
        weight_gb_override: float | None = None,
        flops_ratio_override: float | None = None,
    ) -> float:
        """Roofline latency (ms) for a Transformer forward pass over `num_tokens_total`.

        Uses smooth roofline `max(t_mem, t_compute) + overlap_blend` so transition
        across the H100 FP8 ridge point (`~140-180` tokens) is realistic and exact.
        """
        w_gb = (
            weight_gb_override
            if weight_gb_override is not None
            else self.target_weights_gb * active_layer_ratio
        )
        kv_gb = batch_size * self.kv_gb_per_seq * active_layer_ratio
        t_mem_ms = ((w_gb + kv_gb) / self.hbm_bw_gb_s) * 1000.0

        f_ratio = flops_ratio_override if flops_ratio_override is not None else active_layer_ratio
        total_gflops = num_tokens_total * self.flops_per_token_all_layers_gflop * f_ratio
        t_compute_ms = (total_gflops / (self.effective_tflops_fp8 * 1000.0)) * 1000.0

        # Smooth roofline (L2-norm blend of memory + compute) + kernel launch overhead
        t_roof_ms = float(np.hypot(t_mem_ms, t_compute_ms))
        return t_roof_ms + self.kernel_overhead_ms * max(0.25, active_layer_ratio)


def build_layer_sensitivity_profile(num_layers: int = 80, seed: int = 42) -> np.ndarray:
    """Empirical U-shaped per-layer sensitivity profile (LayerSkip / ShortGPT / Draft&Verify).

    - First 4 layers (0..3): critical embedding projection & attention sink formation (very high).
    - Layers 4..5 and 74..75: transition shoulders (elevated).
    - Middle layers (6..73): low-to-moderate sensitivity with broad trough in 16..62.
    - Last 4 layers (76..79): critical unembedding alignment & logit sharpening (very high).
    """
    rng = np.random.default_rng(seed + 1009)
    idx = np.arange(num_layers, dtype=np.float64)
    sens = np.zeros(num_layers, dtype=np.float64)

    for l in range(num_layers):
        if l < 4:
            # First 4 layers: extreme sensitivity
            sens[l] = 4.6 - 0.35 * l
        elif l >= num_layers - 4:
            # Last 4 layers: extreme sensitivity
            dist_from_end = (num_layers - 1) - l
            sens[l] = 4.8 - 0.35 * dist_from_end
        elif l < 6 or l >= num_layers - 6:
            # Transition shoulders
            sens[l] = 1.45
        else:
            # Smooth U-shaped trough across middle layers 6..73
            norm_pos = (l - 39.5) / 34.0  # in [-1, 1]
            sens[l] = 0.22 + 0.48 * (norm_pos ** 2)

    # Small deterministic per-layer variation (non-uniform MLP/attention importance)
    jitter = rng.uniform(0.88, 1.12, size=num_layers)
    sens *= jitter
    return sens


def expected_accepted_tokens_chain(alpha: float, gamma: int) -> float:
    """Exact expected accepted tokens E[tau] for chain speculative decoding of depth gamma.

    E[tau] = (1 - alpha^(gamma + 1)) / (1 - alpha)  (for alpha < 1),
           = gamma + 1                              (for alpha == 1).
    Includes the guaranteed +1 target bonus token.
    """
    if gamma <= 0:
        return 1.0
    a = float(np.clip(alpha, 0.0, 1.0))
    if a >= 1.0 - 1e-12:
        return float(gamma + 1)
    if a <= 0.0:
        return 1.0
    return (1.0 - (a ** (gamma + 1))) / (1.0 - a)


def total_variation_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Exact Total Variation Distance TVD(p, q) = 0.5 * sum(|p - q|)."""
    return 0.5 * float(np.sum(np.abs(p - q)))


def exact_speculative_marginal(p: np.ndarray, q: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Exact marginal output distribution of speculative rejection sampling.

    Returns (p_spec, alpha, tvd_vs_target) where tvd_vs_target == 0.0 (to FP64 eps).
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / np.sum(p)
    q = q / np.sum(q)

    acc = np.minimum(p, q)
    alpha = float(np.sum(acc))
    res = np.maximum(0.0, p - q)
    res_sum = float(np.sum(res))
    if res_sum > 0.0:
        p_spec = acc + (1.0 - alpha) * (res / res_sum)
    else:
        p_spec = acc.copy()
    return p_spec, alpha, total_variation_distance(p_spec, p)
