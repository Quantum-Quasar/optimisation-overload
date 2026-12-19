"""Long-context KV-cache model, KIVI INT2/FP16 memory accounting, and workload generator.

Models a 70B-class GQA target model (Llama-3-70B geometry) paired with an EAGLE-3 /
Sequoia tree draft model on an H100-SXM5 GPU across 16K..256K context lengths.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ModelHWConfig:
    """Hardware and model geometry parameters (H100-SXM5 + 70B GQA + EAGLE-3/Sequoia)."""

    num_layers: int = 80
    num_kv_heads: int = 8
    head_dim: int = 128
    page_size: int = 64  # Quest / PagedAttention page size in tokens
    fp16_bytes_per_elem: float = 2.0
    # KIVI INT2 (per-channel K, per-token V, group_size=64):
    # 2 bits payload + (16-bit scale + 16-bit zero-point) / 64 = 2.5 bits/elem.
    # Conservative 3.0 bits/elem upper bound includes page-table & parity metadata.
    kivi_int2_bits_per_elem: float = 2.5
    kivi_meta_bits_per_elem: float = 0.5  # total 3.0 bits/elem = 0.375 bytes/elem
    # Hardware roofline (H100-SXM5 80GB HBM3, INT4/FP8-weighted 70B serving)
    hbm_bw_gb_s: float = 3350.0
    hbm_capacity_gb: float = 80.0
    target_weights_gb: float = 35.0  # INT4/FP8 quantized 70B weights
    draft_weights_gb: float = 2.4    # EAGLE-3 multi-layer / 1.5B-class draft head
    draft_kv_layer_ratio: float = 0.10  # Draft attends over 8 lightweight KV layers
    base_verify_compute_ms: float = 0.60
    per_tree_token_compute_ms: float = 0.068  # Tree attention + FFN across K=64 nodes
    base_draft_step_ms: float = 0.88          # Sequential draft step + tree expansion
    eviction_log_sync_ms: float = 0.05        # Compact bitmask delta-log sync target -> draft

    @property
    def elems_per_token(self) -> int:
        """Total K+V scalar elements per token across all layers and KV heads."""
        return self.num_layers * 2 * self.num_kv_heads * self.head_dim

    @property
    def fp16_bytes_per_token(self) -> float:
        return self.elems_per_token * self.fp16_bytes_per_elem

    @property
    def kivi_bytes_per_token(self) -> float:
        total_bits = self.kivi_int2_bits_per_elem + self.kivi_meta_bits_per_elem
        return self.elems_per_token * (total_bits / 8.0)

    def kv_memory_gb(self, fp16_tokens: int, kivi_tokens: int = 0) -> float:
        """Exact KV-cache HBM footprint in GB (binary 1024^3)."""
        total_bytes = (
            fp16_tokens * self.fp16_bytes_per_token
            + kivi_tokens * self.kivi_bytes_per_token
        )
        return total_bytes / (1024.0 ** 3)

    def memory_savings_ratio(
        self, context_len: int, fp16_tokens: int, kivi_tokens: int = 0
    ) -> float:
        """Ratio of Full-FP16 KV memory to hybrid compressed KV memory."""
        full_gb = self.kv_memory_gb(context_len, 0)
        comp_gb = self.kv_memory_gb(fp16_tokens, kivi_tokens)
        if comp_gb <= 0.0:
            return float("inf")
        return full_gb / comp_gb


@dataclass
class LongContextWorkload:
    """Synthetic long-context KV page structure with sinks, needles, and heavy hitters."""

    context_len: int
    page_size: int
    num_pages: int
    sink_pages: np.ndarray        # bool mask [num_pages]
    needle_pages: np.ndarray      # bool mask [num_pages]
    recent_pages: np.ndarray      # bool mask [num_pages]
    outlier_pages: np.ndarray     # bool mask [num_pages] (high-kurtosis K channels)
    target_importance: np.ndarray # normalized true attention mass [num_pages], sum=1
    draft_importance: np.ndarray  # draft model's noisy attention estimate [num_pages], sum=1
    base_vocab_size: int = 64
    seed: int = 42

    @property
    def num_sink_pages(self) -> int:
        return int(np.sum(self.sink_pages))

    @property
    def num_needle_pages(self) -> int:
        return int(np.sum(self.needle_pages))

    @property
    def num_recent_pages(self) -> int:
        return int(np.sum(self.recent_pages))

    @property
    def min_critical_pages(self) -> int:
        """Minimum pages required to hold all sinks + needles + recent window."""
        union = self.sink_pages | self.needle_pages | self.recent_pages
        return int(np.sum(union))


def generate_long_context_workload(
    context_len: int,
    page_size: int = 64,
    num_sink_pages: int = 2,
    num_needle_pages: int = 8,
    num_recent_pages: int = 16,
    outlier_fraction: float = 0.14,
    draft_rank_noise: float = 2.45,
    seed: int = 42,
) -> LongContextWorkload:
    """Generate a deterministic long-context attention/KV page workload.

    Models empirical long-context retrieval/reasoning attention:
    - Attention sinks (first `num_sink_pages` pages) carry 18% of mass.
    - Planted long-range needles (`num_needle_pages` pages across middle prefix)
      carry 36% of mass and drive entity/fact continuations.
    - Recent sliding window (`num_recent_pages` pages) carries 22% of mass.
    - Remaining prefix follows a Zipfian heavy-hitter distribution (24% mass).
    - Draft model has realistic head-pattern mismatch (`draft_rank_noise`) and
      weaker long-range needle resolution, causing independent eviction to diverge.
    """
    rng = np.random.default_rng(seed + context_len)
    num_pages = max(num_sink_pages + num_needle_pages + num_recent_pages + 8, context_len // page_size)

    sink_pages = np.zeros(num_pages, dtype=bool)
    sink_pages[:num_sink_pages] = True

    recent_pages = np.zeros(num_pages, dtype=bool)
    recent_pages[num_pages - num_recent_pages :] = True

    mid_start = num_sink_pages + 2
    mid_end = num_pages - num_recent_pages - 2
    needle_indices = np.linspace(mid_start, mid_end, num_needle_pages, dtype=int)
    needle_pages = np.zeros(num_pages, dtype=bool)
    needle_pages[needle_indices] = True

    target_mass = np.zeros(num_pages, dtype=np.float64)

    # Sinks: 0.18 total
    target_mass[sink_pages] = 0.18 / num_sink_pages

    # Needles: 0.36 total (each needle ~0.041..0.049, strictly above Zipf background)
    needle_weights = rng.uniform(0.92, 1.08, size=num_needle_pages)
    needle_weights /= needle_weights.sum()
    target_mass[needle_pages] = 0.36 * needle_weights

    # Recent window: 0.22 total with recency decay
    rec_weights = np.exp(np.linspace(-1.4, 0.0, num_recent_pages))
    rec_weights /= rec_weights.sum()
    target_mass[recent_pages] = 0.22 * rec_weights

    # Background / heavy hitters: Zipfian power-law (0.24 total, max page < min needle)
    bg_mask = ~(sink_pages | needle_pages | recent_pages)
    n_bg = int(np.sum(bg_mask))
    ranks = np.arange(1, n_bg + 1, dtype=np.float64)
    zipf = 1.0 / (ranks ** 0.90)
    rng.shuffle(zipf)
    zipf /= zipf.sum()
    target_mass[bg_mask] = 0.24 * zipf
    target_mass /= target_mass.sum()

    # Draft attention importance: shallower draft head preserves sinks & recent,
    # but suffers head-pattern divergence on distant needles & mid-context heavy hitters.
    log_t = np.log(np.clip(target_mass, 1e-12, 1.0))
    noise = rng.normal(0.0, draft_rank_noise, size=num_pages)
    noise[sink_pages] *= 0.15
    noise[recent_pages] *= 0.20
    needle_bias = np.zeros(num_pages, dtype=np.float64)
    needle_bias[needle_pages] = -3.8 * (draft_rank_noise / 2.45)
    draft_logits = log_t + noise + needle_bias
    draft_logits -= np.max(draft_logits)
    draft_mass = np.exp(draft_logits)
    draft_mass /= draft_mass.sum()

    # High-kurtosis outlier pages (sensitive to unguarded INT2 quantization)
    outlier_pages = rng.random(num_pages) < outlier_fraction
    outlier_pages[sink_pages] = True
    outlier_pages[needle_indices] = True

    return LongContextWorkload(
        context_len=context_len,
        page_size=page_size,
        num_pages=num_pages,
        sink_pages=sink_pages,
        needle_pages=needle_pages,
        recent_pages=recent_pages,
        outlier_pages=outlier_pages,
        target_importance=target_mass,
        draft_importance=draft_mass,
        seed=seed,
    )


def jaccard_overlap(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Exact Jaccard overlap J(A, B) = |A ∩ B| / |A ∪ B|."""
    inter = int(np.sum(mask_a & mask_b))
    union = int(np.sum(mask_a | mask_b))
    if union == 0:
        return 1.0
    return inter / union
