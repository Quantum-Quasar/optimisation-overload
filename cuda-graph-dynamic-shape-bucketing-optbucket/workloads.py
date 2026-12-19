"""Deterministic variable batch-size and sequence-length workload distributions.

Supports:
1. Zipfian heavy-tailed batch/token distribution (small-B dense head, ultra-rare tail).
2. Bimodal RAG distribution (short decode peak + long RAG prefill chunk peak, both
   offset above powers of 2, paired with bimodal KV sequence lengths).
3. Uniform distribution over active token shapes.
4. Adversarial unimodal peak just above a power of 2 (B in [65, 68], breaks Pow2).
5. Small-B latency-critical decode (B in [1, 16], below eager launch crossover).
6. High-cardinality 2D (B, S) static-shape grid (N = 64 distinct shapes, breaks unbounded capture).
7. Small synthetic instances (N <= 16) for exact DP vs brute-force parity checks.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence


@dataclass(frozen=True)
class ShapeDistribution:
    """Discrete probability distribution over sorted active-token shapes."""

    name: str
    shapes: tuple[int, ...]         # Strictly increasing active token counts x_1 < ... < x_N
    probs: tuple[float, ...]        # Probability masses summing to 1.0
    mean_seq_lens: tuple[int, ...]  # Mean KV sequence length S per shape (for 2D/KV modeling)
    description: str

    def __post_init__(self) -> None:
        if len(self.shapes) == 0:
            raise ValueError("ShapeDistribution must be non-empty")
        if not (len(self.shapes) == len(self.probs) == len(self.mean_seq_lens)):
            raise ValueError("shapes, probs, mean_seq_lens must have identical length")
        if any(self.shapes[i] >= self.shapes[i + 1] for i in range(len(self.shapes) - 1)):
            raise ValueError("shapes must be strictly increasing")
        if abs(sum(self.probs) - 1.0) > 1e-9:
            raise ValueError(f"probs must sum to 1.0, got {sum(self.probs)}")

    @property
    def num_shapes(self) -> int:
        return len(self.shapes)

    def kv_context_tokens(self, idx: int) -> int:
        """Expected B * S KV-cache tokens read at shape index `idx`."""
        return self.shapes[idx] * self.mean_seq_lens[idx]


def _normalize(weights: Sequence[float]) -> tuple[float, ...]:
    total = float(sum(weights))
    if total <= 0.0:
        raise ValueError("Total weight must be positive")
    return tuple(w / total for w in weights)


def make_zipfian_distribution(
    max_tokens: int = 256,
    num_shapes: int = 64,
    skew: float = 1.45,
) -> ShapeDistribution:
    """Zipfian batch/token distribution: dense at small B, long ultra-rare tail."""
    # Include every integer 1..32, then spaced shapes up to max_tokens to reach num_shapes
    small = list(range(1, min(33, max_tokens + 1)))
    rem = num_shapes - len(small)
    if rem > 0:
        step = (max_tokens - 32) / float(rem)
        tail = [32 + max(1, int(round((i + 1) * step))) for i in range(rem)]
        shapes = sorted(set(small + tail))
    else:
        shapes = small[:num_shapes]

    weights = [1.0 / (float(rank + 1) ** skew) for rank in range(len(shapes))]
    probs = _normalize(weights)
    # Typical chat decode KV context ~1024-2048 tokens
    seq_lens = tuple(1024 + (s % 5) * 256 for s in shapes)
    return ShapeDistribution(
        name="zipfian",
        shapes=tuple(shapes),
        probs=probs,
        mean_seq_lens=seq_lens,
        description=f"Zipfian(s={skew}) over {len(shapes)} shapes in [1, {shapes[-1]}]",
    )


def make_bimodal_rag_distribution(max_tokens: int = 256) -> ShapeDistribution:
    """Bimodal RAG workload: decode peak just above 16 (17..22) + RAG peak just above 64 (66..76).

    Also includes small decode batches [1..16] and a rare long-context tail up to 256.
    Sequence lengths are bimodal: ~512 for short decode, ~8192 for RAG context chunks.
    """
    shapes = sorted(
        set(
            list(range(1, 25))
            + [28, 32, 40, 48, 56, 64]
            + list(range(65, 81))
            + [96, 112, 128, 160, 192, 224, max_tokens]
        )
    )
    weights: list[float] = []
    seq_lens: list[int] = []
    for x in shapes:
        # Peak 1: short decode cluster around B=19 (just above 2^4 = 16)
        p1 = 0.52 * math.exp(-0.5 * ((x - 19.0) / 2.0) ** 2)
        # Peak 2: RAG chunked-prefill cluster around B=70 (just above 2^6 = 64)
        p2 = 0.42 * math.exp(-0.5 * ((x - 70.0) / 3.2) ** 2)
        # Background & ultra-rare tail
        p_bg = 0.0008 if x <= 128 else 0.00025
        weights.append(p1 + p2 + p_bg)
        seq_lens.append(8192 if x >= 64 else 512)

    return ShapeDistribution(
        name="bimodal_rag",
        shapes=tuple(shapes),
        probs=_normalize(weights),
        mean_seq_lens=tuple(seq_lens),
        description="Bimodal RAG: decode peak B~19 (S=512) + RAG peak B~70 (S=8192) + rare tail to 256",
    )


def make_uniform_distribution(
    max_tokens: int = 256,
    num_shapes: int = 64,
) -> ShapeDistribution:
    """Uniform distribution over `num_shapes` evenly spaced token counts in [4, max_tokens]."""
    step = max(1, max_tokens // num_shapes)
    shapes = tuple(step * (i + 1) for i in range(num_shapes))
    probs = _normalize([1.0] * len(shapes))
    seq_lens = tuple(2048 for _ in shapes)
    return ShapeDistribution(
        name="uniform",
        shapes=shapes,
        probs=probs,
        mean_seq_lens=seq_lens,
        description=f"Uniform over {len(shapes)} shapes in [{shapes[0]}, {shapes[-1]}]",
    )


def make_adversarial_pow2_peak_distribution() -> ShapeDistribution:
    """Adversarial unimodal peak at B in [65, 68] (just above 2^6 = 64).

    Forces Power-of-2 bucketing to pad to 128 (~48-49% padding FLOP waste).
    """
    shapes = tuple([1, 2, 4, 8, 16, 32, 64, 65, 66, 67, 68, 96, 128, 192, 256])
    weights = []
    for x in shapes:
        if x == 65:
            weights.append(0.55)
        elif x == 66:
            weights.append(0.25)
        elif x in (67, 68):
            weights.append(0.08)
        else:
            weights.append(0.0036)
    seq_lens = tuple(1024 for _ in shapes)
    return ShapeDistribution(
        name="adversarial_pow2_peak",
        shapes=shapes,
        probs=_normalize(weights),
        mean_seq_lens=seq_lens,
        description="Unimodal peak at B=65..68 (just above 2^6=64) exposing Power-of-2 2x padding cliff",
    )


def make_small_batch_decode_distribution() -> ShapeDistribution:
    """Latency-critical small-batch decode (B in [1, 16], strictly below B_cross=40)."""
    shapes = tuple(range(1, 17))
    weights = [1.0 / (float(i + 1) ** 0.8) for i in range(len(shapes))]
    seq_lens = tuple(1024 for _ in shapes)
    return ShapeDistribution(
        name="small_batch_decode",
        shapes=shapes,
        probs=_normalize(weights),
        mean_seq_lens=seq_lens,
        description="Small-batch online decode B in [1, 16] (all below eager CPU launch wall B_cross=40)",
    )


def make_high_cardinality_2d_distribution() -> ShapeDistribution:
    """64 distinct shapes from an 8x8 (batch_size, seq_bucket) serving workload.

    Demonstrates HBM OOM for unbounded per-shape CUDA Graph capture (64 * 256 MB = 16 GB > 4 GB cap).
    """
    batch_grid = (1, 2, 4, 8, 16, 24, 32, 48)
    seq_grid = (256, 512, 1024, 2048, 4096, 6144, 8192, 12288)
    # Represent distinct 2D (B, S) effective active-token workloads in [1..256]
    # Ensure 64 strictly distinct shapes
    pairs: list[tuple[int, int, float]] = []
    for bi, b in enumerate(batch_grid):
        for si, s in enumerate(seq_grid):
            eff_tokens = b * 4 + si + 1
            w = 1.0 / ((bi + 1.0) ** 1.1 * (si + 1.0) ** 0.7)
            pairs.append((eff_tokens, s, w))
    pairs.sort(key=lambda t: t[0])
    # Deduplicate if needed while preserving 64 distinct shapes
    seen: set[int] = set()
    shapes: list[int] = []
    seq_lens: list[int] = []
    weights: list[float] = []
    for tok, s, w in pairs:
        while tok in seen:
            tok += 1
        seen.add(tok)
        shapes.append(tok)
        seq_lens.append(s)
        weights.append(w)

    return ShapeDistribution(
        name="high_cardinality_2d",
        shapes=tuple(shapes),
        probs=_normalize(weights),
        mean_seq_lens=tuple(seq_lens),
        description="64 distinct 2D (B, S) shapes (8 batch sizes x 8 sequence buckets)",
    )


def make_small_parity_distribution(
    num_shapes: int = 14,
    seed: int = 42,
) -> ShapeDistribution:
    """Deterministic small distribution (N <= 16) for exact DP vs brute-force parity."""
    rng = random.Random(seed)
    # Sample strictly increasing shapes in [1, 200]
    shapes = tuple(sorted(rng.sample(range(1, 201), num_shapes)))
    raw_weights = [rng.uniform(0.05, 5.0) / ((i + 1) ** 0.7) for i in range(num_shapes)]
    seq_lens = tuple(rng.choice([512, 1024, 2048, 4096]) for _ in range(num_shapes))
    return ShapeDistribution(
        name=f"small_parity_n{num_shapes}_s{seed}",
        shapes=shapes,
        probs=_normalize(raw_weights),
        mean_seq_lens=seq_lens,
        description=f"Deterministic parity test distribution (N={num_shapes}, seed={seed})",
    )
