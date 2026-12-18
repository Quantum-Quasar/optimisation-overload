"""Lightweight byte-level entropy model and Byte Latent Transformer (BLT)
dynamic & fixed-stride byte patchers.

Implements:
- `ByteEntropyModel`: fast deterministic interpolated variable-order n-gram
  byte language model (order 0..5) producing exact normalized distributions
  p(b_t | b_{<t}) and Shannon entropies H_t in [0, 8] bits.
- `FixedStridePatcher`: splits every P bytes unconditionally (P in {4, 6, 8}).
- `GlobalThresholdPatcher`: BLT Eq. 1 — starts new patch when H_t > theta_g.
- `MonotonicRelativePatcher`: BLT Eq. 2 — starts new patch when H_t - H_{t-1} > theta_r
  with optional max-patch cap P_max.
- `GuardedAdaptivePatcher`: hybrid monotonic + floor/cap guard (P_min, P_max)
  preventing high-entropy OOD collapse (P -> 1 on base64/hashes) while
  maintaining bounded patch size on ultra-low-entropy boilerplate.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


class ByteEntropyModel:
    """Deterministic interpolated Witten-Bell variable-order byte n-gram LM.

    Produces exact probability distributions over all 256 byte values with
    exact Shannon entropy H(b_t | b_{<t}) = -sum_v p(v) log2 p(v) in [0, 8].
    """

    def __init__(self, max_order: int = 4, alpha_unigram: float = 0.25):
        self.max_order = max_order
        self.alpha_unigram = alpha_unigram
        # counts[order][context_bytes] -> Counter({byte_val: count})
        self.counts: List[Dict[bytes, Counter[int]]] = [
            defaultdict(Counter) for _ in range(max_order + 1)
        ]
        self.totals: List[Dict[bytes, int]] = [
            defaultdict(int) for _ in range(max_order + 1)
        ]
        self.unigram_probs = np.full(256, 1.0 / 256.0, dtype=np.float64)
        self._trained = False

    def train(self, data: bytes) -> None:
        self.counts = [defaultdict(Counter) for _ in range(self.max_order + 1)]
        self.totals = [defaultdict(int) for _ in range(self.max_order + 1)]
        n = len(data)
        for i in range(n):
            b = data[i]
            for order in range(self.max_order + 1):
                if i < order:
                    continue
                ctx = data[i - order : i]
                self.counts[order][ctx][b] += 1
                self.totals[order][ctx] += 1

        # Precompute smoothed unigram distribution
        uni_counts = np.zeros(256, dtype=np.float64)
        for b, c in self.counts[0][b""].items():
            uni_counts[b] = float(c)
        uni_counts += self.alpha_unigram
        self.unigram_probs = uni_counts / uni_counts.sum()
        self._trained = True

    def next_byte_probs(self, context: bytes) -> np.ndarray:
        """Return exact probability vector of shape (256,) summing to 1.0."""
        assert self._trained, "ByteEntropyModel must be trained before inference."
        probs = self.unigram_probs.copy()
        max_k = min(self.max_order, len(context))
        for order in range(1, max_k + 1):
            ctx = context[-order:]
            total = self.totals[order].get(ctx, 0)
            if total == 0:
                continue
            ctr = self.counts[order][ctx]
            unique_types = len(ctr)
            # Witten-Bell interpolation weight: lambda = total / (total + unique_types)
            lam = total / (total + unique_types)
            probs *= 1.0 - lam
            inv_total = lam / total
            for b, c in ctr.items():
                probs[b] += c * inv_total
        # Enforce numerical normalization
        probs /= probs.sum()
        return probs

    def compute_entropies(self, data: bytes) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact next-byte Shannon entropy H_t (bits) and surprisal -log2 p(b_t)
        for every byte position t in [0, len(data))."""
        n = len(data)
        entropies = np.zeros(n, dtype=np.float64)
        surprisals = np.zeros(n, dtype=np.float64)
        for t in range(n):
            start = max(0, t - self.max_order)
            probs = self.next_byte_probs(data[start:t])
            nz = probs[probs > 0.0]
            entropies[t] = float(-np.sum(nz * np.log2(nz)))
            surprisals[t] = float(-np.log2(max(probs[data[t]], 1e-15)))
        return entropies, surprisals


@dataclass
class PatchingStats:
    name: str
    domain: str
    num_bytes: int
    num_patches: int
    mean_patch_bytes: float
    min_patch_bytes: int
    max_patch_bytes: int
    p95_patch_bytes: float
    mean_entropy_bits: float
    utf8_broken_patch_rate: float
    whitespace_waste_patches: int
    lossless_roundtrip: bool


def _is_valid_utf8(chunk: bytes) -> bool:
    try:
        chunk.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def _summarize_patches(
    name: str,
    domain: str,
    data: bytes,
    patches: List[bytes],
    entropies: np.ndarray,
) -> PatchingStats:
    reconstructed = b"".join(patches)
    lengths = np.array([len(p) for p in patches], dtype=np.int64)
    broken_utf8 = sum(1 for p in patches if not _is_valid_utf8(p))
    # Count patches that are purely ASCII whitespace (wasted global transformer steps)
    ws_only = sum(1 for p in patches if len(p.strip()) == 0)
    return PatchingStats(
        name=name,
        domain=domain,
        num_bytes=len(data),
        num_patches=len(patches),
        mean_patch_bytes=float(len(data) / max(1, len(patches))),
        min_patch_bytes=int(lengths.min()) if len(lengths) else 0,
        max_patch_bytes=int(lengths.max()) if len(lengths) else 0,
        p95_patch_bytes=float(np.percentile(lengths, 95)) if len(lengths) else 0.0,
        mean_entropy_bits=float(entropies.mean()) if len(entropies) else 0.0,
        utf8_broken_patch_rate=broken_utf8 / max(1, len(patches)),
        whitespace_waste_patches=ws_only,
        lossless_roundtrip=(reconstructed == data),
    )


def patch_fixed_stride(
    data: bytes, entropies: np.ndarray, stride: int, domain: str
) -> Tuple[List[bytes], PatchingStats]:
    patches = [data[i : i + stride] for i in range(0, len(data), stride)]
    return patches, _summarize_patches(
        f"FixedStride(P={stride})", domain, data, patches, entropies
    )


def patch_global_threshold(
    data: bytes,
    entropies: np.ndarray,
    theta_g: float,
    domain: str,
    max_patch: int = 32,
) -> Tuple[List[bytes], PatchingStats]:
    """BLT Global-Threshold Patching: start a new patch at t if H_t > theta_g
    or current patch reaches max_patch."""
    patches: List[bytes] = []
    if not data:
        return patches, _summarize_patches(
            f"BLT-Global(theta={theta_g})", domain, data, patches, entropies
        )
    start = 0
    for t in range(1, len(data)):
        if entropies[t] > theta_g or (t - start) >= max_patch:
            patches.append(data[start:t])
            start = t
    patches.append(data[start:])
    return patches, _summarize_patches(
        f"BLT-Global(theta={theta_g:.2f})", domain, data, patches, entropies
    )


def patch_monotonic_relative(
    data: bytes,
    entropies: np.ndarray,
    theta_r: float,
    domain: str,
    max_patch: int = 16,
    min_patch: int = 1,
) -> Tuple[List[bytes], PatchingStats]:
    """BLT Monotonic-Relative-Threshold Patching: start a new patch at t if
    (H_t - H_{t-1}) > theta_r (and current patch length >= min_patch) or
    current patch reaches max_patch."""
    patches: List[bytes] = []
    label = (
        f"BLT-Monotonic(dH={theta_r:.2f},max={max_patch})"
        if min_patch == 1
        else f"BLT-Guarded(dH={theta_r:.2f},min={min_patch},max={max_patch})"
    )
    if not data:
        return patches, _summarize_patches(label, domain, data, patches, entropies)
    start = 0
    for t in range(1, len(data)):
        delta_h = entropies[t] - entropies[t - 1]
        cur_len = t - start
        if (delta_h > theta_r and cur_len >= min_patch) or cur_len >= max_patch:
            patches.append(data[start:t])
            start = t
    patches.append(data[start:])
    return patches, _summarize_patches(label, domain, data, patches, entropies)
