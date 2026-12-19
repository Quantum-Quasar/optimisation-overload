"""Per-layer spectral profiling and Fisher-weighted heterogeneous rank allocation (`SpecRank-KVComp`).

Models realistic multi-layer Transformer KV-cache singular-value decay:
  - Retrieval / induction layers (e.g., layers 2, 5, 7, 9 out of 12): slow singular-value decay,
    high effective rank (r* ~ 36-44 on d=128), high Fisher attention sensitivity.
  - Redundant / local-context layers (remaining 8 layers): rapid exponential singular-value decay,
    low effective rank (r ~ 8-14), low Fisher sensitivity.

Implements:
  - `allocate_uniform_ranks`: Uniform rank across all layers (Palu / EigenAttention uniform baseline).
  - `allocate_specrank_fisher_ranks`: Exact greedy marginal-gain Fisher-weighted spectral energy
    minimizer (optimal for decreasing singular values!) conserving total rank budget strictly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class LayerSpectrumProfile:
    """Measured per-layer singular-value spectrum and Fisher sensitivity weight."""

    layer_idx: int
    is_retrieval: bool
    fisher_weight: float
    singular_values_k: np.ndarray  # descending, length d_k_compress
    singular_values_v: np.ndarray  # descending, length d_v
    effective_rank_99: int         # smallest r capturing >=99% spectral energy of K


def compute_effective_rank(singular_values: np.ndarray, energy_threshold: float = 0.99) -> int:
    """Smallest rank r such that sum_{i<r} sigma_i^2 / sum sigma_i^2 >= energy_threshold."""
    sq = np.asarray(singular_values, dtype=np.float64) ** 2
    total = float(np.sum(sq))
    if total <= 0.0:
        return 1
    cum = np.cumsum(sq) / total
    idx = int(np.searchsorted(cum, energy_threshold))
    return min(len(sq), idx + 1)


def allocate_uniform_ranks(
    num_layers: int,
    total_rank_budget: int,
    min_rank: int = 2,
    max_rank: int = 128,
) -> list[int]:
    """Allocate uniform rank across all layers conserving `total_rank_budget`."""
    if total_rank_budget < num_layers * min_rank:
        raise ValueError(
            f"Budget {total_rank_budget} < num_layers * min_rank ({num_layers * min_rank})"
        )
    base = total_rank_budget // num_layers
    rem = total_rank_budget - base * num_layers
    ranks = [min(max_rank, base + (1 if i < rem else 0)) for i in range(num_layers)]
    return ranks


def allocate_specrank_fisher_ranks(
    profiles: Sequence[LayerSpectrumProfile],
    total_rank_budget: int,
    min_rank: int = 4,
    max_rank_k: int | None = None,
    use_k: bool = True,
) -> list[int]:
    """Exact optimal greedy marginal-gain allocator for Fisher-weighted spectral energy:

        min_{r_1,...,r_L}  sum_{l=1}^L w_l * sum_{i >= r_l} sigma_{l, i}^2
        subject to         sum_{l=1}^L r_l = total_rank_budget,  min_rank <= r_l <= max_rank.

    Because singular values sigma_{l, i} are monotonically non-increasing in i, the marginal
    objective reduction `w_l * sigma_{l, r_l}^2` is concave (diminishing returns), so greedy
    selection of the largest marginal Fisher-weighted singular value squared is globally optimal!
    """
    n_layers = len(profiles)
    if total_rank_budget < n_layers * min_rank:
        raise ValueError(
            f"Budget {total_rank_budget} < n_layers * min_rank ({n_layers * min_rank})"
        )

    spectra = [
        (p.singular_values_k if use_k else p.singular_values_v) ** 2
        for p in profiles
    ]
    caps = [
        min(len(sq), max_rank_k) if max_rank_k is not None else len(sq)
        for sq in spectra
    ]
    if total_rank_budget > sum(caps):
        raise ValueError(f"Budget {total_rank_budget} exceeds total max rank {sum(caps)}")

    ranks = [min_rank] * n_layers
    remaining = total_rank_budget - n_layers * min_rank

    # Greedy water-filling over concave marginal gains w_l * sigma_{l, r_l}^2
    for _ in range(remaining):
        best_l = -1
        best_gain = -1.0
        for l_idx, prof in enumerate(profiles):
            r = ranks[l_idx]
            if r >= caps[l_idx]:
                continue
            gain = prof.fisher_weight * float(spectra[l_idx][r])
            if gain > best_gain:
                best_gain = gain
                best_l = l_idx
        if best_l < 0:
            break
        ranks[best_l] += 1

    return ranks


def weighted_spectral_tail_error(
    profiles: Sequence[LayerSpectrumProfile],
    ranks: Sequence[int],
    use_k: bool = True,
) -> float:
    """Compute exact Fisher-weighted residual spectral energy sum_l w_l * sum_{i>=r_l} sigma_{l,i}^2."""
    total = 0.0
    for prof, r in zip(profiles, ranks):
        s = prof.singular_values_k if use_k else prof.singular_values_v
        total += prof.fisher_weight * float(np.sum(s[r:] ** 2))
    return total
