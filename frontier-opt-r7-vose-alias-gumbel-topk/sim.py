"""
Frontier Algorithmic Optimization (Round 7):
Vose's Alias Method (O(1) Exact Categorical Sampling) & Quickselect / Gumbel-Top-K (O(V)).

Implements:
  1. Vose's Alias Method (O(V) build, O(1) exact categorical query)
  2. Inverse-CDF Binary Search (O(V) prefix sum, O(log V) query)
  3. Exact Top-K & Gumbel-Top-K via O(V) Quickselect (argpartition) vs O(V log V) full sort
  4. Exact algebraic probability reconstruction + Chi-square & TVD statistical parity
  5. Large-V (32K, 128K, 256K) wall-clock speedup & operation-count collapse benchmarks
  6. Adversarial / graveyard failure modes (M=1 build overhead, Gumbel log(0) NaN, unguarded drain)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class AliasTable:
    prob: np.ndarray   # float64[V] in [0, 1]
    alias: np.ndarray  # int64[V] in [0, V-1]


@dataclass(frozen=True)
class StatParityResult:
    method: str
    tvd: float
    chi2_per_dof: float
    max_exact_prob_err: float


@dataclass(frozen=True)
class QuerySpeedupRow:
    V: int
    M: int
    bsearch_ms: float
    vose_query_ms: float
    speedup: float
    bsearch_comps_per_draw: int
    vose_comps_per_draw: int
    comp_reduction_ratio: float


@dataclass(frozen=True)
class TopKSpeedupRow:
    V: int
    k: int
    full_sort_ms: float
    quickselect_ms: float
    speedup: float
    exact_match: bool
    full_sort_comps: int
    quickselect_comps: int
    comp_reduction_ratio: float


# ---------------------------------------------------------------------------
# 1. Vose's Alias Method (O(V) build, O(1) exact query)
# ---------------------------------------------------------------------------

def build_vose_alias(probs: np.ndarray, safe_drain: bool = True) -> AliasTable:
    """
    Vose's Alias Algorithm (1991) — numerically stable O(V) construction.
    Uses `(scaled[l] + scaled[s]) - 1.0` and drains both `large` and `small` queues.
    """
    V = probs.shape[0]
    scaled = np.asarray(probs, dtype=np.float64) * float(V)
    prob = np.zeros(V, dtype=np.float64)
    alias = np.arange(V, dtype=np.int64) if safe_drain else np.zeros(V, dtype=np.int64)

    small: List[int] = []
    large: List[int] = []
    for i in range(V):
        if scaled[i] < 1.0:
            small.append(i)
        else:
            large.append(i)

    while small and large:
        s = small.pop()
        l = large.pop()
        prob[s] = scaled[s]
        alias[s] = l
        scaled[l] = (scaled[l] + scaled[s]) - 1.0
        if scaled[l] < 1.0:
            small.append(l)
        else:
            large.append(l)

    while large:
        g = large.pop()
        prob[g] = 1.0
        alias[g] = g

    if safe_drain:
        while small:
            s = small.pop()
            prob[s] = 1.0
            alias[s] = s

    return AliasTable(prob=prob, alias=alias)


def sample_vose_alias(table: AliasTable, M: int, rng: np.random.Generator) -> np.ndarray:
    """O(1) exact categorical sampling per draw (1 uniform index + 1 coin-flip comparison)."""
    V = table.prob.shape[0]
    idx = rng.integers(0, V, size=M)
    u = rng.random(M)
    return np.where(u < table.prob[idx], idx, table.alias[idx])


def reconstruct_alias_probs(table: AliasTable) -> np.ndarray:
    """Exact algebraic probability mass implied by an AliasTable."""
    V = table.prob.shape[0]
    mass = table.prob.copy()
    inflow = 1.0 - table.prob
    np.add.at(mass, table.alias, inflow)
    return mass / float(V)


# ---------------------------------------------------------------------------
# 2. Inverse-CDF Binary Search Baseline (O(V) build, O(log V) query)
# ---------------------------------------------------------------------------

def build_cdf(probs: np.ndarray) -> np.ndarray:
    cdf = np.cumsum(probs, dtype=np.float64)
    cdf[-1] = 1.0
    return cdf


def sample_inverse_cdf(cdf: np.ndarray, M: int, rng: np.random.Generator) -> np.ndarray:
    """O(log V) binary-search categorical sampling per draw."""
    u = rng.random(M)
    return np.searchsorted(cdf, u, side="right").clip(0, cdf.shape[0] - 1)


# ---------------------------------------------------------------------------
# 3. O(V) Quickselect Top-K & Gumbel-Top-K vs O(V log V) Full Sort
# ---------------------------------------------------------------------------

def topk_full_sort(scores: np.ndarray, k: int) -> np.ndarray:
    """O(V log V) full descending sort returning top-k indices."""
    return np.argsort(-scores, kind="quicksort")[:k]


def topk_quickselect(scores: np.ndarray, k: int) -> np.ndarray:
    """
    O(V + k log k) exact Top-K selection via Introselect/Quickselect (`argpartition`)
    followed by sorting only the `k` selected elements.
    """
    cand = np.argpartition(-scores, k - 1)[:k]
    order = np.argsort(-scores[cand], kind="quicksort")
    return cand[order]


def gumbel_noise(shape: Tuple[int, ...], rng: np.random.Generator, safe: bool = True) -> np.ndarray:
    u = rng.random(shape, dtype=np.float64)
    if safe:
        u = np.clip(u, 1e-15, 1.0 - 1e-15)
    return -np.log(-np.log(u))


def gumbel_topk_quickselect(
    logits: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    """Exact without-replacement Plackett-Luce / Gumbel-Top-K sampling in O(V + k log k)."""
    perturbed = logits + gumbel_noise(logits.shape, rng, safe=True)
    return topk_quickselect(perturbed, k)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    ex = np.exp(shifted)
    return ex / np.sum(ex)


# ---------------------------------------------------------------------------
# 4. Statistical Parity & Speedup Benchmarks
# ---------------------------------------------------------------------------

def benchmark_statistical_parity(V: int = 256, M: int = 200_000, seed: int = 42) -> List[StatParityResult]:
    """Verify Chi-square and TVD parity of Vose Alias, Inverse-CDF, and Gumbel-Max."""
    rng = np.random.default_rng(seed)
    # Zipf-like LLM logit distribution with moderate temperature so all bins have healthy support
    ranks = np.arange(1, V + 1, dtype=np.float64)
    logits = -0.75 * np.log(ranks) + rng.normal(0.0, 0.25, size=V)
    probs = _softmax(logits)

    table = build_vose_alias(probs)
    recon = reconstruct_alias_probs(table)
    max_exact_err = float(np.max(np.abs(recon - probs)))
    cdf = build_cdf(probs)

    def eval_counts(name: str, draws: np.ndarray, exact_err: float) -> StatParityResult:
        counts = np.bincount(draws, minlength=V).astype(np.float64)
        emp = counts / float(M)
        tvd = 0.5 * float(np.sum(np.abs(emp - probs)))
        expected = probs * float(M)
        chi2 = float(np.sum((counts - expected) ** 2 / np.maximum(expected, 1e-12)))
        return StatParityResult(
            method=name,
            tvd=tvd,
            chi2_per_dof=chi2 / float(V - 1),
            max_exact_prob_err=exact_err,
        )

    draws_bsearch = sample_inverse_cdf(cdf, M, np.random.default_rng(seed + 1))
    draws_vose = sample_vose_alias(table, M, np.random.default_rng(seed + 2))

    # Gumbel-Max vectorized over batches of 10,000 for memory efficiency
    g_rng = np.random.default_rng(seed + 3)
    log_p = np.log(probs)
    draws_gumbel = np.empty(M, dtype=np.int64)
    batch = 10_000
    for start in range(0, M, batch):
        end = min(start + batch, M)
        g = gumbel_noise((end - start, V), g_rng, safe=True)
        draws_gumbel[start:end] = np.argmax(log_p[None, :] + g, axis=1)

    return [
        eval_counts("Inverse-CDF Binary Search", draws_bsearch, 0.0),
        eval_counts("Vose O(1) Alias Method", draws_vose, max_exact_err),
        eval_counts("Gumbel-Max (k=1)", draws_gumbel, 0.0),
    ]


def benchmark_query_speedup(
    vocab_sizes: Tuple[int, ...] = (32768, 131072, 262144),
    M: int = 100_000,
    seed: int = 42,
) -> List[QuerySpeedupRow]:
    rng = np.random.default_rng(seed)
    rows: List[QuerySpeedupRow] = []

    for V in vocab_sizes:
        logits = rng.standard_normal(V) * 2.0
        probs = _softmax(logits)
        table = build_vose_alias(probs)
        cdf = build_cdf(probs)

        # Warm-up
        sample_inverse_cdf(cdf, 1024, rng)
        sample_vose_alias(table, 1024, rng)

        repeats = 7
        tb_list, tv_list = [], []
        for _ in range(repeats):
            t0 = time.perf_counter()
            sample_inverse_cdf(cdf, M, rng)
            tb_list.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            sample_vose_alias(table, M, rng)
            tv_list.append((time.perf_counter() - t0) * 1000.0)

        t_bs = float(np.median(tb_list))
        t_vo = float(np.median(tv_list))
        logV = int(math.ceil(math.log2(V)))
        rows.append(
            QuerySpeedupRow(
                V=V,
                M=M,
                bsearch_ms=t_bs,
                vose_query_ms=t_vo,
                speedup=t_bs / max(t_vo, 1e-9),
                bsearch_comps_per_draw=logV,
                vose_comps_per_draw=1,
                comp_reduction_ratio=float(logV),
            )
        )
    return rows


def benchmark_topk_speedup(
    vocab_sizes: Tuple[int, ...] = (32768, 131072, 262144),
    k: int = 50,
    seed: int = 42,
) -> List[TopKSpeedupRow]:
    rng = np.random.default_rng(seed)
    rows: List[TopKSpeedupRow] = []

    for V in vocab_sizes:
        logits = rng.standard_normal(V) * 3.0
        perturbed = logits + gumbel_noise((V,), rng, safe=True)

        idx_sort = topk_full_sort(perturbed, k)
        idx_qs = topk_quickselect(perturbed, k)
        exact_match = bool(np.array_equal(idx_sort, idx_qs))

        repeats = 9 if V <= 131072 else 5
        ts_list, tq_list = [], []
        for _ in range(repeats):
            t0 = time.perf_counter()
            topk_full_sort(perturbed, k)
            ts_list.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            topk_quickselect(perturbed, k)
            tq_list.append((time.perf_counter() - t0) * 1000.0)

        t_sort = float(np.median(ts_list))
        t_qs = float(np.median(tq_list))
        logV = int(math.ceil(math.log2(V)))
        logk = int(math.ceil(math.log2(k)))
        full_comps = V * logV
        qs_comps = 2 * V + k * logk
        rows.append(
            TopKSpeedupRow(
                V=V,
                k=k,
                full_sort_ms=t_sort,
                quickselect_ms=t_qs,
                speedup=t_sort / max(t_qs, 1e-9),
                exact_match=exact_match,
                full_sort_comps=full_comps,
                quickselect_comps=qs_comps,
                comp_reduction_ratio=full_comps / float(qs_comps),
            )
        )
    return rows


def benchmark_adversarial(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    V = 131072
    probs = _softmax(rng.standard_normal(V) * 2.0)

    # (a) M = 1 single-draw Vose Alias build+query vs Inverse-CDF build+query
    t0 = time.perf_counter()
    tbl = build_vose_alias(probs)
    sample_vose_alias(tbl, 1, rng)
    vose_m1_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    cdf = build_cdf(probs)
    sample_inverse_cdf(cdf, 1, rng)
    bsearch_m1_ms = (time.perf_counter() - t0) * 1000.0

    # (b) Naive alias without `small` drain when sum(p) = 1 - 1e-4 (rounding drift)
    p_drift = np.full(100, (1.0 - 1e-4) / 100.0, dtype=np.float64)
    bad_tbl = build_vose_alias(p_drift, safe_drain=False)
    bad_mass_lost = float(np.max(np.abs(reconstruct_alias_probs(bad_tbl) - p_drift)))

    # (c) Unguarded Gumbel log(0) NaN corruption
    u_edge = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        g_unsafe = -np.log(-np.log(u_edge))
    unsafe_nonfinite_count = int(np.sum(~np.isfinite(g_unsafe)))

    return {
        "vose_m1_ms": vose_m1_ms,
        "bsearch_m1_ms": bsearch_m1_ms,
        "m1_slowdown_factor": vose_m1_ms / max(bsearch_m1_ms, 1e-9),
        "unsafe_drain_mass_lost": bad_mass_lost,
        "unsafe_gumbel_nonfinite": unsafe_nonfinite_count,
    }


def run_full_benchmark() -> Dict[str, object]:
    return {
        "parity": benchmark_statistical_parity(V=256, M=200_000, seed=42),
        "query_speedup": benchmark_query_speedup((32768, 131072, 262144), M=100_000, seed=42),
        "topk_speedup": benchmark_topk_speedup((32768, 131072, 262144), k=50, seed=42),
        "adversarial": benchmark_adversarial(seed=42),
    }


def main() -> None:
    rep = run_full_benchmark()
    print("=== Statistical Parity (V=256, M=200,000 draws) ===")
    for p in rep["parity"]:
        assert isinstance(p, StatParityResult)
        print(
            f"  {p.method:<26}: TVD={p.tvd:.5f}, chi2/dof={p.chi2_per_dof:.3f}, "
            f"exact_prob_err={p.max_exact_prob_err:.2e}"
        )

    print("\n=== Categorical Query Speedup: Vose O(1) vs Binary Search O(log V) (M=100,000) ===")
    print(f"{'V':>8} {'BSearch(ms)':>12} {'Vose(ms)':>10} {'Speedup':>9} {'Comps(BS/Vose)':>16}")
    for r in rep["query_speedup"]:
        assert isinstance(r, QuerySpeedupRow)
        print(
            f"{r.V:>8d} {r.bsearch_ms:>12.3f} {r.vose_query_ms:>10.3f} "
            f"{r.speedup:>8.2f}x {r.bsearch_comps_per_draw:>6d} / {r.vose_comps_per_draw:<2d} ({r.comp_reduction_ratio:.0f}x)"
        )

    print("\n=== Gumbel-Top-K Speedup: O(V) Quickselect vs O(V log V) Full Sort (k=50) ===")
    print(f"{'V':>8} {'Sort(ms)':>10} {'QSel(ms)':>10} {'Speedup':>9} {'Exact':>7} {'CompRatio':>10}")
    for r in rep["topk_speedup"]:
        assert isinstance(r, TopKSpeedupRow)
        print(
            f"{r.V:>8d} {r.full_sort_ms:>10.3f} {r.quickselect_ms:>10.3f} "
            f"{r.speedup:>8.2f}x {str(r.exact_match):>7} {r.comp_reduction_ratio:>9.2f}x"
        )

    adv = rep["adversarial"]
    print("\n=== Adversarial / Graveyard Regimes ===")
    print(
        f"  M=1 single-draw (V=131072): Vose build+1 = {adv['vose_m1_ms']:.2f} ms vs "
        f"BSearch build+1 = {adv['bsearch_m1_ms']:.2f} ms ({adv['m1_slowdown_factor']:.1f}x slower!)"
    )
    print(f"  Unsafe alias drain (sum(p)=1-1e-4, zero-init alias): max prob corruption = {adv['unsafe_drain_mass_lost']:.6f}")
    print(f"  Unsafe Gumbel U in {{0, 0.5, 1}}: non-finite outputs = {adv['unsafe_gumbel_nonfinite']}/3")


if __name__ == "__main__":
    main()
