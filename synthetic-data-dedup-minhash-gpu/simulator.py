"""Simulator for GPU-Accelerated MinHash-LSH & Semantic Near-Deduplication at 10T-Token Scale.

Compares:
- Novel Algorithm 1 (`ExactBand-GPU-MinHashLSH`): Exact (b, r) optimizer minimizing
  false-positive rate under target recall floor and signature budget K_max, paired with
  O(M) linear pivot-chained GPU Union-Find for Zipfian mega-buckets.
- Novel Algorithm 2 (`Hybrid-MinHash-SimHash-Cascade`): Two-stage lexical MinHash-LSH +
  Charikar multi-table SimHash cascade catching paraphrased synthetic near-duplicates.
- Falsified Baseline F1: Exact O(N^2) all-pairs Jaccard comparison at 10T-token scale.
- Falsified Baseline F2: Uncapped-bucket naive MinHash-LSH (b=20, r=5, O(M^2) bucket pairs).
- Falsified Baseline F3: Pure lexical MinHash-only on paraphrased synthetic corpora.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np


def minhash_collision_prob(s: float, b: int, r: int) -> float:
    """Exact MinHash-LSH candidate collision probability: 1 - (1 - s^r)^b."""
    if not (0.0 <= s <= 1.0):
        raise ValueError(f"Jaccard similarity s={s} must be in [0, 1]")
    if b < 1 or r < 1:
        raise ValueError("b and r must be >= 1")
    return 1.0 - (1.0 - (s ** r)) ** b


def simhash_collision_prob(cos_sim: float, n_tables: int, bits_per_table: int) -> float:
    """Exact Charikar hyperplane SimHash collision probability: 1 - (1 - (1 - arccos(c)/pi)^m)^L."""
    c_clamped = max(-1.0, min(1.0, cos_sim))
    p_bit = 1.0 - math.acos(c_clamped) / math.pi
    return 1.0 - (1.0 - (p_bit ** bits_per_table)) ** n_tables


def optimize_minhash_bands(
    k_max: int = 128,
    s_dup: float = 0.85,
    s_bg: float = 0.30,
    min_recall: float = 0.95,
) -> Dict[str, float]:
    """Novel Algorithm 1a: Exact (b, r) search over b*r <= k_max minimizing FP rate subject to recall >= min_recall."""
    best = None
    for r in range(2, k_max + 1):
        b_max = k_max // r
        for b in range(1, b_max + 1):
            rec = minhash_collision_prob(s_dup, b, r)
            if rec >= min_recall:
                fp = minhash_collision_prob(s_bg, b, r)
                cand = (fp, b * r, -rec, b, r, rec)
                if best is None or cand < best:
                    best = cand
    assert best is not None, "No feasible (b, r) found under budget"
    fp, k_used, _, b_opt, r_opt, rec = best
    s_star = (1.0 / float(b_opt)) ** (1.0 / float(r_opt))
    return {
        "b_opt": float(b_opt),
        "r_opt": float(r_opt),
        "k_used": float(k_used),
        "s_threshold": s_star,
        "dup_recall": rec,
        "bg_fp_rate": fp,
    }


def union_find_components(n_nodes: int, edges: List[Tuple[int, int]]) -> List[int]:
    """Deterministic Union-Find returning canonical root per node."""
    parent = list(range(n_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            if ru < rv:
                parent[rv] = ru
            else:
                parent[ru] = rv
    return [find(i) for i in range(n_nodes)]


def verify_pivot_chaining_exact_parity(bucket_sizes: Tuple[int, ...] = (5, 20, 50)) -> Dict[str, float]:
    """Verify O(M) pivot-star edges yield 0 component mismatches vs O(M^2) all-pairs clique edges."""
    total_mismatches = 0
    for m in bucket_sizes:
        clique_edges = [(i, j) for i in range(m) for j in range(i + 1, m)]
        pivot_edges = [(0, i) for i in range(1, m)]
        comp_clique = union_find_components(m, clique_edges)
        comp_pivot = union_find_components(m, pivot_edges)
        total_mismatches += sum(1 for a, b in zip(comp_clique, comp_pivot) if a != b)

    # At realistic Zipfian boilerplate mega-bucket M = 10,000:
    m_mega = 10_000
    f2_clique_pairs = m_mega * (m_mega - 1) // 2
    algo1_pivot_edges = m_mega - 1
    return {
        "component_mismatches": float(total_mismatches),
        "mega_bucket_m": float(m_mega),
        "f2_mega_bucket_pairs": float(f2_clique_pairs),
        "algo1_mega_bucket_edges": float(algo1_pivot_edges),
        "mega_bucket_work_reduction_x": float(f2_clique_pairs) / float(algo1_pivot_edges),
    }


def model_10t_token_scale(
    n_tokens: float = 1e13,
    tokens_per_doc: float = 1000.0,
    b_opt: int = 8,
    r_opt: int = 16,
    gpu_hbm_bw_tb_s: float = 8.0,  # B200 HBM3e ~8 TB/s
    n_gpus: int = 64,
) -> Dict[str, float]:
    """Exact 10T-token (N = 10^10 docs) complexity and GPU bandwidth model."""
    n_docs = n_tokens / tokens_per_doc  # 1e10 docs
    # F1: Exact all-pairs comparison count = N*(N-1)/2
    f1_pairs = 0.5 * n_docs * (n_docs - 1.0)
    # Algo 1: b_opt radix-sort passes over N (hash_u64 + doc_id_u64 = 16 bytes/entry)
    # Plus signature generation (k_used * 8 bytes/doc)
    bytes_per_band_pass = n_docs * 16.0 * 2.0  # read + write
    algo1_total_bytes = float(b_opt) * bytes_per_band_pass
    fleet_bw_bytes_s = float(n_gpus) * gpu_hbm_bw_tb_s * 1e12
    algo1_radix_time_s = algo1_total_bytes / fleet_bw_bytes_s

    # Even if a GPU cluster did 10^15 pair comparisons/sec, F1 takes:
    f1_time_s_at_1peta_pairs_s = f1_pairs / 1e15
    work_reduction_x = f1_pairs / (float(b_opt) * n_docs)

    return {
        "n_docs_10t": n_docs,
        "f1_all_pairs": f1_pairs,
        "algo1_band_entries": float(b_opt) * n_docs,
        "algo1_vs_f1_work_reduction_x": work_reduction_x,
        "algo1_total_tb_scanned": algo1_total_bytes / 1e12,
        "algo1_64xb200_radix_time_s": algo1_radix_time_s,
        "f1_time_days_at_1peta_pairs_s": f1_time_s_at_1peta_pairs_s / 86400.0,
    }


def simulate_hybrid_cascade_corpus(
    n_pairs: int = 2000,
    b_opt: int = 8,
    r_opt: int = 16,
    simhash_tables: int = 32,
    simhash_bits: int = 16,
    seed: int = 42,
) -> Dict[str, float]:
    """Monte Carlo simulation of Novel Algo 2 (`Hybrid-MinHash-SimHash-Cascade`) vs F3 (Lexical-Only).

    Evaluates three synthetic pair classes:
    1. Lexical near-duplicates: Jaccard s = 0.85, cosine = 0.90
    2. Semantic paraphrases (synthetic rewrites): Jaccard s = 0.25, cosine = 0.94
    3. Unrelated background pairs: Jaccard s = 0.20, cosine = 0.25
    """
    rng = np.random.default_rng(seed)

    def _mc_minhash_hit(s: float, b: int, r: int, n: int) -> float:
        # Each hash matches independently with prob s; band matches iff all r hashes match
        band_hits = rng.random(size=(n, b, r)) < s
        any_band = np.any(np.all(band_hits, axis=2), axis=1)
        return float(np.mean(any_band))

    def _mc_simhash_hit(cos_sim: float, n_t: int, bits: int, n: int) -> float:
        p_bit = 1.0 - math.acos(cos_sim) / math.pi
        tbl_hits = rng.random(size=(n, n_t, bits)) < p_bit
        any_tbl = np.any(np.all(tbl_hits, axis=2), axis=1)
        return float(np.mean(any_tbl))

    # Analytical exact probabilities
    lex_rec_exact = minhash_collision_prob(0.85, b_opt, r_opt)
    f3_sem_rec_exact = minhash_collision_prob(0.25, b_opt, r_opt)
    sim_sem_rec_exact = simhash_collision_prob(0.94, simhash_tables, simhash_bits)
    hybrid_sem_rec_exact = 1.0 - (1.0 - f3_sem_rec_exact) * (1.0 - sim_sem_rec_exact)
    sim_bg_fp_exact = simhash_collision_prob(0.25, simhash_tables, simhash_bits)
    lex_bg_fp_exact = minhash_collision_prob(0.20, b_opt, r_opt)
    hybrid_bg_fp_exact = 1.0 - (1.0 - lex_bg_fp_exact) * (1.0 - sim_bg_fp_exact)

    # Empirical Monte Carlo check
    mc_lex_rec = _mc_minhash_hit(0.85, b_opt, r_opt, n_pairs)
    mc_f3_sem_rec = _mc_minhash_hit(0.25, b_opt, r_opt, n_pairs)
    mc_sim_sem_rec = _mc_simhash_hit(0.94, simhash_tables, simhash_bits, n_pairs)
    mc_hybrid_sem_rec = 1.0 - (1.0 - mc_f3_sem_rec) * (1.0 - mc_sim_sem_rec)

    return {
        "lexical_dup_recall_exact": lex_rec_exact,
        "lexical_dup_recall_mc": mc_lex_rec,
        "f3_lexical_only_semantic_recall_exact": f3_sem_rec_exact,
        "f3_lexical_only_semantic_recall_mc": mc_f3_sem_rec,
        "algo2_hybrid_semantic_recall_exact": hybrid_sem_rec_exact,
        "algo2_hybrid_semantic_recall_mc": mc_hybrid_sem_rec,
        "algo2_hybrid_bg_fp_exact": hybrid_bg_fp_exact,
        "semantic_recall_gain_x": hybrid_sem_rec_exact / max(f3_sem_rec_exact, 1e-12),
    }


def run_full_benchmark() -> Dict[str, object]:
    """Run deterministic end-to-end benchmark for Lab 3."""
    opt = optimize_minhash_bands(k_max=128, s_dup=0.85, s_bg=0.30, min_recall=0.95)
    b_opt = int(opt["b_opt"])
    r_opt = int(opt["r_opt"])

    # F2 baseline: naive (b=20, r=5)
    f2_fp = minhash_collision_prob(0.30, 20, 5)
    f2_rec = minhash_collision_prob(0.85, 20, 5)

    pivot = verify_pivot_chaining_exact_parity()
    scale = model_10t_token_scale(b_opt=b_opt, r_opt=r_opt)
    hybrid = simulate_hybrid_cascade_corpus(n_pairs=2000, b_opt=b_opt, r_opt=r_opt, seed=42)

    return {
        "algo1_band_opt": opt,
        "f2_naive_b20_r5_bg_fp": f2_fp,
        "f2_naive_b20_r5_dup_recall": f2_rec,
        "algo1_vs_f2_fp_reduction_x": f2_fp / max(opt["bg_fp_rate"], 1e-15),
        "pivot_chaining": pivot,
        "scale_10t": scale,
        "hybrid_cascade": hybrid,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_full_benchmark(), indent=2))
