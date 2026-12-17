"""End-to-end deterministic benchmark suite for RaBitQ, IVF-PQ, MRL, Seismic, and MUVERA.

Run:
    python3 rabitq-seismic-retrieval/benchmark.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Callable, Dict, List, Tuple

import numpy as np

# Ensure local imports work regardless of current working directory
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from baselines_dense import IVFPQIndex, MRLRetriever, UnrotatedBinaryIndex
from muvera import ExactMaxSimIndex, MuveraFDEIndex
from rabitq import RaBitQIndex, audit_rabitq_bounds
from seismic import SeismicIndex, SparseBruteForce, WANDIndex
from workloads import (
    exact_topk_dense,
    generate_anisotropic_dense,
    generate_mrl_workload,
    generate_multivector_workload,
    generate_splade_sparse_workload,
    recall_at_k,
)


def _measure_queries(fn_per_query: Callable[[int], np.ndarray], n_queries: int) -> Tuple[np.ndarray, Dict[str, float]]:
    """Run per-query search function, returning (indices, {p50_ms, p99_ms, qps})."""
    latencies_ms: List[float] = []
    results: List[np.ndarray] = []
    t_total0 = time.perf_counter()
    for qi in range(n_queries):
        t0 = time.perf_counter()
        res = fn_per_query(qi)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
        results.append(res)
    total_s = time.perf_counter() - t_total0
    arr = np.vstack(results)
    lat = np.array(latencies_ms, dtype=np.float64)
    return arr, {
        "p50_ms": float(np.percentile(lat, 50)),
        "p99_ms": float(np.percentile(lat, 99)),
        "qps": float(n_queries / max(total_s, 1e-9)),
    }


def run_dense_benchmark() -> Dict[str, object]:
    """Benchmark 1: Anisotropic Dense Retrieval (D=768, N=10,000, Q=150)."""
    wl = generate_anisotropic_dense(n_docs=10000, n_queries=150, dim=768, n_clusters=64, top_k=10, seed=42)
    docs, queries, gt = wl.docs, wl.queries, wl.gt_indices
    n_q = queries.shape[0]

    # Compute mean pairwise cosine to verify strong anisotropy
    rng = np.random.default_rng(0)
    samp = docs[rng.choice(len(docs), size=500, replace=False)]
    cos_mat = samp @ samp.T
    mean_pairwise_cos = float((cos_mat.sum() - len(samp)) / (len(samp) * (len(samp) - 1)))

    results: Dict[str, object] = {
        "workload": {
            "n_docs": int(docs.shape[0]),
            "n_queries": int(n_q),
            "dim": int(docs.shape[1]),
            "mean_pairwise_cosine": round(mean_pairwise_cos, 4),
            "fp32_bytes_per_doc": int(docs.shape[1] * 4),
        },
        "methods": {},
        "rabitq_bound_audits": {},
        "rotation_overhead_ablation": {},
    }

    # 1. Exact FP32 Brute-Force
    idx_bf, lat_bf = _measure_queries(
        lambda qi: exact_topk_dense(docs, queries[qi : qi + 1], k=10)[0], n_q
    )
    results["methods"]["exact_fp32_bf"] = {
        "recall_at_10": recall_at_k(idx_bf, gt, 10),
        "bytes_per_doc": float(docs.shape[1] * 4),
        **lat_bf,
    }

    # 2. [NOT PROMISING] Unrotated 1-bit Binary Quantization (uncentered & centered)
    bq_raw = UnrotatedBinaryIndex(centered=False).fit(docs)
    idx_bq_raw, lat_bq_raw = _measure_queries(lambda qi: bq_raw.search(queries[qi : qi + 1], k=10), n_q)
    results["methods"]["unrotated_1bit_bq_raw"] = {
        "recall_at_10": recall_at_k(idx_bq_raw, gt, 10),
        "bytes_per_doc": bq_raw.bytes_per_doc(),
        "sign_collision_rate": round(bq_raw.sign_collision_rate(), 4),
        **lat_bq_raw,
    }

    bq_cent = UnrotatedBinaryIndex(centered=True).fit(docs)
    idx_bq_cent, lat_bq_cent = _measure_queries(lambda qi: bq_cent.search(queries[qi : qi + 1], k=10), n_q)
    results["methods"]["unrotated_1bit_bq_centered"] = {
        "recall_at_10": recall_at_k(idx_bq_cent, gt, 10),
        "bytes_per_doc": bq_cent.bytes_per_doc(),
        "sign_collision_rate": round(bq_cent.sign_collision_rate(), 4),
        **lat_bq_cent,
    }

    # 3. RaBitQ 1-bit (Dense Haar rotation): pure 1-bit, FastScan uint8 LUT, and +FP32 rerank@100
    rq1 = RaBitQIndex(bits=1, rotation_mode="dense", seed=123).fit(docs)
    idx_rq1, lat_rq1 = _measure_queries(
        lambda qi: rq1.search(queries[qi : qi + 1], k=10, quantized_lut=False)[0], n_q
    )
    results["methods"]["rabitq_1bit_pure"] = {
        "recall_at_10": recall_at_k(idx_rq1, gt, 10),
        "bytes_per_doc": rq1.bytes_per_doc(),
        "compression_vs_fp32": round(3072.0 / rq1.bytes_per_doc(), 2),
        **lat_rq1,
    }

    idx_rq1_fs, lat_rq1_fs = _measure_queries(
        lambda qi: rq1.search(queries[qi : qi + 1], k=10, quantized_lut=True)[0], n_q
    )
    results["methods"]["rabitq_1bit_fastscan_u8"] = {
        "recall_at_10": recall_at_k(idx_rq1_fs, gt, 10),
        "bytes_per_doc": rq1.bytes_per_doc(),
        **lat_rq1_fs,
    }

    idx_rq1_rr, lat_rq1_rr = _measure_queries(
        lambda qi: rq1.search(queries[qi : qi + 1], k=10, rerank_k=100, raw_docs=docs, quantized_lut=True)[0],
        n_q,
    )
    results["methods"]["rabitq_1bit_fastscan_rerank100_fp32"] = {
        "recall_at_10": recall_at_k(idx_rq1_rr, gt, 10),
        "bytes_per_doc": rq1.bytes_per_doc(),
        **lat_rq1_rr,
    }

    # 4. Extended Multi-Bit RaBitQ (2-bit and 4-bit) with MSB-first progressive refinement (zero FP32 touch!)
    rq2 = RaBitQIndex(bits=2, rotation_mode="dense", seed=123).fit(docs)
    idx_rq2_prog, lat_rq2_prog = _measure_queries(
        lambda qi: rq2.search(queries[qi : qi + 1], k=10, rerank_k=150, progressive_msb=True)[0], n_q
    )
    results["methods"]["rabitq_2bit_msb_progressive_r150"] = {
        "recall_at_10": recall_at_k(idx_rq2_prog, gt, 10),
        "bytes_per_doc": rq2.bytes_per_doc(),
        "compression_vs_fp32": round(3072.0 / rq2.bytes_per_doc(), 2),
        **lat_rq2_prog,
    }

    rq4 = RaBitQIndex(bits=4, rotation_mode="dense", seed=123).fit(docs)
    idx_rq4_prog, lat_rq4_prog = _measure_queries(
        lambda qi: rq4.search(queries[qi : qi + 1], k=10, rerank_k=150, progressive_msb=True)[0], n_q
    )
    results["methods"]["rabitq_4bit_msb_progressive_r150"] = {
        "recall_at_10": recall_at_k(idx_rq4_prog, gt, 10),
        "bytes_per_doc": rq4.bytes_per_doc(),
        "compression_vs_fp32": round(3072.0 / rq4.bytes_per_doc(), 2),
        **lat_rq4_prog,
    }

    # 5. Structured Hadamard O(D log D) RaBitQ 4-bit
    rq4_had = RaBitQIndex(bits=4, rotation_mode="hadamard", seed=123).fit(docs)
    idx_rq4_had, lat_rq4_had = _measure_queries(
        lambda qi: rq4_had.search(queries[qi : qi + 1], k=10, rerank_k=150, progressive_msb=True)[0], n_q
    )
    results["methods"]["rabitq_4bit_hadamard_msb_r150"] = {
        "recall_at_10": recall_at_k(idx_rq4_had, gt, 10),
        "bytes_per_doc": rq4_had.bytes_per_doc(),
        **lat_rq4_had,
    }

    # Rotation preprocessing latency ablation (Dense O(D^2) vs Hadamard O(D log D))
    t0 = time.perf_counter()
    for qi in range(n_q):
        rq1.rot.transform(queries[qi])
    dense_rot_us = (time.perf_counter() - t0) * 1e6 / n_q

    t0 = time.perf_counter()
    for qi in range(n_q):
        rq4_had.rot.transform(queries[qi])
    had_rot_us = (time.perf_counter() - t0) * 1e6 / n_q
    results["rotation_overhead_ablation"] = {
        "dense_orthogonal_us_per_query": round(dense_rot_us, 2),
        "structured_hadamard_us_per_query": round(had_rot_us, 2),
    }

    # 6. IVF-PQ Baselines (4-bit and 8-bit subspaces, M=96)
    ivfpq4 = IVFPQIndex(n_lists=64, n_subspaces=96, subspace_bits=4, seed=77).fit(docs)
    idx_pq4, lat_pq4 = _measure_queries(lambda qi: ivfpq4.search(queries[qi : qi + 1], k=10, nprobe=12), n_q)
    results["methods"]["ivfpq_4bit_M96_nprobe12"] = {
        "recall_at_10": recall_at_k(idx_pq4, gt, 10),
        "bytes_per_doc": ivfpq4.bytes_per_doc(),
        "compression_vs_fp32": round(3072.0 / ivfpq4.bytes_per_doc(), 2),
        **lat_pq4,
    }

    ivfpq8 = IVFPQIndex(n_lists=64, n_subspaces=96, subspace_bits=8, seed=77).fit(docs)
    idx_pq8, lat_pq8 = _measure_queries(lambda qi: ivfpq8.search(queries[qi : qi + 1], k=10, nprobe=12), n_q)
    results["methods"]["ivfpq_8bit_M96_nprobe12"] = {
        "recall_at_10": recall_at_k(idx_pq8, gt, 10),
        "bytes_per_doc": ivfpq8.bytes_per_doc(),
        "compression_vs_fp32": round(3072.0 / ivfpq8.bytes_per_doc(), 2),
        **lat_pq8,
    }

    # 7. Rigorous RaBitQ mathematical unbiasedness & error-bound coverage audit
    results["rabitq_bound_audits"]["1bit_dense"] = audit_rabitq_bounds(rq1, docs, queries, max_queries=50)
    results["rabitq_bound_audits"]["2bit_dense"] = audit_rabitq_bounds(rq2, docs, queries, max_queries=50)
    results["rabitq_bound_audits"]["4bit_dense"] = audit_rabitq_bounds(rq4, docs, queries, max_queries=50)

    return results


def run_mrl_benchmark() -> Dict[str, object]:
    """Benchmark 2: Matryoshka (MRL) prefix truncation vs binary/FP32 rescoring on head & tail queries."""
    wl = generate_mrl_workload(n_docs=10000, n_head_queries=150, n_tail_queries=100, dim=768, seed=43)
    res: Dict[str, object] = {"methods": {}}

    for pref_d in (64, 128, 256):
        mrl = MRLRetriever(prefix_dim=pref_d).fit(wl.docs)

        # Naive prefix truncation (no rescoring)
        h_idx, h_lat = _measure_queries(
            lambda qi, m=mrl: m.search(wl.head_queries[qi : qi + 1], k=10, rescore_mode="none"),
            len(wl.head_queries),
        )
        t_idx, _ = _measure_queries(
            lambda qi, m=mrl: m.search(wl.tail_queries[qi : qi + 1], k=10, rescore_mode="none"),
            len(wl.tail_queries),
        )
        res["methods"][f"mrl_d{pref_d}_naive_no_rescore"] = {
            "head_recall_at_10": recall_at_k(h_idx, wl.head_gt, 10),
            "tail_recall_at_10": recall_at_k(t_idx, wl.tail_gt, 10),
            "bytes_per_doc": mrl.bytes_per_doc("none"),
            **h_lat,
        }

        if pref_d == 128:
            # MRL d=128 + full-dim 1-bit binary rescoring (shortlist 150)
            hb_idx, hb_lat = _measure_queries(
                lambda qi, m=mrl: m.search(wl.head_queries[qi : qi + 1], k=10, rescore_mode="binary", shortlist_k=150),
                len(wl.head_queries),
            )
            tb_idx, _ = _measure_queries(
                lambda qi, m=mrl: m.search(wl.tail_queries[qi : qi + 1], k=10, rescore_mode="binary", shortlist_k=150),
                len(wl.tail_queries),
            )
            res["methods"]["mrl_d128_binary_rescore_r150"] = {
                "head_recall_at_10": recall_at_k(hb_idx, wl.head_gt, 10),
                "tail_recall_at_10": recall_at_k(tb_idx, wl.tail_gt, 10),
                "bytes_per_doc": mrl.bytes_per_doc("binary"),
                **hb_lat,
            }

            # MRL d=128 + full-dim FP32 rescoring (shortlist 150 & 500)
            for sl in (150, 500):
                hf_idx, hf_lat = _measure_queries(
                    lambda qi, m=mrl, s=sl: m.search(wl.head_queries[qi : qi + 1], k=10, rescore_mode="fp32", shortlist_k=s),
                    len(wl.head_queries),
                )
                tf_idx, _ = _measure_queries(
                    lambda qi, m=mrl, s=sl: m.search(wl.tail_queries[qi : qi + 1], k=10, rescore_mode="fp32", shortlist_k=s),
                    len(wl.tail_queries),
                )
                res["methods"][f"mrl_d128_fp32_rescore_r{sl}"] = {
                    "head_recall_at_10": recall_at_k(hf_idx, wl.head_gt, 10),
                    "tail_recall_at_10": recall_at_k(tf_idx, wl.tail_gt, 10),
                    "bytes_per_doc": mrl.bytes_per_doc("fp32"),
                    **hf_lat,
                }

    return res


def run_sparse_benchmark() -> Dict[str, object]:
    """Benchmark 3: Seismic vs WAND & Brute-Force on Zipfian SPLADE-like learned sparse vectors."""
    wl = generate_splade_sparse_workload(n_docs=8000, n_head_queries=100, n_tail_queries=50, vocab_size=8192, seed=44)
    res: Dict[str, object] = {
        "workload": {
            "n_docs": int(wl.docs_csr.shape[0]),
            "vocab_size": int(wl.vocab_size),
            "avg_nnz_per_doc": round(float(wl.docs_csr.nnz / wl.docs_csr.shape[0]), 2),
        },
        "methods": {},
    }

    # 1. Exact Sparse Brute-Force
    bf = SparseBruteForce(wl.docs_csr)
    h_bf, lat_bf = _measure_queries(lambda qi: bf.search([wl.head_queries[qi]], k=10)[0], len(wl.head_queries))
    t_bf, _ = _measure_queries(lambda qi: bf.search([wl.tail_queries[qi]], k=10)[0], len(wl.tail_queries))
    res["methods"]["sparse_bruteforce"] = {
        "head_recall_at_10": recall_at_k(h_bf, wl.head_gt, 10),
        "tail_recall_at_10": recall_at_k(t_bf, wl.tail_gt, 10),
        "bytes_per_doc": round(bf.bytes_per_doc(), 1),
        "avg_docs_scored": float(wl.docs_csr.shape[0]),
        **lat_bf,
    }

    # 2. Exact WAND
    wand = WANDIndex(wl.docs_csr)
    h_wand, lat_wand = _measure_queries(lambda qi: wand.search([wl.head_queries[qi]], k=10)[0], len(wl.head_queries))
    _, wand_stats = wand.search(wl.head_queries, k=10)
    t_wand, _ = _measure_queries(lambda qi: wand.search([wl.tail_queries[qi]], k=10)[0], len(wl.tail_queries))
    res["methods"]["wand_exact"] = {
        "head_recall_at_10": recall_at_k(h_wand, wl.head_gt, 10),
        "tail_recall_at_10": recall_at_k(t_wand, wl.tail_gt, 10),
        "bytes_per_doc": round(wand.bytes_per_doc(), 1),
        "avg_docs_scored": round(wand_stats["avg_docs_scored"], 1),
        **lat_wand,
    }

    # 3. Balanced Seismic (lambda=600, beta=16, alpha=0.45, heap_factor=0.85, qcut=8)
    seis_bal = SeismicIndex(lambda_prune=600, beta_clusters=16, alpha_mass=0.45, seed=99).fit(wl.docs_csr)
    h_sb, lat_sb = _measure_queries(
        lambda qi: seis_bal.search([wl.head_queries[qi]], k=10, query_cut=8, heap_factor=0.85)[0],
        len(wl.head_queries),
    )
    _, sb_stats = seis_bal.search(wl.head_queries, k=10, query_cut=8, heap_factor=0.85)
    t_sb, _ = _measure_queries(
        lambda qi: seis_bal.search([wl.tail_queries[qi]], k=10, query_cut=8, heap_factor=0.85)[0],
        len(wl.tail_queries),
    )
    res["methods"]["seismic_balanced_L600_a045"] = {
        "head_recall_at_10": recall_at_k(h_sb, wl.head_gt, 10),
        "tail_recall_at_10": recall_at_k(t_sb, wl.tail_gt, 10),
        "bytes_per_doc": round(seis_bal.bytes_per_doc(), 1),
        "avg_docs_scored": round(sb_stats["avg_docs_scored"], 1),
        "block_skip_rate": round(sb_stats["block_skip_rate"], 4),
        **lat_sb,
    }

    # 4. Fast Seismic (lambda=300, beta=16, alpha=0.40, heap_factor=0.75, qcut=6)
    seis_fast = SeismicIndex(lambda_prune=300, beta_clusters=16, alpha_mass=0.40, seed=99).fit(wl.docs_csr)
    h_sf, lat_sf = _measure_queries(
        lambda qi: seis_fast.search([wl.head_queries[qi]], k=10, query_cut=6, heap_factor=0.75)[0],
        len(wl.head_queries),
    )
    _, sf_stats = seis_fast.search(wl.head_queries, k=10, query_cut=6, heap_factor=0.75)
    t_sf, _ = _measure_queries(
        lambda qi: seis_fast.search([wl.tail_queries[qi]], k=10, query_cut=6, heap_factor=0.75)[0],
        len(wl.tail_queries),
    )
    res["methods"]["seismic_fast_L300_a040"] = {
        "head_recall_at_10": recall_at_k(h_sf, wl.head_gt, 10),
        "tail_recall_at_10": recall_at_k(t_sf, wl.tail_gt, 10),
        "bytes_per_doc": round(seis_fast.bytes_per_doc(), 1),
        "avg_docs_scored": round(sf_stats["avg_docs_scored"], 1),
        "block_skip_rate": round(sf_stats["block_skip_rate"], 4),
        **lat_sf,
    }

    # 5. [NOT PROMISING] Over-aggressive Seismic static pruning + extreme alpha-mass cutoff
    # (lambda=40, alpha=0.10, heap_factor=0.50, qcut=3) -> destroys tail/rare-token recall!
    seis_agg = SeismicIndex(lambda_prune=40, beta_clusters=8, alpha_mass=0.10, seed=99).fit(wl.docs_csr)
    h_sa, lat_sa = _measure_queries(
        lambda qi: seis_agg.search([wl.head_queries[qi]], k=10, query_cut=3, heap_factor=0.50)[0],
        len(wl.head_queries),
    )
    _, sa_stats = seis_agg.search(wl.head_queries, k=10, query_cut=3, heap_factor=0.50)
    t_sa, _ = _measure_queries(
        lambda qi: seis_agg.search([wl.tail_queries[qi]], k=10, query_cut=3, heap_factor=0.50)[0],
        len(wl.tail_queries),
    )
    res["methods"]["seismic_overpruned_L40_a010_deadend"] = {
        "head_recall_at_10": recall_at_k(h_sa, wl.head_gt, 10),
        "tail_recall_at_10": recall_at_k(t_sa, wl.tail_gt, 10),
        "bytes_per_doc": round(seis_agg.bytes_per_doc(), 1),
        "avg_docs_scored": round(sa_stats["avg_docs_scored"], 1),
        "block_skip_rate": round(sa_stats["block_skip_rate"], 4),
        **lat_sa,
    }

    return res


def run_muvera_benchmark() -> Dict[str, object]:
    """Benchmark 4: MUVERA FDE vs Exact ColBERT MaxSim on multi-vector workload."""
    wl = generate_multivector_workload(n_docs=2000, n_queries=80, doc_len=48, query_len=16, dim=128, seed=45)
    n_q = wl.queries.shape[0]
    res: Dict[str, object] = {
        "workload": {
            "n_docs": int(wl.docs.shape[0]),
            "n_queries": int(n_q),
            "doc_len": int(wl.docs.shape[1]),
            "query_len": int(wl.queries.shape[1]),
            "token_dim": int(wl.docs.shape[2]),
            "raw_multivec_bytes_per_doc": int(wl.docs.shape[1] * wl.docs.shape[2] * 4),
        },
        "methods": {},
    }

    # 1. Exact ColBERT MaxSim baseline
    exact = ExactMaxSimIndex(wl.docs)
    idx_ex, lat_ex = _measure_queries(lambda qi: exact.search(wl.queries[qi : qi + 1], k=10), n_q)
    res["methods"]["exact_maxsim_bf"] = {
        "recall_at_10": recall_at_k(idx_ex, wl.gt_indices, 10),
        "bytes_per_doc": exact.bytes_per_doc(),
        **lat_ex,
    }

    # 2. [NOT PROMISING] Low-dimensional MUVERA FDE (severe SimHash bucket collisions)
    # R=1, k_sim=2 (4 buckets), d_proj=8 => d_FDE=32
    muv_low = MuveraFDEIndex(n_reps=1, k_sim=2, d_proj=8, fill_empty=True, seed=2024).fit(wl.docs)
    corr_low = muv_low.audit_chamfer_correlation(wl.queries, max_queries=30)
    idx_low0, lat_low0 = _measure_queries(lambda qi: muv_low.search(wl.queries[qi : qi + 1], k=10, rerank_k=0)[0], n_q)
    idx_low50, lat_low50 = _measure_queries(lambda qi: muv_low.search(wl.queries[qi : qi + 1], k=10, rerank_k=50)[0], n_q)
    res["methods"]["muvera_lowdim_d32_no_rerank_deadend"] = {
        "recall_at_10": recall_at_k(idx_low0, wl.gt_indices, 10),
        "fde_dim": muv_low.fde_dim,
        "fde_bytes_per_doc_fp32": muv_low.fde_bytes_per_doc(False),
        "pearson_r_vs_chamfer": round(corr_low["mean_pearson_r"], 4),
        **lat_low0,
    }
    res["methods"]["muvera_lowdim_d32_rerank50_deadend"] = {
        "recall_at_10": recall_at_k(idx_low50, wl.gt_indices, 10),
        "fde_dim": muv_low.fde_dim,
        "fde_bytes_per_doc_fp32": muv_low.fde_bytes_per_doc(False),
        "pearson_r_vs_chamfer": round(corr_low["mean_pearson_r"], 4),
        **lat_low50,
    }

    # 3. Medium MUVERA FDE: R=4, k_sim=4 (16 buckets), d_proj=16 => d_FDE=1024
    muv_med = MuveraFDEIndex(n_reps=4, k_sim=4, d_proj=16, fill_empty=True, seed=2024).fit(wl.docs)
    corr_med = muv_med.audit_chamfer_correlation(wl.queries, max_queries=30)
    idx_med0, lat_med0 = _measure_queries(lambda qi: muv_med.search(wl.queries[qi : qi + 1], k=10, rerank_k=0)[0], n_q)
    idx_med50, lat_med50 = _measure_queries(lambda qi: muv_med.search(wl.queries[qi : qi + 1], k=10, rerank_k=50)[0], n_q)
    idx_med100, lat_med100 = _measure_queries(lambda qi: muv_med.search(wl.queries[qi : qi + 1], k=10, rerank_k=100)[0], n_q)
    res["methods"]["muvera_d1024_no_rerank"] = {
        "recall_at_10": recall_at_k(idx_med0, wl.gt_indices, 10),
        "fde_dim": muv_med.fde_dim,
        "fde_bytes_per_doc_fp32": muv_med.fde_bytes_per_doc(False),
        "fde_bytes_per_doc_int8": muv_med.fde_bytes_per_doc(True),
        "pearson_r_vs_chamfer": round(corr_med["mean_pearson_r"], 4),
        **lat_med0,
    }
    res["methods"]["muvera_d1024_rerank50"] = {
        "recall_at_10": recall_at_k(idx_med50, wl.gt_indices, 10),
        "fde_dim": muv_med.fde_dim,
        "fde_bytes_per_doc_fp32": muv_med.fde_bytes_per_doc(False),
        "pearson_r_vs_chamfer": round(corr_med["mean_pearson_r"], 4),
        **lat_med50,
    }
    res["methods"]["muvera_d1024_rerank100"] = {
        "recall_at_10": recall_at_k(idx_med100, wl.gt_indices, 10),
        "fde_dim": muv_med.fde_dim,
        "fde_bytes_per_doc_fp32": muv_med.fde_bytes_per_doc(False),
        "pearson_r_vs_chamfer": round(corr_med["mean_pearson_r"], 4),
        **lat_med100,
    }

    # 4. High-accuracy MUVERA FDE: R=8, k_sim=5 (32 buckets), d_proj=16 => d_FDE=4096
    muv_hi = MuveraFDEIndex(n_reps=8, k_sim=5, d_proj=16, fill_empty=True, seed=2024).fit(wl.docs)
    corr_hi = muv_hi.audit_chamfer_correlation(wl.queries, max_queries=30)
    idx_hi50, lat_hi50 = _measure_queries(lambda qi: muv_hi.search(wl.queries[qi : qi + 1], k=10, rerank_k=50)[0], n_q)
    idx_hi100, lat_hi100 = _measure_queries(lambda qi: muv_hi.search(wl.queries[qi : qi + 1], k=10, rerank_k=100)[0], n_q)
    res["methods"]["muvera_d4096_rerank50"] = {
        "recall_at_10": recall_at_k(idx_hi50, wl.gt_indices, 10),
        "fde_dim": muv_hi.fde_dim,
        "fde_bytes_per_doc_fp32": muv_hi.fde_bytes_per_doc(False),
        "fde_bytes_per_doc_int8": muv_hi.fde_bytes_per_doc(True),
        "pearson_r_vs_chamfer": round(corr_hi["mean_pearson_r"], 4),
        **lat_hi50,
    }
    res["methods"]["muvera_d4096_rerank100"] = {
        "recall_at_10": recall_at_k(idx_hi100, wl.gt_indices, 10),
        "fde_dim": muv_hi.fde_dim,
        "fde_bytes_per_doc_fp32": muv_hi.fde_bytes_per_doc(False),
        "pearson_r_vs_chamfer": round(corr_hi["mean_pearson_r"], 4),
        **lat_hi100,
    }

    return res


def main() -> None:
    t0 = time.perf_counter()
    report = {
        "dense_rabitq_vs_ivfpq": run_dense_benchmark(),
        "mrl_nested_rescoring": run_mrl_benchmark(),
        "sparse_seismic_vs_wand": run_sparse_benchmark(),
        "multivector_muvera_vs_maxsim": run_muvera_benchmark(),
        "total_wall_seconds": 0.0,
    }
    report["total_wall_seconds"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
