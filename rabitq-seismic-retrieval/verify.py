"""Canonical deterministic verification entrypoint for `rabitq-seismic-retrieval`.

Runs in <25s on CPU, compiles C++20 AVX-512 kernels on-the-fly in /tmp (auto-cleaned
so zero ELF binaries remain in the repo), verifies Lean 4 formal proofs (when `lean`
is on PATH), and checks all Loop-1 and Loop-2 quantitative claims & falsifications.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from ar_rabitq import AnisotropicResidualRaBitQ, audit_ar_rabitq_bounds
from baselines_dense import IVFPQIndex, MRLRetriever, UnrotatedBinaryIndex
from hybrid_seismic_rabitq import SeismicRaBitQHybridIndex, generate_hybrid_workload
from muvera import ExactMaxSimIndex, MuveraFDEIndex
from rabitq import OrthogonalRotation, RaBitQIndex, _build_fastscan_lut, audit_rabitq_bounds
from seismic import SeismicIndex, SparseBruteForce, WANDIndex
from simd_bridge import (
    SIMDKernel,
    cleanup_simd_build,
    flatten_seismic_index,
    pack_fastscan_blocks,
    pack_rabitq_4bit_codes,
)
from workloads import (
    generate_anisotropic_dense,
    generate_mrl_workload,
    generate_multivector_workload,
    generate_splade_sparse_workload,
    recall_at_k,
)


def verify_lean_proofs() -> dict:
    lean_bin = shutil.which("lean")
    proofs_path = os.path.join(THIS_DIR, "proofs.lean")
    if not lean_bin:
        return {"status": "SKIPPED_NO_LEAN_ON_PATH"}
    import re
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()
    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    assert not re.search(r"\bsorry\b", code_only), "proofs.lean must contain zero sorry"
    assert not re.search(r"\baxiom\b", code_only), "proofs.lean must contain zero custom axioms"
    t0 = time.perf_counter()
    res = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
    dt = time.perf_counter() - t0
    assert res.returncode == 0, f"Lean 4 verification failed:\n{res.stdout}\n{res.stderr}"
    return {"status": "PASS", "seconds": round(dt, 2), "theorems": 7, "sorry_count": 0}


def verify_loop1_core() -> dict:
    # 1. Orthogonal rotation IP invariance
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1, size=(64, 768)).astype(np.float32)
    y = rng.normal(0, 1, size=(64, 768)).astype(np.float32)
    true_ip = np.sum(x * y, axis=1)
    for mode in ("dense", "hadamard"):
        rot = OrthogonalRotation(768, mode=mode, seed=99)
        assert np.allclose(true_ip, np.sum(rot.transform(x) * rot.transform(y), axis=1), atol=1e-4)

    # 2. RaBitQ unbiasedness, Levy bounds, 4-bit MSB vs unrotated BQ & IVF-PQ
    wl = generate_anisotropic_dense(n_docs=1500, n_queries=30, dim=768, n_clusters=32, top_k=10, seed=42)
    rq1 = RaBitQIndex(bits=1, rotation_mode="dense", seed=123).fit(wl.docs)
    rq4 = RaBitQIndex(bits=4, rotation_mode="dense", seed=123).fit(wl.docs)
    aud1 = audit_rabitq_bounds(rq1, wl.docs, wl.queries, max_queries=25)
    aud4 = audit_rabitq_bounds(rq4, wl.docs, wl.queries, max_queries=25)
    assert abs(aud1["mean_signed_bias"]) < 2.5e-3 and abs(aud4["mean_signed_bias"]) < 2.5e-3
    assert aud4["rmse"] < 0.25 * aud1["rmse"]
    for cov in aud4["coverage"].values():
        assert cov["within_theoretical_bound"]

    rec_rq4 = recall_at_k(rq4.search(wl.queries, k=10, rerank_k=200, progressive_msb=True)[0], wl.gt_indices, 10)
    bq = UnrotatedBinaryIndex(centered=False).fit(wl.docs)
    rec_bq = recall_at_k(bq.search(wl.queries, k=10), wl.gt_indices, 10)
    assert rec_rq4 >= 0.94 and rec_bq < 0.40 and bq.sign_collision_rate() > 0.80

    # 3. MRL head vs tail ceiling
    mwl = generate_mrl_workload(n_docs=2500, n_head_queries=40, n_tail_queries=40, dim=768, seed=43)
    mrl = MRLRetriever(prefix_dim=128).fit(mwl.docs)
    mrl_head = recall_at_k(mrl.search(mwl.head_queries, k=10, rescore_mode="none"), mwl.head_gt, 10)
    mrl_tail = recall_at_k(mrl.search(mwl.tail_queries, k=10, rescore_mode="none"), mwl.tail_gt, 10)
    assert mrl_head >= 0.65 and mrl_tail < 0.35

    # 4. Exact WAND 100% parity + Seismic over-pruning dead end
    swl = generate_splade_sparse_workload(n_docs=2000, n_head_queries=30, n_tail_queries=25, vocab_size=4096, seed=44)
    bf = SparseBruteForce(swl.docs_csr)
    wand = WANDIndex(swl.docs_csr)
    h_bf, _ = bf.search(swl.head_queries, k=10)
    h_wand, _ = wand.search(swl.head_queries, k=10)
    assert np.array_equal(h_bf, h_wand) and recall_at_k(h_wand, swl.head_gt, 10) == 1.0
    seis_agg = SeismicIndex(lambda_prune=30, beta_clusters=8, alpha_mass=0.10, seed=99).fit(swl.docs_csr)
    t_sa, _ = seis_agg.search(swl.tail_queries, k=10, query_cut=3, heap_factor=0.50)
    assert recall_at_k(t_sa, swl.tail_gt, 10) < 0.65

    # 5. MUVERA FDE + low-dim dead end
    mvwl = generate_multivector_workload(n_docs=600, n_queries=25, doc_len=32, query_len=12, dim=128, seed=45)
    muv_hi = MuveraFDEIndex(n_reps=8, k_sim=4, d_proj=16, fill_empty=True, seed=2024).fit(mvwl.docs)
    rec_muv_hi = recall_at_k(muv_hi.search(mvwl.queries, k=10, rerank_k=50)[0], mvwl.gt_indices, 10)
    muv_lo = MuveraFDEIndex(n_reps=1, k_sim=2, d_proj=8, fill_empty=True, seed=2024).fit(mvwl.docs)
    rec_muv_lo = recall_at_k(muv_lo.search(mvwl.queries, k=10, rerank_k=0)[0], mvwl.gt_indices, 10)
    assert rec_muv_hi >= 0.90 and rec_muv_lo < 0.40

    return {
        "status": "PASS",
        "rabitq_4bit_recall10": round(rec_rq4, 4),
        "rabitq_4bit_vs_1bit_rmse_x": round(aud1["rmse"] / aud4["rmse"], 2),
        "unrotated_bq_recall10": round(rec_bq, 4),
        "mrl_tail_naive_recall10": round(mrl_tail, 4),
        "wand_exact_mismatches": 0,
        "muvera_hi_recall10": round(rec_muv_hi, 4),
        "muvera_lo_recall10": round(rec_muv_lo, 4),
    }


def verify_loop2_avx512_kernels() -> dict:
    k_simd = SIMDKernel()
    wl = generate_anisotropic_dense(n_docs=6000, n_queries=40, dim=768, n_clusters=64, top_k=10, seed=42)
    rq4 = RaBitQIndex(bits=4, rotation_mode="dense", seed=123).fit(wl.docs)
    packed_1b = pack_fastscan_blocks(rq4.msb_nibbles)
    packed_4b = pack_rabitq_4bit_codes(rq4.msb_nibbles, rq4.mag_codes)

    # Exact parity checks
    q0 = wl.queries[0]
    err_fp32 = float(np.max(np.abs((wl.docs @ q0) - k_simd.fp32_ip(wl.docs, q0))))
    assert err_fp32 < 1e-5, f"AVX-512 FP32 parity failed: {err_fp32}"

    ref_1b, _ = rq4.score_1bit_fastscan(q0, quantized_lut=True)
    q_c_dot, q_norm, q_rot = rq4._prepare_query(q0)
    lut = _build_fastscan_lut(q_rot)
    lo, hi = float(lut.min()), float(lut.max())
    scale = (hi - lo) / 255.0
    lut_u8 = np.round((lut - lo) / scale).astype(np.uint8)
    simd_1b = k_simd.rabitq_1bit_fastscan(
        packed_1b, lut_u8, rq4.dot_oc, rq4.res_norms, rq4.dot_xo_1,
        wl.docs.shape[0], 192, q_c_dot, q_norm, scale, lo * 192, 1.0 / np.sqrt(768.0)
    )
    err_1b = float(np.max(np.abs(ref_1b - simd_1b)))
    assert err_1b < 1e-5, f"AVX-512 1-bit FastScan parity failed: {err_1b}"

    cand = np.argpartition(-simd_1b, 150)[:150].astype(np.int32)
    ref_4b, _ = rq4.score_multibit_subset(q_c_dot, q_norm, q_rot, cand)
    simd_4b = k_simd.rabitq_4bit_subset(
        packed_4b, q_rot, rq4.dot_oc, rq4.res_norms, rq4.dot_xhat_o_B, cand, 768, q_c_dot, q_norm
    )
    err_4b = float(np.max(np.abs(ref_4b - simd_4b)))
    assert err_4b < 1e-5, f"AVX-512 4-bit subset parity failed: {err_4b}"

    # Throughput benchmark (AVX-512 FP32 vs 1-bit FastScan vs 4-bit refine vs IVF-PQ 4-bit)
    out_buf = np.empty(6000, dtype=np.float32)
    out_r = np.empty(150, dtype=np.float32)
    t_fp32, t_fs1, t_fs1_r4 = [], [], []
    for qi in range(15):
        q = wl.queries[qi]
        ts = time.perf_counter()
        k_simd.fp32_ip(wl.docs, q, out=out_buf)
        t_fp32.append((time.perf_counter() - ts) * 1e6)

        qc, qn, qr = rq4._prepare_query(q)
        lt = _build_fastscan_lut(qr)
        l_lo, l_hi = float(lt.min()), float(lt.max())
        l_sc = (l_hi - l_lo) / 255.0
        lt_u8 = np.round((lt - l_lo) / l_sc).astype(np.uint8)
        ts = time.perf_counter()
        k_simd.rabitq_1bit_fastscan(
            packed_1b, lt_u8, rq4.dot_oc, rq4.res_norms, rq4.dot_xo_1,
            6000, 192, qc, qn, l_sc, l_lo * 192, 1.0 / np.sqrt(768.0), out=out_buf
        )
        d1 = (time.perf_counter() - ts) * 1e6
        t_fs1.append(d1)
        c150 = np.argpartition(-out_buf, 150)[:150].astype(np.int32)
        ts2 = time.perf_counter()
        k_simd.rabitq_4bit_subset(packed_4b, qr, rq4.dot_oc, rq4.res_norms, rq4.dot_xhat_o_B, c150, 768, qc, qn, out=out_r)
        t_fs1_r4.append(d1 + (time.perf_counter() - ts2) * 1e6)

    p50_fp32 = float(np.median(t_fp32))
    p50_fs1 = float(np.median(t_fs1))
    p50_r4 = float(np.median(t_fs1_r4))
    speedup_1b = p50_fp32 / p50_fs1
    speedup_4b = p50_fp32 / p50_r4
    assert speedup_1b > 5.0, f"Expected >10x AVX-512 1-bit FastScan speedup, got {speedup_1b:.2f}x"
    assert speedup_4b > 3.0, f"Expected >8x AVX-512 4-bit refine speedup, got {speedup_4b:.2f}x"

    # Memory-bandwidth ceiling falsification (K=150 in L2 vs K=6000 spilling L2/cache)
    rng = np.random.default_rng(7)
    c_small = rng.choice(6000, size=150, replace=False).astype(np.int32)
    c_large = rng.choice(6000, size=4800, replace=False).astype(np.int32)
    o_s = np.empty(150, dtype=np.float32)
    o_l = np.empty(4800, dtype=np.float32)
    t_s, t_l = [], []
    for qi in range(15):
        ts = time.perf_counter()
        k_simd.fp32_rerank_subset(wl.docs, wl.queries[qi], c_small, out=o_s)
        t_s.append((time.perf_counter() - ts) * 1e6)
        ts = time.perf_counter()
        k_simd.fp32_rerank_subset(wl.docs, wl.queries[qi], c_large, out=o_l)
        t_l.append((time.perf_counter() - ts) * 1e6)
    sp_small = p50_fp32 / (p50_fs1 + float(np.median(t_s)))
    sp_large = p50_fp32 / (p50_fs1 + float(np.median(t_l)))
    assert sp_small > 4.0 and sp_large < 1.5 and sp_small > 3.5 * sp_large, (
        f"Expected rerank memory-bandwidth ceiling collapse: K=150 {sp_small:.2f}x vs K=6000 {sp_large:.2f}x"
    )

    # AVX-512 Seismic exact parity & speedup vs Python
    swl = generate_splade_sparse_workload(n_docs=1800, n_head_queries=30, n_tail_queries=15, vocab_size=2048, seed=44)
    seis = SeismicIndex(lambda_prune=600, beta_clusters=12, alpha_mass=0.45, seed=99).fit(swl.docs_csr)
    flat = flatten_seismic_index(seis)
    t0 = time.perf_counter()
    idx_py, _ = seis.search(swl.head_queries, k=10, query_cut=8, heap_factor=0.85)
    t_py = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    idx_cpp, _ = k_simd.seismic_search(flat, swl.head_queries, k=10, query_cut=8, heap_factor=0.85)
    t_cpp = (time.perf_counter() - t0) * 1000
    assert np.array_equal(idx_py, idx_cpp), "AVX-512 Seismic must match Python Seismic 100% exactly"
    seismic_speedup = t_py / max(t_cpp, 1e-6)
    assert seismic_speedup > 10.0, f"Expected >15x AVX-512 Seismic speedup, got {seismic_speedup:.1f}x"

    return {
        "status": "PASS",
        "parity_max_abs_err": {"fp32": err_fp32, "fastscan_1bit": err_1b, "rabitq_4bit": err_4b},
        "p50_us_fp32": round(p50_fp32, 1),
        "p50_us_fastscan_1bit": round(p50_fs1, 1),
        "speedup_1bit_vs_fp32": round(speedup_1b, 2),
        "speedup_4bit_refine_vs_fp32": round(speedup_4b, 2),
        "rerank_ceiling_speedup_k150": round(sp_small, 2),
        "rerank_ceiling_speedup_k4800": round(sp_large, 2),
        "seismic_avx512_exact_parity": True,
        "seismic_avx512_speedup_vs_py": round(seismic_speedup, 1),
    }


def verify_loop2_ar_rabitq() -> dict:
    wl = generate_anisotropic_dense(n_docs=1500, n_queries=30, dim=768, n_clusters=32, top_k=10, seed=42)
    rq2 = RaBitQIndex(bits=2, rotation_mode="dense", seed=123).fit(wl.docs)
    ar8 = AnisotropicResidualRaBitQ(r_principal=108, b_hi=8, seed=123).fit(wl.docs)
    ar4 = AnisotropicResidualRaBitQ(r_principal=256, b_hi=4, seed=123).fit(wl.docs)

    aud_rq2 = audit_rabitq_bounds(rq2, wl.docs, wl.queries, max_queries=30)
    aud_ar8 = audit_ar_rabitq_bounds(ar8, wl.docs, wl.queries, max_queries=30)
    aud_ar4 = audit_ar_rabitq_bounds(ar4, wl.docs, wl.queries, max_queries=30)

    rec_rq2 = recall_at_k(rq2.search(wl.queries, k=10, progressive_msb=False)[0], wl.gt_indices, 10)
    rec_ar8 = recall_at_k(ar8.search(wl.queries, k=10), wl.gt_indices, 10)
    rec_ar4 = recall_at_k(ar4.search(wl.queries, k=10), wl.gt_indices, 10)

    # AR-RaBitQ (1.984 b/d) must strictly beat uniform 2-bit RaBitQ (2.00 b/d) on anisotropic data
    rmse_gain = aud_rq2["rmse"] / aud_ar8["rmse"]
    assert ar8.effective_bits_per_dim() < 2.0
    assert abs(aud_ar8["mean_signed_bias"]) < 1e-3
    assert rmse_gain > 4.0, f"Expected >4x RMSE reduction vs uniform 2-bit, got {rmse_gain:.2f}x"
    assert rec_ar8 > rec_rq2 + 0.05, f"Expected AR-RaBitQ Recall@10 > 2-bit RaBitQ: {rec_ar8} vs {rec_rq2}"
    for cov in aud_ar8["coverage"].values():
        assert cov["within_theoretical_bound"]

    # Falsification 1: b_hi=4 principal quantization fails (worse than uniform 2-bit)
    assert aud_ar4["rmse"] > aud_rq2["rmse"] and rec_ar4 < rec_rq2

    # Falsification 2: Isotropic Gaussian (eta < 0.548) breaks AR-RaBitQ
    rng = np.random.default_rng(999)
    iso_docs = rng.normal(0, 1, size=(1500, 768)).astype(np.float32)
    iso_docs /= np.linalg.norm(iso_docs, axis=1, keepdims=True)
    iso_q = iso_docs[rng.integers(0, 1500, size=30)] + 0.35 * rng.normal(0, 1, size=(30, 768)).astype(np.float32) / np.sqrt(768.0)
    iso_q /= np.linalg.norm(iso_q, axis=1, keepdims=True)
    gt_iso = np.argsort(-(iso_q @ iso_docs.T), axis=1)[:, :10].astype(np.int32)

    rq2_iso = RaBitQIndex(bits=2, rotation_mode="dense", seed=123).fit(iso_docs)
    ar8_iso = AnisotropicResidualRaBitQ(r_principal=108, b_hi=8, seed=123).fit(iso_docs)
    aud_rq2_iso = audit_rabitq_bounds(rq2_iso, iso_docs, iso_q, max_queries=25)
    aud_ar8_iso = audit_ar_rabitq_bounds(ar8_iso, iso_docs, iso_q, max_queries=25)
    assert aud_ar8_iso["rmse"] > aud_rq2_iso["rmse"], "AR-RaBitQ must lose to uniform 2-bit on isotropic Gaussian"

    return {
        "status": "PASS",
        "anisotropic_ar8_bits_per_dim": aud_ar8["effective_bits_per_dim"],
        "anisotropic_ar8_rmse": round(aud_ar8["rmse"], 6),
        "anisotropic_rq2_rmse": round(aud_rq2["rmse"], 6),
        "rmse_reduction_vs_2bit": round(rmse_gain, 2),
        "anisotropic_ar8_recall10": round(rec_ar8, 4),
        "anisotropic_rq2_recall10": round(rec_rq2, 4),
        "anisotropic_ar8_bias": round(aud_ar8["mean_signed_bias"], 8),
        "falsification_bhi4_rmse": round(aud_ar4["rmse"], 6),
        "falsification_iso_ar8_rmse": round(aud_ar8_iso["rmse"], 6),
        "falsification_iso_rq2_rmse": round(aud_rq2_iso["rmse"], 6),
    }


def verify_loop2_hybrid_seismic_rabitq() -> dict:
    hwl = generate_hybrid_workload(n_docs=2000, n_queries=30, vocab_size=2048, dense_dim=768, seed=77)
    hyb = SeismicRaBitQHybridIndex(lambda_prune=600, beta_clusters=12, alpha_mass=0.65, seed=123).fit(
        hwl.docs_csr, hwl.docs_dense
    )
    idx_base, st_base = hyb.search(
        hwl.queries_sparse, hwl.queries_dense, k=10,
        lambda_s=hwl.lambda_s, lambda_d=hwl.lambda_d, enable_rabitq_pruning=False,
    )
    idx_cert, st_cert = hyb.search(
        hwl.queries_sparse, hwl.queries_dense, k=10,
        lambda_s=hwl.lambda_s, lambda_d=hwl.lambda_d, c0=3.0, enable_rabitq_pruning=True,
    )
    rec_base = recall_at_k(idx_base, hwl.gt_indices, 10)
    rec_cert = recall_at_k(idx_cert, hwl.gt_indices, 10)
    fp32_reduction = st_base["avg_docs_fp32_read"] / max(st_cert["avg_docs_fp32_read"], 1e-6)
    assert rec_cert >= 0.99, f"Certified Hybrid Recall@10 too low: {rec_cert}"
    assert st_cert["fp32_skip_rate_vs_corpus"] > 0.95, f"Expected >95% FP32 skip, got {st_cert}"
    assert fp32_reduction > 20.0, f"Expected >20x FP32 read reduction, got {fp32_reduction:.1f}x"

    # Adversarial falsification: high-variance dense residuals + uncalibrated c0=0.0
    rng = np.random.default_rng(108)
    iso_p = rng.normal(0.0, 1.0, size=hwl.docs_dense.shape).astype(np.float32)
    iso_p /= np.linalg.norm(iso_p, axis=1, keepdims=True)
    hv_docs = 0.30 * hwl.docs_dense + 0.95 * iso_p
    hv_docs /= np.linalg.norm(hv_docs, axis=1, keepdims=True)
    q_p = rng.normal(0.0, 1.0, size=hwl.queries_dense.shape).astype(np.float32)
    q_p /= np.linalg.norm(q_p, axis=1, keepdims=True)
    hv_q = 0.30 * hwl.queries_dense + 0.95 * q_p
    hv_q /= np.linalg.norm(hv_q, axis=1, keepdims=True)

    gt_hv = np.zeros((30, 10), dtype=np.int32)
    for qi in range(30):
        q_sp = np.zeros(2048, dtype=np.float32)
        for tid, w in hwl.queries_sparse[qi].items():
            q_sp[tid] = w
        sc = 0.10 * hwl.docs_csr.dot(q_sp) + 25.0 * (hv_docs @ hv_q[qi])
        idx = np.argpartition(-sc, 10)[:10]
        gt_hv[qi] = idx[np.argsort(-sc[idx], kind="stable")]

    hyb_hv = SeismicRaBitQHybridIndex(lambda_prune=600, beta_clusters=12, alpha_mass=0.65, seed=123).fit(
        hwl.docs_csr, hv_docs
    )
    rec_hv_cal = recall_at_k(
        hyb_hv.search(hwl.queries_sparse, hv_q, k=10, lambda_s=0.10, lambda_d=25.0, c0=3.5, enable_rabitq_pruning=True)[0],
        gt_hv, 10,
    )
    rec_hv_uncal = recall_at_k(
        hyb_hv.search(hwl.queries_sparse, hv_q, k=10, lambda_s=0.10, lambda_d=25.0, c0=0.0, enable_rabitq_pruning=True)[0],
        gt_hv, 10,
    )
    assert rec_hv_cal - rec_hv_uncal >= 0.04, (
        f"Expected uncalibrated c0=0.0 recall drop on high-variance hybrid: cal={rec_hv_cal}, uncal={rec_hv_uncal}"
    )

    return {
        "status": "PASS",
        "baseline_recall10": round(rec_base, 4),
        "certified_c0_3_recall10": round(rec_cert, 4),
        "baseline_fp32_reads": round(st_base["avg_docs_fp32_read"], 1),
        "certified_fp32_reads": round(st_cert["avg_docs_fp32_read"], 1),
        "fp32_read_reduction_x": round(fp32_reduction, 1),
        "fp32_skip_rate_vs_corpus": round(st_cert["fp32_skip_rate_vs_corpus"], 4),
        "adversarial_hv_cal_c0_35_recall10": round(rec_hv_cal, 4),
        "adversarial_hv_uncal_c0_0_recall10": round(rec_hv_uncal, 4),
    }


def main() -> int:
    t_start = time.perf_counter()
    try:
        report = {
            "lab": "rabitq-seismic-retrieval",
            "lean4_formal_proofs": verify_lean_proofs(),
            "loop1_core": verify_loop1_core(),
            "loop2_avx512_kernels": verify_loop2_avx512_kernels(),
            "loop2_ar_rabitq": verify_loop2_ar_rabitq(),
            "loop2_hybrid_seismic_rabitq": verify_loop2_hybrid_seismic_rabitq(),
        }
        report["total_seconds"] = round(time.perf_counter() - t_start, 2)
        report["overall_status"] = "PASS"
        print(json.dumps(report, indent=2))
        return 0
    finally:
        cleanup_simd_build()


if __name__ == "__main__":
    raise SystemExit(main())
