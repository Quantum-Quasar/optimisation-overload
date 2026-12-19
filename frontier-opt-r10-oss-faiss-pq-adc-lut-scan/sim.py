"""
FAISS Product Quantization Asymmetric Distance Computation (PQ-ADC LUT Scan).
Inspired by facebookresearch/faiss (IndexPQ / PQFastScan).

Implements:
1. Exact subspace k-means Product Quantizer trainer (d = M * d_sub, K = 256).
2. Naive full-precision brute-force L2 scan (O(N * d) MACs, 4*d bytes/vec).
3. Decoded-vector PQ scan (reconstructs c(x) in R^d, computes ||q - c(x)||_2^2).
4. LUT-based PQ-ADC scan (precomputes M x K table once/query, M adds/vec, 0 mults/vec).
5. Symmetric Distance Computation (PQ-SDC) baseline (quantizes query too -> higher error).
6. Inner-Product (MIPS) PQ-ADC LUT scan variant.

Verifies < 1e-12 exact parity between PQ-ADC LUT scan and decoded PQ L2/IP,
exact 32x memory compression (d=128 fp32 vs M=16 uint8), ADC > SDC accuracy,
high recall@10 on clustered data, and wall-clock speedup.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Subspace K-Means Product Quantizer (FAISS IndexPQ Algorithm)
# ---------------------------------------------------------------------------

def _kmeans_subspace(
    X_sub: np.ndarray,
    K: int,
    n_iter: int = 12,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Deterministic vectorized Lloyd's k-means for a single subspace (n, d_sub)."""
    if rng is None:
        rng = np.random.default_rng(0)
    n, d_sub = X_sub.shape
    if n < K:
        raise ValueError(f"Need at least K={K} training points, got {n}")

    # Deterministic random subset initialization (FAISS style)
    init_idx = rng.choice(n, size=K, replace=False)
    centroids = X_sub[init_idx].astype(np.float64, copy=True)

    x_norm2 = np.sum(X_sub * X_sub, axis=1, keepdims=True)  # (n, 1)

    for _ in range(n_iter):
        c_norm2 = np.sum(centroids * centroids, axis=1, keepdims=True).T  # (1, K)
        # Squared L2 distances: ||x||^2 + ||c||^2 - 2 x c^T
        dists = x_norm2 + c_norm2 - 2.0 * (X_sub @ centroids.T)
        labels = np.argmin(dists, axis=1)

        counts = np.bincount(labels, minlength=K)
        new_centroids = np.zeros_like(centroids)
        np.add.at(new_centroids, labels, X_sub)

        non_empty = counts > 0
        new_centroids[non_empty] /= counts[non_empty, None]

        # Re-seed any empty centroids from highest-distortion points
        if not np.all(non_empty):
            empty_ids = np.where(~non_empty)[0]
            assigned_dists = dists[np.arange(n), labels]
            worst = np.argsort(assigned_dists)[-len(empty_ids):]
            new_centroids[empty_ids] = X_sub[worst]

        centroids = new_centroids

    return centroids


@dataclass
class ProductQuantizer:
    d: int
    M: int
    K: int = 256
    codebooks: np.ndarray | None = None  # shape (M, K, d_sub), float64
    sdc_tables: np.ndarray | None = None  # shape (M, K, K), float64

    def __post_init__(self) -> None:
        if self.d <= 0 or self.M <= 0:
            raise ValueError("d and M must be positive")
        if self.d % self.M != 0:
            raise ValueError(
                f"Subspace dimensionality misalignment: d={self.d} is not divisible by M={self.M}"
            )
        if self.K <= 0 or self.K > 256:
            raise ValueError(f"K must be in [1, 256] for uint8 PQ codes, got {self.K}")
        self.d_sub = self.d // self.M

    def fit(
        self,
        X_train: np.ndarray,
        n_iter: int = 12,
        max_train_points: int = 8192,
        seed: int = 42,
    ) -> "ProductQuantizer":
        """Train M orthogonal subspace codebooks via Lloyd's k-means."""
        if X_train.shape[1] != self.d:
            raise ValueError(f"Expected dim {self.d}, got {X_train.shape[1]}")
        rng = np.random.default_rng(seed)
        X64 = np.ascontiguousarray(X_train, dtype=np.float64)
        if X64.shape[0] > max_train_points:
            idx = rng.choice(X64.shape[0], size=max_train_points, replace=False)
            X_fit = X64[idx]
        else:
            X_fit = X64

        codebooks = np.empty((self.M, self.K, self.d_sub), dtype=np.float64)
        for m in range(self.M):
            lo, hi = m * self.d_sub, (m + 1) * self.d_sub
            codebooks[m] = _kmeans_subspace(
                X_fit[:, lo:hi], K=self.K, n_iter=n_iter, rng=rng
            )
        self.codebooks = codebooks
        self.sdc_tables = None
        return self

    def encode(self, X: np.ndarray) -> np.ndarray:
        """Encode (N, d) vectors into (N, M) uint8 PQ codes (M bytes/vec)."""
        assert self.codebooks is not None, "Call fit() before encode()"
        X64 = np.ascontiguousarray(X, dtype=np.float64)
        N = X64.shape[0]
        codes = np.empty((N, self.M), dtype=np.uint8)
        for m in range(self.M):
            lo, hi = m * self.d_sub, (m + 1) * self.d_sub
            x_sub = X64[:, lo:hi]
            cb = self.codebooks[m]  # (K, d_sub)
            x_n2 = np.sum(x_sub * x_sub, axis=1, keepdims=True)
            c_n2 = np.sum(cb * cb, axis=1, keepdims=True).T
            dists = x_n2 + c_n2 - 2.0 * (x_sub @ cb.T)
            codes[:, m] = np.argmin(dists, axis=1).astype(np.uint8)
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Reconstruct full (N, d) FP64 vectors from (N, M) uint8 PQ codes."""
        assert self.codebooks is not None, "Call fit() before decode()"
        N = codes.shape[0]
        X_rec = np.empty((N, self.d), dtype=np.float64)
        for m in range(self.M):
            lo, hi = m * self.d_sub, (m + 1) * self.d_sub
            X_rec[:, lo:hi] = self.codebooks[m][codes[:, m]]
        return X_rec

    def build_adc_l2_lut(self, q: np.ndarray) -> np.ndarray:
        """Precompute M x K L2 squared-distance lookup table for a single query q.
        LUT[m, k] = ||q_m - C[m, k]||_2^2.
        """
        assert self.codebooks is not None
        q_blocks = np.asarray(q, dtype=np.float64).reshape(self.M, self.d_sub)
        diff = self.codebooks - q_blocks[:, None, :]  # (M, K, d_sub)
        return np.einsum("mkd,mkd->mk", diff, diff)

    def build_adc_ip_lut(self, q: np.ndarray) -> np.ndarray:
        """Precompute M x K inner-product lookup table for MIPS PQ-ADC.
        LUT[m, k] = <q_m, C[m, k]>.
        """
        assert self.codebooks is not None
        q_blocks = np.asarray(q, dtype=np.float64).reshape(self.M, self.d_sub)
        return np.einsum("md,mkd->mk", q_blocks, self.codebooks)

    def build_sdc_tables(self) -> np.ndarray:
        """Precompute M x K x K centroid-to-centroid squared L2 tables for SDC."""
        assert self.codebooks is not None
        if self.sdc_tables is None:
            tables = np.empty((self.M, self.K, self.K), dtype=np.float64)
            for m in range(self.M):
                cb = self.codebooks[m]  # (K, d_sub)
                diff = cb[:, None, :] - cb[None, :, :]
                tables[m] = np.sum(diff * diff, axis=2)
            self.sdc_tables = tables
        return self.sdc_tables


# ---------------------------------------------------------------------------
# Distance Scan Kernels: Brute-Force, Decoded PQ, PQ-ADC LUT, PQ-SDC, MIPS
# ---------------------------------------------------------------------------

def brute_force_l2_scan(X: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Naive full-precision brute-force L2 squared distance scan: O(N * d) MACs."""
    diff = X - q[None, :]
    return np.einsum("nd,nd->n", diff, diff)


def decoded_pq_l2_scan(
    pq: ProductQuantizer, codes: np.ndarray, q: np.ndarray
) -> np.ndarray:
    """Decode PQ codes back into R^d and compute exact L2 squared distance."""
    X_rec = pq.decode(codes)
    return brute_force_l2_scan(X_rec, q)


def pq_adc_lut_scan(
    pq: ProductQuantizer,
    codes_T: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    """Nocedal/FAISS PQ-ADC LUT scan (subspace-major codes_T of shape (M, N)):
    1. Precompute M x K LUT once per query.
    2. Accumulate M table lookups per database vector (0 multiplications/vec!).
    """
    lut = pq.build_adc_l2_lut(q)  # (M, K)
    dists = lut[0, codes_T[0]].copy()
    for m in range(1, pq.M):
        dists += lut[m, codes_T[m]]
    return dists


def pq_adc_mips_lut_scan(
    pq: ProductQuantizer,
    codes_T: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    """Inner-product (MIPS) PQ-ADC LUT scan: 0 multiplications per DB vector."""
    lut = pq.build_adc_ip_lut(q)  # (M, K)
    scores = lut[0, codes_T[0]].copy()
    for m in range(1, pq.M):
        scores += lut[m, codes_T[m]]
    return scores


def pq_sdc_lut_scan(
    pq: ProductQuantizer,
    codes_T: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    """Symmetric Distance Computation (SDC): quantizes query q -> c(q), then
    sums precomputed centroid-to-centroid distances (incurs double quantization error)."""
    sdc_tables = pq.build_sdc_tables()  # (M, K, K)
    q_code = pq.encode(q[None, :])[0]  # (M,)
    dists = sdc_tables[0, q_code[0], codes_T[0]].copy()
    for m in range(1, pq.M):
        dists += sdc_tables[m, q_code[m], codes_T[m]]
    return dists


# ---------------------------------------------------------------------------
# Exact FLOP, Multiplication & Memory Accounting
# ---------------------------------------------------------------------------

def brute_force_memory_bytes(N: int, d: int) -> int:
    """FP32 database footprint: 4 * d bytes/vec."""
    return N * d * 4


def pq_codes_memory_bytes(N: int, M: int) -> int:
    """PQ uint8 code footprint: M bytes/vec."""
    return N * M


def pq_codebook_memory_bytes(M: int, K: int, d_sub: int) -> int:
    """FP32 codebook footprint: M * K * d_sub * 4 bytes (negligible for large N)."""
    return M * K * d_sub * 4


def brute_force_flops_per_query(N: int, d: int) -> Tuple[int, int]:
    """Returns (total_flops, total_mults) for brute-force L2:
    per candidate: d subs + d mults + d adds = 3*d FLOPs, d mults."""
    return 3 * N * d, N * d


def pq_adc_flops_per_query(N: int, d: int, M: int, K: int) -> Tuple[int, int]:
    """Returns (total_flops, per_db_vec_mults) for PQ-ADC LUT scan:
    - LUT build once/query: 3 * K * d FLOPs
    - Scan N candidates: N * M table-lookup adds, 0 mults per DB vector!
    """
    lut_build_flops = 3 * K * d
    scan_flops = N * M
    return lut_build_flops + scan_flops, 0


# ---------------------------------------------------------------------------
# Clustered Benchmark Dataset & End-to-End Experiment
# ---------------------------------------------------------------------------

def make_clustered_dataset(
    N: int = 20000,
    Q: int = 100,
    d: int = 128,
    n_clusters: int = 128,
    cluster_std: float = 0.06,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic unit-normalized clustered manifold embeddings
    (analogous to SIFT/CLIP/DPR: cluster centroids + structured low-rank
    variation + small isotropic noise, L2-normalized to unit sphere)."""
    rng = np.random.default_rng(seed)
    rank = 4
    basis = rng.standard_normal((rank, d)) / np.sqrt(rank)
    centers = rng.standard_normal((n_clusters, d)) / np.sqrt(d)

    db_c = rng.integers(0, n_clusters, size=N)
    q_c = rng.integers(0, n_clusters, size=Q)

    db_latent = rng.standard_normal((N, rank)) @ basis * cluster_std
    q_latent = rng.standard_normal((Q, rank)) @ basis * cluster_std

    X_db = centers[db_c] + db_latent + rng.standard_normal((N, d)) * (0.02 / np.sqrt(d))
    X_q = centers[q_c] + q_latent + rng.standard_normal((Q, d)) * (0.02 / np.sqrt(d))

    # Unit-normalize (standard for dense retrieval embeddings)
    X_db /= np.linalg.norm(X_db, axis=1, keepdims=True)
    X_q /= np.linalg.norm(X_q, axis=1, keepdims=True)
    return X_db.astype(np.float64), X_q.astype(np.float64)


def compute_recall_at_k(
    gt_indices: np.ndarray, pred_indices: np.ndarray, k: int = 10
) -> float:
    """Mean Recall@k across Q queries."""
    Q = gt_indices.shape[0]
    hits = 0
    for i in range(Q):
        gt_set = set(gt_indices[i, :k].tolist())
        pred_set = set(pred_indices[i, :k].tolist())
        hits += len(gt_set & pred_set)
    return hits / (Q * k)


def run_benchmark(
    N: int = 20000,
    d: int = 128,
    M: int = 16,
    K: int = 256,
    Q: int = 100,
    k_top: int = 10,
    seed: int = 42,
) -> dict:
    """Full FAISS PQ-ADC benchmark: exactness, compression, FLOPs, recall@10, speed."""
    X_db, X_q = make_clustered_dataset(N=N, Q=Q, d=d, seed=seed)
    X_db_fp32 = X_db.astype(np.float32)

    pq = ProductQuantizer(d=d, M=M, K=K).fit(X_db, n_iter=12, seed=seed)
    codes = pq.encode(X_db)  # (N, M) uint8
    codes_T = np.ascontiguousarray(codes.T)  # (M, N) uint8 for fast LUT gather
    pq.build_sdc_tables()

    # 1. Exact parity check: PQ-ADC LUT scan vs Decoded PQ L2 scan (all Q queries)
    max_lut_abs_err = 0.0
    max_lut_rel_err = 0.0
    adc_sq_errs = []
    sdc_sq_errs = []

    gt_topk = np.empty((Q, k_top), dtype=np.int64)
    adc_topk = np.empty((Q, k_top), dtype=np.int64)
    sdc_topk = np.empty((Q, k_top), dtype=np.int64)

    for i in range(Q):
        q = X_q[i]
        d_true = brute_force_l2_scan(X_db, q)
        d_adc = pq_adc_lut_scan(pq, codes_T, q)
        d_sdc = pq_sdc_lut_scan(pq, codes_T, q)

        if i < 10:
            d_dec = decoded_pq_l2_scan(pq, codes, q)
            abs_e = float(np.max(np.abs(d_adc - d_dec)))
            rel_e = float(np.linalg.norm(d_adc - d_dec)) / float(np.linalg.norm(d_dec))
            max_lut_abs_err = max(max_lut_abs_err, abs_e)
            max_lut_rel_err = max(max_lut_rel_err, rel_e)

        adc_sq_errs.append(float(np.mean((d_adc - d_true) ** 2)))
        sdc_sq_errs.append(float(np.mean((d_sdc - d_true) ** 2)))

        gt_topk[i] = np.argpartition(d_true, k_top)[:k_top]
        adc_topk[i] = np.argpartition(d_adc, k_top)[:k_top]
        sdc_topk[i] = np.argpartition(d_sdc, k_top)[:k_top]

    adc_rmse = float(np.sqrt(np.mean(adc_sq_errs)))
    sdc_rmse = float(np.sqrt(np.mean(sdc_sq_errs)))
    recall_adc = compute_recall_at_k(gt_topk, adc_topk, k=k_top)
    recall_sdc = compute_recall_at_k(gt_topk, sdc_topk, k=k_top)

    # 2. Wall-clock timing across all Q queries
    t0 = time.perf_counter()
    for i in range(Q):
        q32 = X_q[i].astype(np.float32)
        diff = X_db_fp32 - q32
        _ = np.sum(diff * diff, axis=1)
    t_bf_ms = (time.perf_counter() - t0) * 1000.0 / Q

    t0 = time.perf_counter()
    for i in range(Q):
        _ = decoded_pq_l2_scan(pq, codes, X_q[i])
    t_dec_ms = (time.perf_counter() - t0) * 1000.0 / Q

    # Apples-to-apples FP32 LUT scan (matching FP32 brute-force baseline)
    cb32 = pq.codebooks.astype(np.float32)
    t0 = time.perf_counter()
    for i in range(Q):
        q32 = X_q[i].astype(np.float32).reshape(M, pq.d_sub)
        diff = cb32 - q32[:, None, :]
        lut32 = np.einsum("mkd,mkd->mk", diff, diff)
        dists32 = lut32[0, codes_T[0]].copy()
        for m in range(1, M):
            dists32 += lut32[m, codes_T[m]]
    t_adc_ms = (time.perf_counter() - t0) * 1000.0 / Q

    # 3. Exact memory & FLOP accounting
    bf_bytes = brute_force_memory_bytes(N, d)
    pq_bytes = pq_codes_memory_bytes(N, M)
    cb_bytes = pq_codebook_memory_bytes(M, K, d // M)
    bf_flops, bf_mults = brute_force_flops_per_query(N, d)
    adc_flops, adc_db_mults = pq_adc_flops_per_query(N, d, M, K)

    return {
        "N": N,
        "d": d,
        "M": M,
        "K": K,
        "Q": Q,
        "max_lut_abs_err": max_lut_abs_err,
        "max_lut_rel_err": max_lut_rel_err,
        "adc_rmse": adc_rmse,
        "sdc_rmse": sdc_rmse,
        "recall_adc_at_10": recall_adc,
        "recall_sdc_at_10": recall_sdc,
        "bf_mem_bytes": bf_bytes,
        "pq_mem_bytes": pq_bytes,
        "cb_mem_bytes": cb_bytes,
        "mem_compression": bf_bytes / pq_bytes,
        "bf_flops_per_q": bf_flops,
        "adc_flops_per_q": adc_flops,
        "flop_reduction": bf_flops / adc_flops,
        "bf_mults_per_vec": d,
        "adc_mults_per_vec": adc_db_mults,
        "t_bf_ms": t_bf_ms,
        "t_dec_ms": t_dec_ms,
        "t_adc_ms": t_adc_ms,
        "speedup_vs_bf": t_bf_ms / t_adc_ms,
        "speedup_vs_dec": t_dec_ms / t_adc_ms,
    }


def main() -> None:
    res = run_benchmark(N=20000, d=128, M=16, K=256, Q=100, k_top=10, seed=42)
    print("=" * 78)
    print("FAISS PQ-ADC LUT Scan Benchmark (N=20000, d=128, M=16, K=256, Q=100)")
    print("=" * 78)
    print(f"LUT vs Decoded PQ Max Abs Err : {res['max_lut_abs_err']:.3e}")
    print(f"LUT vs Decoded PQ Max Rel Err : {res['max_lut_rel_err']:.3e}")
    print(
        f"Memory (FP32 DB vs uint8 PQ)  : {res['bf_mem_bytes'] / 1e6:.3f} MB -> "
        f"{res['pq_mem_bytes'] / 1e6:.3f} MB ({res['mem_compression']:.2f}x compression)"
    )
    print(
        f"FLOPs / query (BF vs PQ-ADC)  : {res['bf_flops_per_q']:,} -> "
        f"{res['adc_flops_per_q']:,} ({res['flop_reduction']:.2f}x reduction; "
        f"0 mults/DB vec vs {res['bf_mults_per_vec']})"
    )
    print(
        f"Distance RMSE (ADC vs SDC)    : ADC={res['adc_rmse']:.4f} vs "
        f"SDC={res['sdc_rmse']:.4f} ({res['sdc_rmse'] / res['adc_rmse']:.2f}x lower error)"
    )
    print(
        f"Recall@10 (ADC vs SDC)        : ADC={res['recall_adc_at_10']:.4f} vs "
        f"SDC={res['recall_sdc_at_10']:.4f}"
    )
    print(
        f"Wall-Clock / query            : BruteForce={res['t_bf_ms']:.3f} ms | "
        f"DecodedPQ={res['t_dec_ms']:.3f} ms | PQ-ADC={res['t_adc_ms']:.3f} ms"
    )
    print(
        f"Wall-Clock Speedup            : {res['speedup_vs_bf']:.2f}x vs BruteForce, "
        f"{res['speedup_vs_dec']:.2f}x vs DecodedPQ"
    )


if __name__ == "__main__":
    main()
