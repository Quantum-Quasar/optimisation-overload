"""Shrivastava-Li Asymmetric LSH (ALSH) for Maximum Inner Product Search (MIPS) + Multi-Table SimHash.

Reduces sublinear MIPS (`argmax_i <q, k_i>`) to angular SimHash LSH via asymmetric padding:
  - Sign-ALSH: P(k) = [k; 1/2 - ||k||^2; 1/2 - ||k||^4; ...; 1/2 - ||k||^{2^m}],
               Q(q) = [q; 0; 0; ...; 0]
    -> Exact inner-product preservation <P(k), Q(q)> = <k, q> and exponential norm equalization
       ||P(k)||^2 = m/4 + ||k||^{2^{m+1}} -> m/4!
  - L2-ALSH:   P_L2(k) = [k; ||k||^2; ||k||^4; ...; ||k||^{2^m}],
               Q_L2(q) = [q; 1/2; 1/2; ...; 1/2]
    -> ||P_L2(k) - Q_L2(q)||^2 = 1 + m/4 - 2 <k, q> + ||k||^{2^{m+1}}.

Compares Brute-Force O(N d) MIPS vs Naive Cosine SimHash LSH vs Asymmetric Sign-ALSH + Multi-Table SimHash.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np


def sign_alsh_pad_keys(K: np.ndarray, m: int = 3, U: float = 0.83) -> tuple[np.ndarray, float]:
    """Apply Shrivastava-Li Sign-ALSH database transform P(k) after scaling max norm to U < 1."""
    norms = np.linalg.norm(K, axis=1)
    max_norm = float(np.max(norms))
    scale = U / max(max_norm, 1e-12)
    Ks = K * scale
    r2 = np.sum(Ks * Ks, axis=1, keepdims=True)
    pads = []
    cur = r2
    for _ in range(m):
        pads.append(0.5 - cur)
        cur = cur * cur
    P = np.concatenate([Ks] + pads, axis=1)
    return P, scale


def sign_alsh_pad_queries(Q: np.ndarray, m: int = 3) -> np.ndarray:
    """Apply Shrivastava-Li Sign-ALSH query transform Q(q) = [q / ||q||; 0; ...; 0]."""
    q_norms = np.linalg.norm(Q, axis=1, keepdims=True)
    Qn = Q / np.maximum(q_norms, 1e-12)
    zeros = np.zeros((Q.shape[0], m), dtype=Q.dtype)
    return np.concatenate([Qn, zeros], axis=1)


def l2_alsh_pad(K: np.ndarray, Q: np.ndarray, m: int = 3, U: float = 0.83) -> tuple[np.ndarray, np.ndarray, float]:
    """Apply Shrivastava-Li L2-ALSH transforms P_L2(k) and Q_L2(q)."""
    norms = np.linalg.norm(K, axis=1)
    scale = U / max(float(np.max(norms)), 1e-12)
    Ks = K * scale
    r2 = np.sum(Ks * Ks, axis=1, keepdims=True)
    k_pads = []
    cur = r2
    for _ in range(m):
        k_pads.append(cur)
        cur = cur * cur
    P_l2 = np.concatenate([Ks] + k_pads, axis=1)

    q_norms = np.linalg.norm(Q, axis=1, keepdims=True)
    Qn = Q / np.maximum(q_norms, 1e-12)
    q_pads = np.full((Q.shape[0], m), 0.5, dtype=Q.dtype)
    Q_l2 = np.concatenate([Qn, q_pads], axis=1)
    return P_l2, Q_l2, scale


class MultiTableSimHashIndex:
    """Multi-table random-hyperplane SimHash LSH index with exact bucket candidate re-ranking."""

    def __init__(self, dim: int, n_bits: int, n_tables: int, seed: int = 42) -> None:
        self.dim = dim
        self.n_bits = n_bits
        self.n_tables = n_tables
        rng = np.random.default_rng(seed)
        self.planes = rng.standard_normal((n_tables, dim, n_bits))
        self.bit_weights = 1 << np.arange(n_bits, dtype=np.int64)
        self.tables: list[dict[int, np.ndarray]] = []

    def _hash_batch(self, X: np.ndarray) -> np.ndarray:
        """Return integer bucket IDs of shape (n_tables, X.shape[0])."""
        proj = np.einsum("nd,tdb->tnb", X, self.planes, optimize=True)
        bits = (proj >= 0.0).astype(np.int64)
        return bits @ self.bit_weights

    def build(self, X_index: np.ndarray) -> None:
        codes = self._hash_batch(X_index)
        self.tables = []
        for t in range(self.n_tables):
            bucket_map: dict[int, list[int]] = {}
            row = codes[t]
            for idx, code in enumerate(row.tolist()):
                bucket_map.setdefault(code, []).append(idx)
            self.tables.append({c: np.asarray(v, dtype=np.int32) for c, v in bucket_map.items()})

    def query_candidates(self, Q_index: np.ndarray) -> list[np.ndarray]:
        """Return deduplicated candidate key indices for each query."""
        q_codes = self._hash_batch(Q_index)
        n_q = Q_index.shape[0]
        cands_all: list[np.ndarray] = []
        for qi in range(n_q):
            chunks = []
            for t in range(self.n_tables):
                b = self.tables[t].get(int(q_codes[t, qi]))
                if b is not None:
                    chunks.append(b)
            if chunks:
                cands_all.append(np.unique(np.concatenate(chunks)))
            else:
                cands_all.append(np.empty(0, dtype=np.int32))
        return cands_all


def make_heterogeneous_norm_mips_dataset(
    n_keys: int = 8192,
    d: int = 64,
    n_queries: int = 40,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic KV/RAG MIPS dataset with strong norm heterogeneity & semantic clusters.

    Includes:
      - Cluster-aligned salient high-norm keys (true MIPS winners, norm ~ 4.2, cosine ~ 0.90)
      - Cluster-aligned low-norm distractor keys (cosine ~ 0.99, norm ~ 0.35 — trap for Cosine LSH!)
      - Background isotropic keys (norm ~ 0.8..1.2)
    """
    rng = np.random.default_rng(seed)
    n_clusters = 20 if n_keys >= 1024 else max(2, n_keys // 64)
    inv_sqrt_d = 1.0 / math.sqrt(d)
    centers = rng.standard_normal((n_clusters, d))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    q_clusters = np.arange(n_queries) % n_clusters
    Q = centers[q_clusters] + rng.standard_normal((n_queries, d)) * (0.10 * inv_sqrt_d)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    salient_list = []
    distractor_list = []
    for c in range(n_clusters):
        s_dir = centers[c] + rng.standard_normal((12, d)) * (0.42 * inv_sqrt_d)
        s_dir /= np.linalg.norm(s_dir, axis=1, keepdims=True)
        salient_list.append(s_dir * rng.uniform(3.9, 4.5, size=(12, 1)))

        d_dir = centers[c] + rng.standard_normal((30, d)) * (0.05 * inv_sqrt_d)
        d_dir /= np.linalg.norm(d_dir, axis=1, keepdims=True)
        distractor_list.append(d_dir * rng.uniform(0.30, 0.45, size=(30, 1)))

    K_salient = np.vstack(salient_list)
    K_distract = np.vstack(distractor_list)
    n_bg = n_keys - K_salient.shape[0] - K_distract.shape[0]
    K_bg = rng.standard_normal((n_bg, d))
    K_bg /= np.linalg.norm(K_bg, axis=1, keepdims=True)
    K_bg *= rng.uniform(0.6, 1.1, size=(n_bg, 1))

    K = np.vstack([K_salient, K_distract, K_bg])
    perm = rng.permutation(n_keys)
    return K[perm], Q


@dataclass(frozen=True)
class MIPSBenchRow:
    method: str
    n_bits: int
    n_tables: int
    recall_at_10: float
    scan_fraction_pct: float
    scan_reduction_x: float
    query_ms_total: float


def _evaluate_method(
    name: str,
    K_raw: np.ndarray,
    Q_raw: np.ndarray,
    K_idx: np.ndarray,
    Q_idx: np.ndarray,
    exact_top_k: np.ndarray,
    n_bits: int,
    n_tables: int,
    top_k: int = 10,
    seed: int = 42,
    rerank_by_cosine: bool = False,
) -> MIPSBenchRow:
    n_keys = K_raw.shape[0]
    index = MultiTableSimHashIndex(dim=K_idx.shape[1], n_bits=n_bits, n_tables=n_tables, seed=seed)
    index.build(K_idx)

    t0 = time.perf_counter()
    cands_list = index.query_candidates(Q_idx)
    recalls = []
    scanned = []
    for qi, cands in enumerate(cands_list):
        scanned.append(cands.size)
        if cands.size == 0:
            recalls.append(0.0)
            continue
        scores = (K_idx[cands] @ Q_idx[qi]) if rerank_by_cosine else (K_raw[cands] @ Q_raw[qi])
        if cands.size > top_k:
            top_local = np.argpartition(scores, -top_k)[-top_k:]
            retrieved = set(cands[top_local].tolist())
        else:
            retrieved = set(cands.tolist())
        truth = set(exact_top_k[qi].tolist())
        recalls.append(len(retrieved & truth) / float(top_k))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    mean_scan_frac = float(np.mean(scanned)) / float(n_keys)
    return MIPSBenchRow(
        method=name,
        n_bits=n_bits,
        n_tables=n_tables,
        recall_at_10=float(np.mean(recalls)),
        scan_fraction_pct=mean_scan_frac * 100.0,
        scan_reduction_x=1.0 / max(mean_scan_frac, 1e-9),
        query_ms_total=elapsed_ms,
    )


def verify_alsh_padding_identities(K: np.ndarray, Q: np.ndarray, m: int = 3, U: float = 0.83) -> dict[str, float]:
    """Verify exact <P(k), Q(q)> = scale * <k, q>, norm equalization, and L2-ALSH monotonicity."""
    P_sign, scale = sign_alsh_pad_keys(K, m=m, U=U)
    Q_sign = sign_alsh_pad_queries(Q, m=m)

    ip_raw = (Q @ K.T) * scale
    ip_sign = Q_sign @ P_sign.T
    ip_max_err = float(np.max(np.abs(ip_raw - ip_sign)))

    p_norms_sq = np.sum(P_sign * P_sign, axis=1)
    k_norms_sq = np.sum((K * scale) ** 2, axis=1)
    expected_sq = (m / 4.0) + (k_norms_sq ** (2 ** m))
    norm_formula_err = float(np.max(np.abs(p_norms_sq - expected_sq)))
    norm_cv_raw = float(np.std(np.linalg.norm(K, axis=1)) / np.mean(np.linalg.norm(K, axis=1)))
    norm_cv_alsh = float(np.std(np.sqrt(p_norms_sq)) / np.mean(np.sqrt(p_norms_sq)))

    P_l2, Q_l2, _ = l2_alsh_pad(K, Q, m=m, U=U)
    l2_top1_matches = 0
    for qi in range(Q.shape[0]):
        exact_best = int(np.argmax(K @ Q[qi]))
        dists = np.sum((P_l2 - Q_l2[qi]) ** 2, axis=1)
        l2_best = int(np.argmin(dists))
        if exact_best == l2_best:
            l2_top1_matches += 1

    return {
        "ip_preservation_max_err": ip_max_err,
        "norm_formula_max_err": norm_formula_err,
        "raw_norm_cv": norm_cv_raw,
        "alsh_norm_cv": norm_cv_alsh,
        "l2_alsh_top1_agreement": l2_top1_matches / float(Q.shape[0]),
    }


def run_mips_benchmark(
    n_keys: int = 8192,
    d: int = 64,
    n_queries: int = 40,
    top_k: int = 10,
    seed: int = 42,
) -> dict[str, object]:
    """Run full Brute-Force vs Naive Cosine LSH vs Asymmetric Sign-ALSH SimHash benchmark."""
    K, Q = make_heterogeneous_norm_mips_dataset(n_keys=n_keys, d=d, n_queries=n_queries, seed=seed)

    t0 = time.perf_counter()
    exact_scores = Q @ K.T
    exact_top_k = np.argpartition(exact_scores, -top_k, axis=1)[:, -top_k:]
    bf_ms = (time.perf_counter() - t0) * 1000.0

    identities = verify_alsh_padding_identities(K, Q, m=3, U=0.83)

    P_alsh, _ = sign_alsh_pad_keys(K, m=3, U=0.83)
    Q_alsh = sign_alsh_pad_queries(Q, m=3)

    alsh_rows = [
        _evaluate_method("Sign-ALSH SimHash", K, Q, P_alsh, Q_alsh, exact_top_k, n_bits=8, n_tables=12, top_k=top_k, seed=seed + 1),
        _evaluate_method("Sign-ALSH SimHash", K, Q, P_alsh, Q_alsh, exact_top_k, n_bits=9, n_tables=24, top_k=top_k, seed=seed + 2),
        _evaluate_method("Sign-ALSH SimHash", K, Q, P_alsh, Q_alsh, exact_top_k, n_bits=10, n_tables=48, top_k=top_k, seed=seed + 3),
    ]

    K_unit = K / np.maximum(np.linalg.norm(K, axis=1, keepdims=True), 1e-12)
    cosine_row = _evaluate_method(
        "Naive Cosine LSH", K, Q, K_unit, Q, exact_top_k, n_bits=9, n_tables=24, top_k=top_k, seed=seed + 2, rerank_by_cosine=True
    )

    return {
        "n_keys": n_keys,
        "d": d,
        "n_queries": n_queries,
        "brute_force_ms": bf_ms,
        "identities": identities,
        "alsh_rows": alsh_rows,
        "cosine_row": cosine_row,
    }


if __name__ == "__main__":
    t0 = time.perf_counter()
    res = run_mips_benchmark()
    elapsed = time.perf_counter() - t0
    ids = res["identities"]
    print(f"ALSH MIPS + SimHash benchmark completed in {elapsed:.2f}s (N={res['n_keys']}, d={res['d']}, Q={res['n_queries']})")
    print(
        f"Identities: <P(k),Q(q)> err={ids['ip_preservation_max_err']:.2e} | "
        f"||P(k)||^2 formula err={ids['norm_formula_max_err']:.2e} | "
        f"Norm CV: {ids['raw_norm_cv']:.3f} -> {ids['alsh_norm_cv']:.4f} | "
        f"L2-ALSH Top-1 match={ids['l2_alsh_top1_agreement']*100:.1f}%"
    )
    print("\nMethod               | Bits | Tables | Recall@10 | Keys Scanned | Scan Red. | Query(ms)")
    print("-" * 88)
    print(f"{'Brute-Force Exact':20s} |    - |      - |   100.00% |      100.00% |     1.00x | {res['brute_force_ms']:9.3f}")
    c = res["cosine_row"]
    print(
        f"{c.method:20s} | {c.n_bits:4d} | {c.n_tables:6d} | {c.recall_at_10*100:8.2f}% | "
        f"{c.scan_fraction_pct:11.2f}% | {c.scan_reduction_x:8.2f}x | {c.query_ms_total:9.3f}"
    )
    for r in res["alsh_rows"]:
        print(
            f"{r.method:20s} | {r.n_bits:4d} | {r.n_tables:6d} | {r.recall_at_10*100:8.2f}% | "
            f"{r.scan_fraction_pct:11.2f}% | {r.scan_reduction_x:8.2f}x | {r.query_ms_total:9.3f}"
        )
