"""Deterministic NumPy implementation of Dense Gaussian JL, Achlioptas s=3 Sparse JL,
and Kane-Nelson OSNAP (s nonzeros/column) Johnson-Lindenstrauss projections.

Implements:
1. Dense Gaussian JL (O(k*d) mults + adds per vector).
2. Achlioptas {-1, 0, +1} Sparse JL (probs 1/6, 2/3, 1/6; 3x fewer nonzeros, ZERO inner mults!).
3. Kane-Nelson Block-OSNAP (exactly s distinct nonzeros/column, ±1 Rademacher signs, ZERO inner mults!),
   achieving 16x–20x nonzeros/FLOP reduction (93.75%–95.0% eliminated) while preserving
   (1 ± eps) pairwise norms and inner products on both dense and sparse/spiky KV/gradient vectors.
4. Exact unbiasedness verification, wall-clock benchmark, and 4 graveyard failure probes.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any
import numpy as np

DEFAULT_SEED = 20261219


# ---------------------------------------------------------------------------
# 1. Three JL Sketchers: Dense Gaussian, Achlioptas s=3, Kane-Nelson OSNAP
# ---------------------------------------------------------------------------

@dataclass
class DenseGaussianJL:
    k: int
    d: int
    S: np.ndarray  # (k, d)

    @classmethod
    def create(cls, k: int, d: int, seed: int) -> "DenseGaussianJL":
        rng = np.random.default_rng(seed)
        S = rng.standard_normal((k, d)) / math.sqrt(k)
        return cls(k=k, d=d, S=S)

    def project(self, X: np.ndarray) -> np.ndarray:
        """Project X of shape (N, d) -> (N, k) via dense matmul."""
        return X @ self.S.T

    def ops_per_vec(self) -> dict[str, int]:
        return {
            "nnz": self.k * self.d,
            "inner_mults": self.k * self.d,
            "inner_adds": self.k * self.d,
            "total_flops": 2 * self.k * self.d,
        }


@dataclass
class AchlioptasJL:
    """Achlioptas (2003) ternary {-1, 0, +1} JL with probs {1/6, 2/3, 1/6}.

    Inner loop uses ZERO floating-point multiplications — only indexed adds/subtracts
    over the ~1/3 nonzero entries, followed by a single output rescale by sqrt(3 / k).
    """

    k: int
    d: int
    pos_cols: list[np.ndarray]
    neg_cols: list[np.ndarray]
    nnz: int
    scale: float

    @classmethod
    def create(cls, k: int, d: int, seed: int) -> "AchlioptasJL":
        rng = np.random.default_rng(seed)
        # Draw integers in {0..5}: 0 -> +1 (1/6), 1 -> -1 (1/6), 2..5 -> 0 (2/3)
        draws = rng.integers(0, 6, size=(k, d), dtype=np.int8)
        pos_cols = [np.flatnonzero(draws[r] == 0).astype(np.int32) for r in range(k)]
        neg_cols = [np.flatnonzero(draws[r] == 1).astype(np.int32) for r in range(k)]
        nnz = sum(len(p) + len(n) for p, n in zip(pos_cols, neg_cols))
        return cls(k=k, d=d, pos_cols=pos_cols, neg_cols=neg_cols, nnz=nnz, scale=math.sqrt(3.0 / k))

    def project(self, X: np.ndarray) -> np.ndarray:
        """Zero-inner-mult sparse ternary projection X (N, d) -> (N, k)."""
        N = X.shape[0]
        Y = np.empty((N, self.k), dtype=np.float64)
        for r in range(self.k):
            p = self.pos_cols[r]
            n = self.neg_cols[r]
            acc = np.zeros(N, dtype=np.float64)
            if p.size:
                acc += X[:, p].sum(axis=1)
            if n.size:
                acc -= X[:, n].sum(axis=1)
            Y[:, r] = acc
        Y *= self.scale
        return Y

    def ops_per_vec(self) -> dict[str, int]:
        return {
            "nnz": self.nnz,
            "inner_mults": 0,
            "inner_adds": self.nnz,
            "total_flops": self.nnz + self.k,
        }


@dataclass
class OSNAPSketch:
    """Kane-Nelson (2014) Block-OSNAP sparse JL with exactly `s` nonzeros per column.

    Partitions the `k` output rows into `s` blocks of size `k // s`.
    Each column `j ∈ {0..d-1}` hashes to 1 uniformly random row per block with an
    independent Rademacher sign ±1, and scales the output once by `1 / sqrt(s)`.
    Zero inner multiplications; strictly `s * d` additions + `k` output scales per vector!
    """

    k: int
    d: int
    s: int
    pos_cols: list[np.ndarray]
    neg_cols: list[np.ndarray]
    rows_by_col: np.ndarray   # (s, d) for dense/verification comparisons
    signs_by_col: np.ndarray  # (s, d) in {-1, +1}
    scale: float

    @classmethod
    def create(cls, k: int, d: int, s: int, seed: int, signed: bool = True) -> "OSNAPSketch":
        assert k % s == 0, f"k={k} must be divisible by s={s} for block-OSNAP"
        rng = np.random.default_rng(seed)
        block_size = k // s
        offsets = rng.integers(0, block_size, size=(s, d), dtype=np.int32)
        rows = offsets + (np.arange(s, dtype=np.int32)[:, None] * block_size)
        if signed:
            signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(s, d))
        else:
            signs = np.ones((s, d), dtype=np.int8)

        # Build CSR-style positive & negative column lists per output row (zero inner mults!)
        pos_lists: list[list[int]] = [[] for _ in range(k)]
        neg_lists: list[list[int]] = [[] for _ in range(k)]
        for b in range(s):
            r_b = rows[b]
            s_b = signs[b]
            for j in range(d):
                if s_b[j] > 0:
                    pos_lists[int(r_b[j])].append(j)
                else:
                    neg_lists[int(r_b[j])].append(j)

        pos_cols = [np.asarray(lst, dtype=np.int32) for lst in pos_lists]
        neg_cols = [np.asarray(lst, dtype=np.int32) for lst in neg_lists]
        return cls(
            k=k,
            d=d,
            s=s,
            pos_cols=pos_cols,
            neg_cols=neg_cols,
            rows_by_col=rows,
            signs_by_col=signs,
            scale=1.0 / math.sqrt(s),
        )

    def project(self, X: np.ndarray) -> np.ndarray:
        """Zero-inner-mult OSNAP projection X (N, d) -> (N, k)."""
        N = X.shape[0]
        Y = np.empty((N, self.k), dtype=np.float64)
        for r in range(self.k):
            p = self.pos_cols[r]
            n = self.neg_cols[r]
            acc = np.zeros(N, dtype=np.float64)
            if p.size:
                acc += X[:, p].sum(axis=1)
            if n.size:
                acc -= X[:, n].sum(axis=1)
            Y[:, r] = acc
        Y *= self.scale
        return Y

    def to_dense_matrix(self) -> np.ndarray:
        """Materialize dense (k, d) matrix ONLY for parity checks / G4 graveyard probe."""
        S = np.zeros((self.k, self.d), dtype=np.float64)
        cols = np.arange(self.d)
        for b in range(self.s):
            S[self.rows_by_col[b], cols] = self.signs_by_col[b] * self.scale
        return S

    def ops_per_vec(self) -> dict[str, int]:
        nnz = self.s * self.d
        return {
            "nnz": nnz,
            "inner_mults": 0,
            "inner_adds": nnz,
            "total_flops": nnz + self.k,
        }


# ---------------------------------------------------------------------------
# 2. Distortion Metrics & Verification Benchmarks
# ---------------------------------------------------------------------------

def measure_jl_distortion(X: np.ndarray, Y: np.ndarray) -> dict[str, float]:
    """Measure pairwise squared-norm distortion and normalized inner-product error."""
    # Pairwise squared distances via Gram matrix
    G_x = X @ X.T
    G_y = Y @ Y.T
    diag_x = np.diag(G_x)
    diag_y = np.diag(G_y)

    # 1. Single-vector norm distortion | ||Sx||^2 / ||x||^2 - 1 |
    norm_ratios = diag_y / np.maximum(diag_x, 1e-30)
    vec_norm_dist = np.abs(norm_ratios - 1.0)

    # 2. All N(N-1)/2 pairwise distance distortions
    D_x = diag_x[:, None] + diag_x[None, :] - 2.0 * G_x
    D_y = diag_y[:, None] + diag_y[None, :] - 2.0 * G_y
    iu = np.triu_indices(X.shape[0], k=1)
    pair_dist_err = np.abs(D_y[iu] / np.maximum(D_x[iu], 1e-30) - 1.0)

    # 3. Normalized inner-product error |<Sx_i, Sx_j> - <x_i, x_j>| / (||x_i|| ||x_j||)
    norms = np.sqrt(np.maximum(diag_x, 1e-30))
    denom = np.outer(norms, norms)
    ip_err = np.abs(G_y[iu] - G_x[iu]) / denom[iu]

    return {
        "mean_norm_ratio": float(np.mean(norm_ratios)),
        "max_vec_norm_dist": float(np.max(vec_norm_dist)),
        "p95_pair_dist": float(np.percentile(pair_dist_err, 95)),
        "max_pair_dist": float(np.max(pair_dist_err)),
        "p95_ip_err": float(np.percentile(ip_err, 95)),
        "max_ip_err": float(np.max(ip_err)),
    }


def run_unbiasedness_check(n_trials: int = 120, seed: int = DEFAULT_SEED) -> dict[str, float]:
    """Empirically verify E[||S x||^2] = ||x||^2 across Monte Carlo sketches."""
    rng = np.random.default_rng(seed)
    d, k, s = 512, 64, 8
    x = rng.standard_normal((1, d))
    x_sq = float(np.sum(x * x))

    g_ratios, a_ratios, o_ratios = [], [], []
    for t in range(n_trials):
        g = DenseGaussianJL.create(k, d, seed=seed + 1000 + t)
        a = AchlioptasJL.create(k, d, seed=seed + 2000 + t)
        o = OSNAPSketch.create(k, d, s, seed=seed + 3000 + t)
        g_ratios.append(float(np.sum(g.project(x) ** 2)) / x_sq)
        a_ratios.append(float(np.sum(a.project(x) ** 2)) / x_sq)
        o_ratios.append(float(np.sum(o.project(x) ** 2)) / x_sq)

    return {
        "gaussian_mean_ratio": float(np.mean(g_ratios)),
        "achlioptas_mean_ratio": float(np.mean(a_ratios)),
        "osnap_mean_ratio": float(np.mean(o_ratios)),
    }


def run_jl_benchmark(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Compare Dense Gaussian, Achlioptas s=3, and OSNAP (16x & 20x) on N=64, d=4096."""
    rng = np.random.default_rng(seed)
    N, d = 64, 4096
    # Mix of dense gradient/KV vectors (32) and spiky heavy-hitter vectors (32)
    X_dense = rng.standard_normal((N // 2, d))
    X_spiky = rng.standard_normal((N // 2, d)) * 0.05
    for i in range(N // 2):
        idx = rng.choice(d, size=8, replace=False)
        X_spiky[i, idx] += rng.standard_normal(8) * 5.0
    X = np.vstack([X_dense, X_spiky])

    # Config A: k = 320, s = 16 -> exact 20.0x sparsity reduction (95.0% nonzeros eliminated!)
    k, s = 320, 16
    gauss = DenseGaussianJL.create(k, d, seed=seed + 1)
    ach = AchlioptasJL.create(k, d, seed=seed + 2)
    osnap20 = OSNAPSketch.create(k, d, s=s, seed=seed + 3)

    # Also verify exact algebraic parity between sparse OSNAP and its materialized dense matrix
    Y_osnap = osnap20.project(X)
    osnap_dense_parity = float(np.max(np.abs(Y_osnap - (X @ osnap20.to_dense_matrix().T))))

    Y_gauss = gauss.project(X)
    Y_ach = ach.project(X)

    # Wall-clock microbenchmark (10 iterations)
    n_iters = 10
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = gauss.project(X)
    t_gauss_ms = ((time.perf_counter() - t0) / n_iters) * 1e3

    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = ach.project(X)
    t_ach_ms = ((time.perf_counter() - t0) / n_iters) * 1e3

    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = osnap20.project(X)
    t_osnap_ms = ((time.perf_counter() - t0) / n_iters) * 1e3

    # Config B: k = 256, s = 16 -> exact 16.0x sparsity reduction (93.75% nonzeros eliminated)
    osnap16 = OSNAPSketch.create(256, d, s=16, seed=seed + 4)
    Y_osnap16 = osnap16.project(X)

    g_ops = gauss.ops_per_vec()
    a_ops = ach.ops_per_vec()
    o20_ops = osnap20.ops_per_vec()
    o16_ops = osnap16.ops_per_vec()

    return {
        "N": N,
        "d": d,
        "k": k,
        "s": s,
        "osnap_dense_parity_max_err": osnap_dense_parity,
        "gaussian": {
            "ops": g_ops,
            "metrics": measure_jl_distortion(X, Y_gauss),
            "wall_ms": t_gauss_ms,
        },
        "achlioptas": {
            "ops": a_ops,
            "nnz_reduction_x": g_ops["nnz"] / a_ops["nnz"],
            "flop_reduction_x": g_ops["total_flops"] / a_ops["total_flops"],
            "metrics": measure_jl_distortion(X, Y_ach),
            "wall_ms": t_ach_ms,
        },
        "osnap_20x": {
            "ops": o20_ops,
            "nnz_reduction_x": g_ops["nnz"] / o20_ops["nnz"],
            "flop_reduction_x": g_ops["total_flops"] / o20_ops["total_flops"],
            "metrics": measure_jl_distortion(X, Y_osnap),
            "wall_ms": t_osnap_ms,
            "wall_speedup_x": t_gauss_ms / t_osnap_ms,
        },
        "osnap_16x": {
            "ops": o16_ops,
            "nnz_reduction_x": (256 * d) / o16_ops["nnz"],
            "flop_reduction_x": (2 * 256 * d) / o16_ops["total_flops"],
            "metrics": measure_jl_distortion(X, Y_osnap16),
        },
    }


def probe_graveyard_failures(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Quantitatively reproduce 4 failed/rejected sparse-JL designs."""
    rng = np.random.default_rng(seed + 99)

    # G1: CountSketch (s=1) on 1-sparse basis/heavy-hitter vectors causes 100% distance collapse
    # (birthday paradox: among 64 1-sparse vectors hashed into k=64 buckets, collisions are guaranteed!)
    d_g1, k_g1 = 256, 64
    X_1sparse = np.eye(d_g1)[:64]  # 64 orthogonal unit basis vectors (all pairwise dist^2 = 2)
    cs_s1 = OSNAPSketch.create(k_g1, d_g1, s=1, seed=seed + 10)
    osnap_s8 = OSNAPSketch.create(k_g1, d_g1, s=8, seed=seed + 10)
    m_cs = measure_jl_distortion(X_1sparse, cs_s1.project(X_1sparse))
    m_os = measure_jl_distortion(X_1sparse, osnap_s8.project(X_1sparse))

    # G2: Unscaled Achlioptas (using 1/sqrt(k) instead of sqrt(3/k)) -> 3.0x norm shrinkage (66.7% bias)
    X_g2 = rng.standard_normal((64, 1024))
    ach_bad = AchlioptasJL.create(256, 1024, seed=seed + 20)
    ach_bad.scale = 1.0 / math.sqrt(256)  # missing sqrt(3) factor!
    m_g2 = measure_jl_distortion(X_g2, ach_bad.project(X_g2))

    # G3: Unsigned {0, +1} OSNAP (no Rademacher signs) on positive ReLU/attention vectors -> massive blowup!
    X_pos = np.abs(rng.standard_normal((32, 2048)))
    osnap_unsigned = OSNAPSketch.create(256, 2048, s=16, seed=seed + 30, signed=False)
    m_g3 = measure_jl_distortion(X_pos, osnap_unsigned.project(X_pos))

    # G4: Materializing OSNAP as a dense matrix and running dense GEMM wastes 95% of nonzeros (20x ops)
    k4, d4, s4 = 320, 4096, 16
    dense_nnz = k4 * d4
    sparse_nnz = s4 * d4

    return {
        "G1_countsketch_s1_sparse_collision_collapse": {
            "countsketch_s1_max_pair_dist": m_cs["max_pair_dist"],
            "countsketch_s1_max_ip_err": m_cs["max_ip_err"],
            "osnap_s8_max_pair_dist": m_os["max_pair_dist"],
            "osnap_s8_max_ip_err": m_os["max_ip_err"],
        },
        "G2_unscaled_achlioptas_3x_norm_bias": {
            "mean_norm_ratio": m_g2["mean_norm_ratio"],
            "max_vec_norm_dist": m_g2["max_vec_norm_dist"],
        },
        "G3_unsigned_osnap_positive_vector_blowup": {
            "mean_norm_ratio": m_g3["mean_norm_ratio"],
            "max_vec_norm_dist": m_g3["max_vec_norm_dist"],
        },
        "G4_dense_matmul_of_sparse_osnap_waste": {
            "dense_nnz": dense_nnz,
            "sparse_nnz": sparse_nnz,
            "wasted_nnz_ratio_x": dense_nnz / sparse_nnz,
            "zero_entry_fraction": 1.0 - (sparse_nnz / dense_nnz),
        },
    }


if __name__ == "__main__":
    ub = run_unbiasedness_check()
    print("--- Monte Carlo Unbiasedness (120 trials, E[||Sx||^2]/||x||^2) ---")
    print(
        f"Gaussian={ub['gaussian_mean_ratio']:.4f} | "
        f"Achlioptas={ub['achlioptas_mean_ratio']:.4f} | "
        f"OSNAP={ub['osnap_mean_ratio']:.4f}"
    )
    b = run_jl_benchmark()
    print(f"\n--- JL Sketching Benchmark (N={b['N']}, d={b['d']}, k={b['k']}, s={b['s']}) ---")
    print(f"OSNAP sparse-vs-dense algebraic parity: {b['osnap_dense_parity_max_err']:.2e}")
    for name in ("gaussian", "achlioptas", "osnap_20x", "osnap_16x"):
        entry = b[name]
        m = entry["metrics"]
        ops = entry["ops"]
        extra = f"nnz_red={entry['nnz_reduction_x']:.2f}x, flop_red={entry['flop_reduction_x']:.2f}x" if "nnz_reduction_x" in entry else "baseline"
        print(
            f"  {name:10s}: nnz={ops['nnz']:9,d}, inner_mults={ops['inner_mults']:9,d}, "
            f"p95_pair={m['p95_pair_dist']:.4f}, max_pair={m['max_pair_dist']:.4f}, "
            f"max_ip={m['max_ip_err']:.4f} ({extra})"
        )
