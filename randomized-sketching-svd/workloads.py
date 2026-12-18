"""AI compression workloads & stress-test benchmarks for RandNLA sketching.

Workloads:
1. KV-Cache Low-Rank Sketching (spectral decay alpha in {0.5, 1.0, 2.0} + needle/outlier keys)
2. Gradient / GaLore-style Subspace Projection (drifting low-rank gradients + noise)
3. Attention-Score Matrix Sketching & Leverage-Score Sampling (low vs high coherence;
   both subspace projection ||P - QQ^T P||_F / ||P||_F and attention output ||PV - (PS)(S^T V)||_F / ||PV||_F)
4. Wall-Clock Speedup & BLAS GEMM vs SRHT / CountSketch Crossover (dense & sparse)
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import sparse

from sketches import (
    approx_column_leverage_scores,
    countsketch_right,
    countsketch_sparse_matrix,
    exact_column_leverage_scores,
    exact_truncated_svd,
    fwht_last_axis,
    gaussian_sketch_right,
    hmt_randomized_svd,
    hmt_theoretical_bounds,
    reconstruct_low_rank,
    srht_sketch_right,
    subspace_alignment,
)


# ---------------------------------------------------------------------------
# Workload 1: KV-Cache Low-Rank Sketching (Spectral Decay + Needle Outliers)
# ---------------------------------------------------------------------------

def make_powerlaw_matrix(
    m: int, n: int, alpha: float, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate m x n matrix with exact power-law singular values sigma_i = i^{-alpha}."""
    r = min(m, n)
    Q_u, _ = np.linalg.qr(rng.standard_normal((m, r)), mode="reduced")
    Q_v, _ = np.linalg.qr(rng.standard_normal((n, r)), mode="reduced")
    s = np.arange(1, r + 1, dtype=np.float64) ** (-alpha)
    A = (Q_u * s[np.newaxis, :]) @ Q_v.T
    return A, s


def run_kv_cache_spectral_decay(
    m: int = 512,
    n: int = 256,
    k: int = 16,
    alphas: Tuple[float, ...] = (0.5, 1.0, 2.0),
    qs: Tuple[int, ...] = (0, 1, 2),
    ps: Tuple[int, ...] = (0, 8, 16),
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark HMT (Gaussian, SRHT, CountSketch) vs Exact SVD across spectral decay alpha."""
    rng_mat = np.random.default_rng(seed)
    results: Dict[str, Any] = {"config": {"m": m, "n": n, "k": k}, "by_alpha": {}}

    for alpha in alphas:
        A, s_true = make_powerlaw_matrix(m, n, alpha, rng_mat)
        norm_A = float(np.linalg.norm(A, "fro"))
        opt_frob = float(np.linalg.norm(s_true[k:]))
        opt_spec = float(s_true[k])

        alpha_entry: Dict[str, Any] = {
            "alpha": alpha,
            "norm_A": norm_A,
            "opt_rel_frob": opt_frob / norm_A,
            "opt_frob": opt_frob,
            "opt_spec": opt_spec,
            "hmt_grid": [],
            "sketch_comparison": [],
        }

        for q in qs:
            for p in ps:
                rng = np.random.default_rng(seed + int(alpha * 100) + q * 31 + p)
                U, s, Vt = hmt_randomized_svd(A, k=k, p=p, q=q, sketch="gaussian", rng=rng)
                E = A - reconstruct_low_rank(U, s, Vt)
                frob_err = float(np.linalg.norm(E, "fro"))
                spec_err = float(np.linalg.norm(E, 2))
                bounds = hmt_theoretical_bounds(s_true, k=k, p=p, q=q)
                alpha_entry["hmt_grid"].append({
                    "q": q,
                    "p": p,
                    "rel_frob": frob_err / norm_A,
                    "frob_excess": frob_err / opt_frob,
                    "spec_excess": spec_err / opt_spec,
                    "theo_frob_factor_q0": bounds["hmt_frob_factor_q0"],
                    "theo_spec_factor": bounds["hmt_spec_factor"],
                })

        for sketch in ("gaussian", "srht", "countsketch"):
            for q in (0, 1):
                rng = np.random.default_rng(seed + 999 + int(alpha * 100) + q * 17)
                U, s, Vt = hmt_randomized_svd(A, k=k, p=16, q=q, sketch=sketch, rng=rng)
                E = A - reconstruct_low_rank(U, s, Vt)
                frob_err = float(np.linalg.norm(E, "fro"))
                spec_err = float(np.linalg.norm(E, 2))
                alpha_entry["sketch_comparison"].append({
                    "sketch": sketch,
                    "q": q,
                    "p": 16,
                    "rel_frob": frob_err / norm_A,
                    "frob_excess": frob_err / opt_frob,
                    "spec_excess": spec_err / opt_spec,
                })

        results["by_alpha"][str(alpha)] = alpha_entry

    return results


def run_kv_needle_outlier_stress(
    seq_len: int = 512,
    d_head: int = 128,
    k: int = 16,
    n_needles: int = 8,
    needle_norm: float = 15.0,
    s_sketch: int = 24,
    n_trials: int = 25,
    seed: int = 101,
) -> Dict[str, Any]:
    """Stress test sparse needle/outlier KV rows under left-sketching (compressing seq_len)."""
    rng_mat = np.random.default_rng(seed)
    K_bg, _ = make_powerlaw_matrix(seq_len, d_head, alpha=1.2, rng=rng_mat)
    K_bg *= 5.0 / np.linalg.norm(K_bg, "fro")

    needle_idx = np.linspace(10, seq_len - 10, n_needles, dtype=int)
    Q_needles, _ = np.linalg.qr(rng_mat.standard_normal((d_head, n_needles)), mode="reduced")
    K = K_bg.copy()
    for i, row_i in enumerate(needle_idx):
        K[row_i, :] = needle_norm * Q_needles[:, i]

    U_ex, s_ex, Vt_ex = exact_truncated_svd(K, k)
    K_ex = reconstruct_low_rank(U_ex, s_ex, Vt_ex)
    exact_needle_rel_err = float(
        np.linalg.norm(K[needle_idx] - K_ex[needle_idx], "fro")
        / np.linalg.norm(K[needle_idx], "fro")
    )
    exact_total_rel_err = float(np.linalg.norm(K - K_ex, "fro") / np.linalg.norm(K, "fro"))

    p_no_coll = 1.0
    for i in range(n_needles):
        p_no_coll *= max(0.0, (s_sketch - i) / s_sketch)
    theo_collision_prob = 1.0 - p_no_coll

    methods = ("countsketch", "countsketch_precond", "srht", "gaussian")
    stats: Dict[str, Any] = {}

    for method in methods:
        needle_errs = []
        total_errs = []
        for t in range(n_trials):
            rng = np.random.default_rng(seed + 1000 + t * 13)
            if method == "countsketch":
                Y_T = countsketch_right(K.T, s_sketch, rng)
            elif method == "srht":
                Y_T = srht_sketch_right(K.T, s_sketch, rng)
            elif method == "gaussian":
                Y_T = gaussian_sketch_right(K.T, s_sketch, rng)
            elif method == "countsketch_precond":
                row_norms2 = np.sum(K ** 2, axis=1)
                h = n_needles
                heavy_idx = np.argpartition(row_norms2, -h)[-h:]
                mask = np.ones(seq_len, dtype=bool)
                mask[heavy_idx] = False
                Y_heavy_T = K[heavy_idx, :].T
                Y_bulk_T = countsketch_right(K[mask, :].T, s_sketch - h, rng)
                Y_T = np.hstack([Y_heavy_T, Y_bulk_T])
            else:
                raise ValueError(method)

            Q, _ = np.linalg.qr(Y_T, mode="reduced")
            B = K @ Q
            Ub, sb, Vtb = np.linalg.svd(B, full_matrices=False)
            K_hat = (Ub[:, :k] * sb[:k][np.newaxis, :]) @ (Vtb[:k, :] @ Q.T)

            n_err = float(
                np.linalg.norm(K[needle_idx] - K_hat[needle_idx], "fro")
                / np.linalg.norm(K[needle_idx], "fro")
            )
            t_err = float(np.linalg.norm(K - K_hat, "fro") / np.linalg.norm(K, "fro"))
            needle_errs.append(n_err)
            total_errs.append(t_err)

        stats[method] = {
            "mean_needle_rel_err": float(np.mean(needle_errs)),
            "max_needle_rel_err": float(np.max(needle_errs)),
            "p95_needle_rel_err": float(np.percentile(needle_errs, 95)),
            "mean_total_rel_err": float(np.mean(total_errs)),
            "failure_rate_gt_10pct": float(np.mean(np.array(needle_errs) > 0.10)),
        }

    return {
        "config": {
            "seq_len": seq_len,
            "d_head": d_head,
            "k": k,
            "n_needles": n_needles,
            "s_sketch": s_sketch,
            "n_trials": n_trials,
        },
        "theo_birthday_collision_prob": theo_collision_prob,
        "exact_needle_rel_err": exact_needle_rel_err,
        "exact_total_rel_err": exact_total_rel_err,
        "methods": stats,
    }


# ---------------------------------------------------------------------------
# Workload 2: Gradient / GaLore-Style Subspace Projection
# ---------------------------------------------------------------------------

def run_galore_gradient_workload(
    m: int = 512,
    n: int = 256,
    k: int = 16,
    n_steps: int = 60,
    update_every: int = 10,
    drift_rate: float = 0.018,
    noise_std: float = 0.005,
    seed: int = 202,
) -> Dict[str, Any]:
    """Simulate GaLore-style periodic low-rank gradient subspace projection.

    Gradients G_t = U_t diag(s) V_t^T + E_t where the dominant rank-k subspace
    drifts smoothly per step and E_t is isotropic stochastic mini-batch noise
    (SNR ~ 2.1, so rank-k signal carries ~81% of total gradient energy).
    """
    rng = np.random.default_rng(seed)
    U_cur, _ = np.linalg.qr(rng.standard_normal((m, k)), mode="reduced")
    V_cur, _ = np.linalg.qr(rng.standard_normal((n, k)), mode="reduced")
    s_sig = 2.0 * (np.arange(1, k + 1, dtype=np.float64) ** (-0.75))

    grads: List[np.ndarray] = []
    sig_grads: List[np.ndarray] = []
    true_Us: List[np.ndarray] = []

    for _ in range(n_steps):
        G_sig = (U_cur * s_sig[np.newaxis, :]) @ V_cur.T
        E_t = rng.normal(0.0, noise_std, size=(m, n))
        grads.append(G_sig + E_t)
        sig_grads.append(G_sig)
        true_Us.append(U_cur.copy())

        U_cur, _ = np.linalg.qr(U_cur + drift_rate * rng.standard_normal((m, k)), mode="reduced")
        V_cur, _ = np.linalg.qr(V_cur + drift_rate * rng.standard_normal((n, k)), mode="reduced")

    strategies = (
        "exact_svd",
        "hmt_q0_p8",
        "hmt_q1_p8",
        "hmt_q2_p8",
        "warm_start_q1",
        "stale_frozen",
    )
    out: Dict[str, Any] = {
        "config": {
            "m": m,
            "n": n,
            "k": k,
            "n_steps": n_steps,
            "update_every": update_every,
            "drift_rate": drift_rate,
            "noise_std": noise_std,
        },
        "strategies": {},
    }

    for strat in strategies:
        rng_s = np.random.default_rng(seed + 777)
        P_cur: np.ndarray | None = None
        Q_warm: np.ndarray | None = None
        aligns = []
        proj_errs = []
        sig_captures = []
        t_start = time.perf_counter()

        for t in range(n_steps):
            G_t = grads[t]
            need_update = (t == 0) or (strat != "stale_frozen" and (t % update_every == 0))
            if need_update:
                if strat == "exact_svd":
                    P_cur, _, _ = exact_truncated_svd(G_t, k)
                elif strat == "hmt_q0_p8":
                    P_cur, _, _ = hmt_randomized_svd(G_t, k=k, p=8, q=0, sketch="gaussian", rng=rng_s)
                elif strat == "hmt_q1_p8":
                    P_cur, _, _ = hmt_randomized_svd(G_t, k=k, p=8, q=1, sketch="gaussian", rng=rng_s)
                elif strat == "hmt_q2_p8":
                    P_cur, _, _ = hmt_randomized_svd(G_t, k=k, p=8, q=2, sketch="gaussian", rng=rng_s)
                elif strat == "warm_start_q1":
                    # Maintain oversampled basis Q_warm (width k+8) across updates:
                    # 1 power step from previous basis tracks drifted subspace without fresh sketch.
                    if Q_warm is None:
                        Q_warm, _, _ = hmt_randomized_svd(G_t, k=k + 8, p=0, q=1, sketch="gaussian", rng=rng_s)
                    else:
                        Z, _ = np.linalg.qr(G_t.T @ Q_warm, mode="reduced")
                        Q_warm, _ = np.linalg.qr(G_t @ Z, mode="reduced")
                        B = Q_warm.T @ G_t
                        U_tilde, _, _ = np.linalg.svd(B, full_matrices=False)
                        Q_warm = Q_warm @ U_tilde
                    P_cur = Q_warm[:, :k]
                elif strat == "stale_frozen":
                    P_cur, _, _ = exact_truncated_svd(G_t, k)

            assert P_cur is not None
            mean_cos2, _ = subspace_alignment(true_Us[t], P_cur)
            G_proj = P_cur @ (P_cur.T @ G_t)
            rel_err = float(np.linalg.norm(G_t - G_proj, "fro") / np.linalg.norm(G_t, "fro"))
            sig_cap = float(
                np.linalg.norm(P_cur.T @ sig_grads[t], "fro")
                / np.linalg.norm(sig_grads[t], "fro")
            )
            aligns.append(mean_cos2)
            proj_errs.append(rel_err)
            sig_captures.append(sig_cap)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        out["strategies"][strat] = {
            "mean_alignment": float(np.mean(aligns)),
            "final_alignment": float(aligns[-1]),
            "mean_rel_proj_err": float(np.mean(proj_errs)),
            "mean_sig_capture": float(np.mean(sig_captures)),
            "final_sig_capture": float(sig_captures[-1]),
            "total_time_ms": elapsed_ms,
        }

    exact_ms = out["strategies"]["exact_svd"]["total_time_ms"]
    for strat in strategies:
        out["strategies"][strat]["speedup_vs_exact"] = (
            exact_ms / max(out["strategies"][strat]["total_time_ms"], 1e-9)
        )
    return out


# ---------------------------------------------------------------------------
# Workload 3: Attention-Score Matrix Sketching & Leverage-Score Sampling
# ---------------------------------------------------------------------------

def _make_attention_matrix(
    seq_len: int,
    d_k: int,
    high_coherence: bool,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct softmax attention matrix P in R^{L x L} and value matrix V in R^{L x d_v}."""
    Q = rng.standard_normal((seq_len, d_k))
    K = rng.standard_normal((seq_len, d_k))
    logits = (Q @ K.T) / math.sqrt(d_k)

    if high_coherence:
        # 4 attention-sink / needle columns with strong positive logit bias
        logits[:, :4] += 6.5
        logits *= 1.3
    else:
        logits *= 0.6

    logits -= np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    P = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    V = rng.standard_normal((seq_len, 64))
    return P, V


def _column_sample_matmul(
    P: np.ndarray, V: np.ndarray, probs: np.ndarray, s: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (P_sub, O_hat) for importance-sampled columns of P and rows of V."""
    n = P.shape[1]
    idx = rng.choice(n, size=s, replace=True, p=probs)
    scales = 1.0 / (s * probs[idx])
    P_sub = P[:, idx] * np.sqrt(scales)[np.newaxis, :]
    O_hat = (P[:, idx] * scales[np.newaxis, :]) @ V[idx, :]
    return P_sub, O_hat


def run_attention_leverage_workload(
    seq_len: int = 512,
    d_k: int = 64,
    k_lev: int = 16,
    sketch_sizes: Tuple[int, ...] = (16, 32, 64),
    n_trials: int = 20,
    seed: int = 303,
) -> Dict[str, Any]:
    """Compare Uniform vs Exact Leverage vs Approx Leverage vs SRHT vs CountSketch.

    Evaluates BOTH:
      1. Attention-matrix subspace projection error: ||P - Q Q^T P||_F / ||P||_F
      2. Attention-output matmul error: ||P V - (P S)(S^T V)||_F / ||P V||_F
    """
    rng_mat = np.random.default_rng(seed)
    results: Dict[str, Any] = {
        "config": {"seq_len": seq_len, "d_k": d_k, "k_lev": k_lev, "n_trials": n_trials},
        "regimes": {},
    }

    for regime_name, high_coh in (("low_coherence", False), ("high_coherence", True)):
        P, V = _make_attention_matrix(seq_len, d_k, high_coherence=high_coh, rng=rng_mat)
        O_true = P @ V
        norm_P = float(np.linalg.norm(P, "fro"))
        norm_O = float(np.linalg.norm(O_true, "fro"))

        # Exact Eckart-Young rank-16 error on P for reference
        U_ex, s_ex, Vt_ex = exact_truncated_svd(P, k_lev)
        ey_subspace_err = float(
            np.linalg.norm(P - reconstruct_low_rank(U_ex, s_ex, Vt_ex), "fro") / norm_P
        )

        lev_exact = exact_column_leverage_scores(P, k=k_lev)
        coherence = float((seq_len / k_lev) * np.max(lev_exact))
        p_uniform = np.full(seq_len, 1.0 / seq_len)
        p_lev_exact = lev_exact / np.sum(lev_exact)

        rng_lev = np.random.default_rng(seed + 55)
        lev_approx = approx_column_leverage_scores(P, k=k_lev, p=8, q=1, sketch="srht", rng=rng_lev)
        p_lev_approx = lev_approx / np.sum(lev_approx)
        lev_tvd = float(0.5 * np.sum(np.abs(p_lev_exact - p_lev_approx)))

        regime_res: Dict[str, Any] = {
            "coherence_mu": coherence,
            "top4_lev_mass": float(np.sum(np.sort(p_lev_exact)[-4:])),
            "approx_lev_tvd": lev_tvd,
            "ey_rank16_subspace_err": ey_subspace_err,
            "by_s": {},
        }

        for s in sketch_sizes:
            s_entry: Dict[str, Any] = {}
            for method in ("uniform", "exact_leverage", "approx_leverage", "srht", "countsketch"):
                sub_errs = []
                mm_errs = []
                for t in range(n_trials):
                    rng_t = np.random.default_rng(seed + 4000 + s * 100 + t)
                    if method == "uniform":
                        P_s, O_hat = _column_sample_matmul(P, V, p_uniform, s, rng_t)
                    elif method == "exact_leverage":
                        P_s, O_hat = _column_sample_matmul(P, V, p_lev_exact, s, rng_t)
                    elif method == "approx_leverage":
                        P_s, O_hat = _column_sample_matmul(P, V, p_lev_approx, s, rng_t)
                    elif method == "srht":
                        n_pad = 1 << (seq_len - 1).bit_length()
                        signs = rng_t.choice(np.array([-1.0, 1.0]), size=seq_len)
                        idx = rng_t.choice(n_pad, size=s, replace=(s > n_pad))
                        scale = math.sqrt(n_pad / s)
                        P_s = fwht_last_axis(P * signs[np.newaxis, :])[:, idx] * scale
                        Vt_s = fwht_last_axis(V.T * signs[np.newaxis, :])[:, idx] * scale
                        O_hat = P_s @ Vt_s.T
                    elif method == "countsketch":
                        S = countsketch_sparse_matrix(seq_len, s, rng_t)
                        S_T = S.T.tocsr()
                        P_s = (S_T @ P.T).T
                        V_s = S_T @ V
                        O_hat = P_s @ V_s
                    else:
                        raise ValueError(method)

                    Q_s, _ = np.linalg.qr(P_s, mode="reduced")
                    sub_err = float(np.linalg.norm(P - Q_s @ (Q_s.T @ P), "fro") / norm_P)
                    mm_err = float(np.linalg.norm(O_true - O_hat, "fro") / norm_O)
                    sub_errs.append(sub_err)
                    mm_errs.append(mm_err)

                s_entry[method] = {
                    "subspace_mean_err": float(np.mean(sub_errs)),
                    "subspace_max_err": float(np.max(sub_errs)),
                    "matmul_mean_err": float(np.mean(mm_errs)),
                    "matmul_max_err": float(np.max(mm_errs)),
                }
            regime_res["by_s"][str(s)] = s_entry

        results["regimes"][regime_name] = regime_res

    return results


# ---------------------------------------------------------------------------
# Stress Test 4: Wall-Clock Speedup & BLAS GEMM vs SRHT / CountSketch Crossover
# ---------------------------------------------------------------------------

def _bench_median_ms(fn, repeats: int = 5) -> float:
    fn()  # warmup
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def run_speedup_and_crossover_benchmark(
    k: int = 16,
    p: int = 8,
    seed: int = 404,
) -> Dict[str, Any]:
    """Measure wall-clock SVD speedups and pure-sketch BLAS GEMM vs SRHT/CountSketch crossover."""
    rng = np.random.default_rng(seed)
    dense_shapes = [(128, 128), (256, 256), (512, 512), (1024, 1024)]
    s = k + p

    dense_results = []
    for m, n in dense_shapes:
        A = rng.standard_normal((m, n))
        repeats = 5 if m <= 512 else 3

        t_exact = _bench_median_ms(lambda: exact_truncated_svd(A, k), repeats=repeats)
        t_hmt_g_q0 = _bench_median_ms(
            lambda: hmt_randomized_svd(A, k=k, p=p, q=0, sketch="gaussian", rng=np.random.default_rng(1)),
            repeats=repeats,
        )
        t_hmt_g_q1 = _bench_median_ms(
            lambda: hmt_randomized_svd(A, k=k, p=p, q=1, sketch="gaussian", rng=np.random.default_rng(1)),
            repeats=repeats,
        )
        t_hmt_srht_q0 = _bench_median_ms(
            lambda: hmt_randomized_svd(A, k=k, p=p, q=0, sketch="srht", rng=np.random.default_rng(1)),
            repeats=repeats,
        )
        t_hmt_cs_q0 = _bench_median_ms(
            lambda: hmt_randomized_svd(A, k=k, p=p, q=0, sketch="countsketch", rng=np.random.default_rng(1)),
            repeats=repeats,
        )

        t_sk_gauss = _bench_median_ms(
            lambda: gaussian_sketch_right(A, s, np.random.default_rng(1)), repeats=repeats
        )
        t_sk_srht = _bench_median_ms(
            lambda: srht_sketch_right(A, s, np.random.default_rng(1)), repeats=repeats
        )
        t_sk_cs = _bench_median_ms(
            lambda: countsketch_right(A, s, np.random.default_rng(1)), repeats=repeats
        )

        dense_results.append({
            "shape": f"{m}x{n}",
            "m": m,
            "n": n,
            "exact_svd_ms": t_exact,
            "hmt_gauss_q0_ms": t_hmt_g_q0,
            "hmt_gauss_q1_ms": t_hmt_g_q1,
            "hmt_srht_q0_ms": t_hmt_srht_q0,
            "hmt_cs_q0_ms": t_hmt_cs_q0,
            "speedup_hmt_gauss_q0": t_exact / max(t_hmt_g_q0, 1e-9),
            "speedup_hmt_gauss_q1": t_exact / max(t_hmt_g_q1, 1e-9),
            "sketch_only_gauss_ms": t_sk_gauss,
            "sketch_only_srht_ms": t_sk_srht,
            "sketch_only_cs_ms": t_sk_cs,
            "srht_over_gauss_ratio": t_sk_srht / max(t_sk_gauss, 1e-9),
        })

    m_sp, n_sp, density = 2048, 2048, 0.005
    A_sp = sparse.random(m_sp, n_sp, density=density, format="csr", random_state=seed)
    t_sp_cs = _bench_median_ms(
        lambda: countsketch_right(A_sp, s, np.random.default_rng(1)), repeats=5
    )
    t_sp_gauss = _bench_median_ms(
        lambda: gaussian_sketch_right(A_sp, s, np.random.default_rng(1)), repeats=5
    )
    t_sp_srht = _bench_median_ms(
        lambda: srht_sketch_right(A_sp, s, np.random.default_rng(1)), repeats=3
    )

    return {
        "config": {"k": k, "p": p, "s": s},
        "dense": dense_results,
        "sparse_2048_0p5pct": {
            "nnz": int(A_sp.nnz),
            "density": density,
            "countsketch_ms": t_sp_cs,
            "gaussian_ms": t_sp_gauss,
            "srht_ms": t_sp_srht,
            "cs_speedup_vs_gauss": t_sp_gauss / max(t_sp_cs, 1e-9),
            "cs_speedup_vs_srht": t_sp_srht / max(t_sp_cs, 1e-9),
        },
    }
