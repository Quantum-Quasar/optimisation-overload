"""Pathway D: Small-Model Pareto Frontier Check ("Small-Model Pareto Trap").

At equal total byte budget (strictly accounting for block/row scale & trellis state metadata),
compares a 2-bit larger linear bottleneck layer (rank r_2 ~= 2 * r_4) against a 4-bit smaller
linear bottleneck layer (rank r_4) on end-to-end projection MSE ||W* - U_hat V_hat^T||_F^2 / ||W*||_F^2.

Sweeps:
  - Total byte budgets from 32 KB to 256 KB (d=512 teacher matrix W* with singular values k^-alpha)
  - Spectral decay exponents alpha in {0.5, 0.75, 1.0, 1.25}
  - Quantizers: 2-bit Scalar RTN, 2-bit TCQ (L=6 CUBIC), 2-bit E8, 4-bit MXFP4, 4-bit NF4, 4-bit TCQ
Identifies the exact regime where 2-bit is [NOT PROMISING] (loses to smaller 4-bit at equal bytes).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from pathway_a_rate_distortion import (
    max_e8_shell_for_rate,
    quantize_mxfp4_block,
    quantize_nf4_block,
    quantize_rtn_block,
)
from tcq_bindings import MODE_CUBIC, e8_quantize, viterbi_encode


def quantize_matrix(M: np.ndarray, method: str) -> Tuple[np.ndarray, float]:
    """Quantize a 2D matrix M [rows, cols] and return (M_hat, effective_bpw_including_metadata)."""
    rows, cols = M.shape
    if method == "INT2_RTN":
        # blk-128 + FP16 scale -> 2 + 16/128 = 2.125 bpw
        flat = M.reshape(-1)
        pad = (128 - (flat.size % 128)) % 128
        if pad:
            flat_p = np.pad(flat, (0, pad))
        else:
            flat_p = flat
        q = quantize_rtn_block(flat_p, K=2, block_size=128)[: flat.size].reshape(rows, cols)
        return q.astype(np.float32), 2.125

    elif method == "TCQ2_L6":
        # L=6, K=2, block T=256 (or cols) + FP16 row scale per 256 weights -> 2 + (6+16)/256 = 2.086 bpw
        flat = M.reshape(-1).astype(np.float32)
        T = 256
        pad = (T - (flat.size % T)) % T
        fp = np.pad(flat, (0, pad)) if pad else flat
        blocks = fp.reshape(-1, T)
        b_std = np.std(blocks, axis=1, keepdims=True)
        _, _, q_norm = viterbi_encode(
            blocks / np.maximum(b_std, 1e-8), L=6, K=2, mode=MODE_CUBIC, seed=12345, scale=0.955
        )
        q = (q_norm * b_std).reshape(-1)[: flat.size].reshape(rows, cols)
        return q.astype(np.float32), 2.0 + (6.0 + 16.0) / 256.0

    elif method == "E8_2BIT":
        # 2.0 bpw + FP16 scale per 256 weights -> 2.0625 bpw
        flat = M.reshape(-1).astype(np.float32)
        T = 256
        pad = (T - (flat.size % T)) % T
        fp = np.pad(flat, (0, pad)) if pad else flat
        blocks = fp.reshape(-1, T)
        b_std = np.std(blocks, axis=1, keepdims=True)
        max_m, exact_bpw = max_e8_shell_for_rate(2)
        q_norm = e8_quantize(blocks / np.maximum(b_std, 1e-8), scale=0.89, max_norm2=float(2 * max_m))
        q = (q_norm * b_std).reshape(-1)[: flat.size].reshape(rows, cols)
        return q.astype(np.float32), exact_bpw + 16.0 / 256.0

    elif method == "MXFP4":
        # blk-32 E8M0 -> 4.25 bpw
        flat = M.reshape(-1)
        pad = (32 - (flat.size % 32)) % 32
        fp = np.pad(flat, (0, pad)) if pad else flat
        q = quantize_mxfp4_block(fp, block_size=32)[: flat.size].reshape(rows, cols)
        return q.astype(np.float32), 4.25

    elif method == "NF4":
        # blk-64 -> 4.25 bpw
        flat = M.reshape(-1)
        pad = (64 - (flat.size % 64)) % 64
        fp = np.pad(flat, (0, pad)) if pad else flat
        q = quantize_nf4_block(fp, block_size=64)[: flat.size].reshape(rows, cols)
        return q.astype(np.float32), 4.25

    elif method == "TCQ4_L6":
        # L=6, K=4, T=256 + FP16 scale -> 4.086 bpw
        flat = M.reshape(-1).astype(np.float32)
        T = 256
        pad = (T - (flat.size % T)) % T
        fp = np.pad(flat, (0, pad)) if pad else flat
        blocks = fp.reshape(-1, T)
        b_std = np.std(blocks, axis=1, keepdims=True)
        _, _, q_norm = viterbi_encode(
            blocks / np.maximum(b_std, 1e-8), L=6, K=4, mode=MODE_CUBIC, seed=12345, scale=0.995
        )
        q = (q_norm * b_std).reshape(-1)[: flat.size].reshape(rows, cols)
        return q.astype(np.float32), 4.0 + (6.0 + 16.0) / 256.0

    raise ValueError(f"Unknown method: {method}")


BPW_TABLE = {
    "INT2_RTN": 2.125,
    "TCQ2_L6": 2.0 + 22.0 / 256.0,
    "E8_2BIT": 1.974 + 16.0 / 256.0,
    "MXFP4": 4.25,
    "NF4": 4.25,
    "TCQ4_L6": 4.0 + 22.0 / 256.0,
}


def run_pathway_d(d: int = 512, seed: int = 42) -> Dict:
    rng = np.random.default_rng(seed)
    # Random orthogonal bases U, Vt for teacher W* = U diag(s) Vt
    U_full, _ = np.linalg.qr(rng.standard_normal((d, d)))
    V_full, _ = np.linalg.qr(rng.standard_normal((d, d)))

    alphas = [0.5, 0.75, 1.0, 1.25]
    # Total byte budgets for the bottleneck factors (U_r [d, r] + V_r [d, r] = 2 * d * r weights)
    # At d=512: 2*d*r = 1024*r weights. At 4.25 bpw, r=32 is 17.4 KB, r=64 is 34.8 KB, r=128 is 69.6 KB, r=256 is 139.3 KB
    budgets_kb = [16, 32, 64, 128, 192]
    methods = ["INT2_RTN", "TCQ2_L6", "E8_2BIT", "MXFP4", "NF4", "TCQ4_L6"]

    rows: List[Dict] = []

    for alpha in alphas:
        s = np.power(np.arange(1, d + 1, dtype=np.float64), -alpha)
        s = s / np.sqrt(np.sum(s ** 2))  # ||W*||_F^2 = 1.0 exactly
        W_star = (U_full * s[None, :]) @ V_full.T

        for b_kb in budgets_kb:
            budget_bits = b_kb * 1024 * 8
            for m in methods:
                bpw = BPW_TABLE[m]
                # Max rank r such that 2 * d * r * bpw <= budget_bits, capped at d
                r = min(d, max(1, int(budget_bits // (2 * d * bpw))))
                # Balanced SVD factors stored per-channel (row k = k-th singular vector of length d=512,
                # so each channel has uniform i.i.d. Gaussian statistics, matching real LLM per-channel scaling)
                sqrt_s = np.sqrt(s[:r])
                A_T = (U_full[:, :r].T * sqrt_s[:, None]).astype(np.float32)  # [r, d]
                B_T = (V_full[:, :r].T * sqrt_s[:, None]).astype(np.float32)  # [r, d]

                # Truncation-only (FP32) baseline at rank r
                trunc_mse = float(np.sum(s[r:] ** 2))

                A_T_hat, actual_bpw = quantize_matrix(A_T, m)
                B_T_hat, _ = quantize_matrix(B_T, m)
                W_hat = A_T_hat.astype(np.float64).T @ B_T_hat.astype(np.float64)
                total_mse = float(np.sum((W_star - W_hat) ** 2))  # normalized since ||W*||_F^2 = 1
                quant_mse = total_mse - trunc_mse
                actual_kb = (2 * d * r * actual_bpw) / (8.0 * 1024.0)

                rows.append({
                    "alpha": alpha,
                    "budget_kb": b_kb,
                    "method": m,
                    "bits_nominal": 2 if m in ("INT2_RTN", "TCQ2_L6", "E8_2BIT") else 4,
                    "bpw": round(actual_bpw, 4),
                    "rank_r": r,
                    "actual_kb": round(actual_kb, 2),
                    "trunc_mse": trunc_mse,
                    "quant_mse": quant_mse,
                    "total_mse": total_mse,
                })

    # Compute Pareto winner at each (alpha, budget_kb)
    summary: List[Dict] = []
    for alpha in alphas:
        for b_kb in budgets_kb:
            sub = [r for r in rows if r["alpha"] == alpha and r["budget_kb"] == b_kb]
            by_m = {r["method"]: r for r in sub}
            best_overall = min(sub, key=lambda r: r["total_mse"])
            tcq2_beats_mxfp4 = by_m["TCQ2_L6"]["total_mse"] < by_m["MXFP4"]["total_mse"]
            tcq2_beats_nf4 = by_m["TCQ2_L6"]["total_mse"] < by_m["NF4"]["total_mse"]
            int2_beats_mxfp4 = by_m["INT2_RTN"]["total_mse"] < by_m["MXFP4"]["total_mse"]
            summary.append({
                "alpha": alpha,
                "budget_kb": b_kb,
                "best_method": best_overall["method"],
                "best_mse": round(best_overall["total_mse"], 5),
                "tcq2_mse": round(by_m["TCQ2_L6"]["total_mse"], 5),
                "int2_mse": round(by_m["INT2_RTN"]["total_mse"], 5),
                "mxfp4_mse": round(by_m["MXFP4"]["total_mse"], 5),
                "nf4_mse": round(by_m["NF4"]["total_mse"], 5),
                "tcq4_mse": round(by_m["TCQ4_L6"]["total_mse"], 5),
                "tcq2_beats_mxfp4": tcq2_beats_mxfp4,
                "tcq2_beats_nf4": tcq2_beats_nf4,
                "int2_beats_mxfp4": int2_beats_mxfp4,
            })

    return {"d": d, "results": rows, "pareto_summary": summary}


if __name__ == "__main__":
    out = run_pathway_d()
    print(
        f"{'alpha':>5} | {'Budget':>6} | {'INT2':>8} | {'TCQ2':>8} | {'MXFP4':>8} | "
        f"{'NF4':>8} | {'TCQ4':>8} | {'Winner':<8} | {'TCQ2<MXFP4?':>11}"
    )
    print("-" * 92)
    for s in out["pareto_summary"]:
        print(
            f"{s['alpha']:>5.2f} | {s['budget_kb']:>4}KB | {s['int2_mse']:>8.5f} | {s['tcq2_mse']:>8.5f} | "
            f"{s['mxfp4_mse']:>8.5f} | {s['nf4_mse']:>8.5f} | {s['tcq4_mse']:>8.5f} | "
            f"{s['best_method']:<8} | {str(s['tcq2_beats_mxfp4']):>11}"
        )
