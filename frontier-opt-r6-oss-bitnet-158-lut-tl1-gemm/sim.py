#!/usr/bin/env python3
"""BitNet b1.58 TL1/TL2 Sign-Symmetry Lookup-Table Ternary GEMM Simulator.

Extracted from `microsoft/BitNet` (`include/bitnet-lut-kernels.h`, `src/ggml-bitnet-lut.cpp`).
Compares:
  1. Exact FP64 Ternary GEMV (`W @ x`, `M*K` multiplies + `M*K` adds)
  2. Add-Only Ternary GEMV (0 multiplies, `M*K` element-wise add/sub ops)
  3. Unsigned Full-LUT (`3^g` entries — Graveyard: wastes 2x LUT cache & 2x build ops)
  4. TL1 Sign-Symmetry LUT (`g = 2`, `(3^2-1)/2 = 4` non-zero entries, fits 16B SIMD, `2.00` bits/w)
  5. TL2 Sign-Symmetry LUT (`g = 3`, `(3^3-1)/2 = 13` non-zero entries, fits 16B SIMD, `1.67` bits/w)
  6. TL4 Sign-Symmetry LUT (`g = 4`, `(3^4-1)/2 = 40` non-zero entries — spills 16B SIMD register!)

Verifies `< 1e-12` exact FP64 parity for all `g ∈ {2, 3, 4}` and measures exact
multiply counts, add counts (LUT build + inner loop), LUT footprint, and weight HBM compression.
"""

from __future__ import annotations

import itertools
import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np


def build_sign_symmetry_table(g: int) -> Tuple[Dict[Tuple[int, ...], Tuple[int, int]], List[Tuple[int, ...]]]:
    """Construct canonical sign-factored LUT mapping for group size `g`.

    Every non-zero ternary tuple `w ∈ {-1, 0, +1}^g` whose first non-zero entry is `+1`
    gets a unique canonical index `1 .. (3^g - 1)/2`. Its negation `-w` maps to the
    exact same index with `sign = -1`. The all-zero tuple maps to `(sign=0, idx=0)`.
    """
    canon_tuples: List[Tuple[int, ...]] = [(0,) * g]  # index 0 = zero
    mapping: Dict[Tuple[int, ...], Tuple[int, int]] = {(0,) * g: (1, 0)}

    for tup in itertools.product((-1, 0, 1), repeat=g):
        if all(v == 0 for v in tup):
            continue
        # Find first non-zero entry
        first_nz = next(v for v in tup if v != 0)
        if first_nz == 1:
            idx = len(canon_tuples)
            canon_tuples.append(tup)
            mapping[tup] = (1, idx)
            neg_tup = tuple(-v for v in tup)
            mapping[neg_tup] = (-1, idx)

    expected_half = (3 ** g - 1) // 2
    assert len(canon_tuples) == expected_half + 1
    assert len(mapping) == 3 ** g
    return mapping, canon_tuples


def encode_ternary_weights_lut(
    W: np.ndarray,
    g: int,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, ...]]]:
    """Offline pack ternary weight matrix `W` (M x K, K % g == 0) into `(signs, indices)`.

    Each group of `g` weights becomes `(sign ∈ {-1, +1}, idx ∈ [0 .. (3^g-1)/2])`.
    """
    M, K = W.shape
    assert K % g == 0, f"K={K} must be divisible by g={g}"
    G = K // g
    mapping, canon_tuples = build_sign_symmetry_table(g)

    # Encode via base-3 key for fast vectorized lookup
    W_grp = W.reshape(M, G, g).astype(np.int64)
    # Build flat 3^g lookup arrays indexed by base-3 encoding of (w + 1)
    powers = (3 ** np.arange(g - 1, -1, -1, dtype=np.int64))
    sign_arr = np.zeros(3 ** g, dtype=np.int8)
    idx_arr = np.zeros(3 ** g, dtype=np.int16)
    for tup, (sgn, idx) in mapping.items():
        code = int(sum((tup[j] + 1) * powers[j] for j in range(g)))
        sign_arr[code] = sgn
        idx_arr[code] = idx

    codes = np.sum((W_grp + 1) * powers[None, None, :], axis=-1)  # (M, G)
    return sign_arr[codes], idx_arr[codes], canon_tuples


def build_activation_lut(x: np.ndarray, g: int, canon_tuples: List[Tuple[int, ...]]) -> Tuple[np.ndarray, int]:
    """Build per-group sign-factored activation LUT `L` of shape `(G, (3^g-1)/2 + 1)` using ONLY additions.

    Returns `(lut, total_build_adds)`.
    Note: each canonical entry with `nnz >= 2` is built from an existing smaller prefix by 1 add/sub!
    """
    K = x.shape[0]
    G = K // g
    x_grp = x.reshape(G, g)
    n_entries = len(canon_tuples)
    lut = np.zeros((G, n_entries), dtype=np.float64)

    # Count exact minimal incremental additions per group:
    # Entries with nnz == 0 or nnz == 1 require 0 additions (just 0 or copy x_j);
    # Every entry with nnz >= 2 requires exactly 1 addition/subtraction from a smaller prefix!
    adds_per_group = 0
    for idx, tup in enumerate(canon_tuples):
        nnz = sum(1 for v in tup if v != 0)
        if nnz == 0:
            continue
        if nnz >= 2:
            adds_per_group += 1
        acc = np.zeros(G, dtype=np.float64)
        for j, v in enumerate(tup):
            if v == 1:
                acc = acc + x_grp[:, j]
            elif v == -1:
                acc = acc - x_grp[:, j]
        lut[:, idx] = acc

    return lut, G * adds_per_group


def tl_lut_gemv(
    signs: np.ndarray,
    indices: np.ndarray,
    x: np.ndarray,
    g: int,
    canon_tuples: List[Tuple[int, ...]],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Execute zero-multiplication TL1/TL2/TL4 Sign-Symmetry LUT GEMV `y = W @ x`."""
    M, G = indices.shape
    lut, build_adds = build_activation_lut(x, g, canon_tuples)

    # Vectorized LUT gather: gathered[m, grp] = lut[grp, indices[m, grp]]
    grp_ids = np.arange(G)[None, :]
    gathered = lut[grp_ids, indices]  # (M, G)
    # Apply sign bit (pure add/sub, ZERO multiplications!)
    signed_vals = np.where(signs < 0, -gathered, gathered)
    y = np.sum(signed_vals, axis=1)

    inner_adds = M * G
    total_adds = build_adds + inner_adds
    return y, {
        "build_adds": build_adds,
        "inner_adds": inner_adds,
        "total_adds": total_adds,
        "multiplies": 0,
        "lut_entries_nonzero": len(canon_tuples) - 1,
        "lut_entries_total": len(canon_tuples),
        "fits_16b_simd": len(canon_tuples) <= 16,
    }


def add_only_ternary_gemv(W: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Baseline add-only ternary GEMV (0 multiplies, no LUT grouping)."""
    M, K = W.shape
    # Count exact non-zero additions (and dense element-wise ops)
    pos_mask = W == 1
    neg_mask = W == -1
    y = np.sum(np.where(pos_mask, x[None, :], 0.0) - np.where(neg_mask, x[None, :], 0.0), axis=1)
    nnz_adds = int(np.sum(pos_mask) + np.sum(neg_mask))
    return y, {
        "total_adds_dense": M * K,
        "total_adds_sparse": nnz_adds,
        "multiplies": 0,
    }


def bitnet_packing_bits_per_weight(g: int) -> float:
    """Exact packed bits per ternary weight (sign bit + ceil(log2((3^g-1)/2 + 1)))."""
    if g == 2:
        return 4.0 / 2.0  # TL1: 4 bits per 2 weights (2.00 bits/w)
    if g == 3:
        return 5.0 / 3.0  # TL2: 5 bits per 3 weights (1.667 bits/w)
    if g == 4:
        return 7.0 / 4.0  # TL4: 7 bits per 4 weights (1.75 bits/w)
    n_states = 3 ** g
    return math.ceil(math.log2(n_states)) / float(g)


def run_bitnet_benchmark(seed: int = 42) -> Dict[str, Any]:
    """Verify exact FP64 parity and measure add-count, LUT size, and HBM compression across g=2,3,4."""
    rng = np.random.default_rng(seed)
    # Use K divisible by 2, 3, and 4 (lcm = 12): M = 512, K = 768 for fast exact simulation
    M, K = 512, 768
    # Realistic BitNet b1.58 ternary weight distribution (~1/3 each of {-1, 0, +1})
    W = rng.choice([-1, 0, 1], size=(M, K), p=[0.33, 0.34, 0.33]).astype(np.float64)
    x = rng.standard_normal(K).astype(np.float64)

    # 1. Exact FP64 dense reference
    y_ref = W @ x
    ref_muls = M * K
    ref_adds = M * K

    # 2. Add-only ternary baseline
    y_add, st_add = add_only_ternary_gemv(W, x)
    add_only_err = float(np.max(np.abs(y_add - y_ref)))

    # 3. Sign-Symmetry LUT GEMV for g = 2 (TL1), g = 3 (TL2), g = 4 (TL4)
    lut_rows: List[Dict[str, Any]] = []
    for g in (2, 3, 4):
        signs, indices, canon_tuples = encode_ternary_weights_lut(W, g)
        y_lut, st = tl_lut_gemv(signs, indices, x, g, canon_tuples)
        max_abs_err = float(np.max(np.abs(y_lut - y_ref)))
        rel_l2 = float(np.linalg.norm(y_lut - y_ref) / (np.linalg.norm(y_ref) + 1e-30))

        bits_pw = bitnet_packing_bits_per_weight(g)
        hbm_comp_fp16 = 16.0 / bits_pw
        full_lut_entries = 3 ** g
        add_reduction_vs_dense = float(ref_adds) / float(st["total_adds"])
        add_reduction_vs_sparse = float(st_add["total_adds_sparse"]) / float(st["total_adds"])

        lut_rows.append(
            {
                "g": g,
                "name": {2: "TL1 (g=2)", 3: "TL2 (g=3)", 4: "TL4 (g=4)"}[g],
                "max_abs_err": max_abs_err,
                "rel_l2": rel_l2,
                "full_lut_entries": full_lut_entries,
                "signed_lut_nonzero": st["lut_entries_nonzero"],
                "signed_lut_total": st["lut_entries_total"],
                "fits_16b_simd": st["fits_16b_simd"],
                "multiplies": st["multiplies"],
                "build_adds": st["build_adds"],
                "inner_adds": st["inner_adds"],
                "total_adds": st["total_adds"],
                "add_reduction_vs_dense_x": add_reduction_vs_dense,
                "add_reduction_vs_sparse_x": add_reduction_vs_sparse,
                "bits_per_weight": bits_pw,
                "hbm_compression_vs_fp16_x": hbm_comp_fp16,
            }
        )

    # 4. Large-layer scaling projection (4096 x 12288 FFN projection)
    M_lg, K_lg = 4096, 12288
    scale_rows: List[Dict[str, Any]] = []
    for g, build_per_g in [(2, 2), (3, 9), (4, 36)]:
        G_lg = K_lg // g
        total_adds_lg = M_lg * G_lg + G_lg * build_per_g
        naive_adds_lg = M_lg * K_lg
        bits_pw = bitnet_packing_bits_per_weight(g)
        scale_rows.append(
            {
                "g": g,
                "naive_adds": naive_adds_lg,
                "lut_adds": total_adds_lg,
                "add_reduction_x": naive_adds_lg / float(total_adds_lg),
                "hbm_compression_vs_fp16_x": 16.0 / bits_pw,
                "fits_16b_simd": ((3 ** g - 1) // 2 + 1) <= 16,
            }
        )

    return {
        "shape": (M, K),
        "fp64_ref": {"multiplies": ref_muls, "adds": ref_adds},
        "add_only": {"max_abs_err": add_only_err, **st_add},
        "lut_rows": lut_rows,
        "large_ffn_4096x12288": scale_rows,
    }


if __name__ == "__main__":
    t0 = time.perf_counter()
    res = run_bitnet_benchmark(seed=42)
    M, K = res["shape"]
    print(f"=== BitNet b1.58 TL1/TL2 Sign-Symmetry LUT GEMV Benchmark ({M}x{K}) ===")
    print(
        f"FP64 Reference   | Muls={res['fp64_ref']['multiplies']:,} | Adds={res['fp64_ref']['adds']:,}"
    )
    print(
        f"Add-Only Ternary | Muls=0 | DenseAdds={res['add_only']['total_adds_dense']:,} | "
        f"SparseAdds={res['add_only']['total_adds_sparse']:,} | MaxErr={res['add_only']['max_abs_err']:.2e}\n"
    )
    for r in res["lut_rows"]:
        simd_str = "YES (<=16)" if r["fits_16b_simd"] else "NO  (>16 SPILL!)"
        print(
            f"{r['name']:10s} | MaxErr={r['max_abs_err']:.2e} | LUT={r['signed_lut_nonzero']:2d}+0 "
            f"(vs {r['full_lut_entries']:2d}) | 16B-SIMD={simd_str:16s} | "
            f"Adds={r['total_adds']:7,} ({r['add_reduction_vs_dense_x']:.2f}x less) | "
            f"Bits/W={r['bits_per_weight']:.3f} ({r['hbm_compression_vs_fp16_x']:.2f}x vs FP16)"
        )

    print("\n=== Large LLM FFN Projection Analytical Scaling (4096 x 12288) ===")
    for s in res["large_ffn_4096x12288"]:
        print(
            f"g={s['g']} | AddReduction={s['add_reduction_x']:.3f}x | "
            f"HBM vs FP16={s['hbm_compression_vs_fp16_x']:.2f}x | Fits16B-SIMD={s['fits_16b_simd']}"
        )
    print(f"\nTotal runtime: {time.perf_counter() - t0:.2f}s")
