"""End-to-end benchmark runner for sparse-training-rigl-24.

Measures:
1. Projection quality & dead-block rates: Row-2:4 vs Exact 90-pattern T24 vs Naive Greedy T24
   across Gaussian, heavy-tailed (Laplace), 12-sigma outlier, and explicit 4x4 counterexamples.
2. Bit-exact 2:4 metadata pack/unpack parity and compression ratios.
3. 400-step Attention+MLP training convergence & mask flip thrashing across all 9 regimes.
4. H100-SXM5 & B200-SXM 3-GEMM Sparse Tensor Core roofline & RigL crossover sparsity.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np

from masks import (
    TRANSPOSABLE_24_PATTERNS_U8,
    exact_transposable_24_mask,
    frobenius_retention,
    greedy_transposable_24_mask,
    is_valid_transposable_24,
    pack_24_metadata,
    row_24_mask,
    unpack_24_metadata,
)
from roofline import roofline_sweep_summary
from trainers import init_block_weights, make_synthetic_dataset, run_training_regime


def benchmark_projection_quality(seed: int = 2026) -> Dict[str, Dict[str, float]]:
    """Compare Row-2:4, Exact 90-pattern T24, and Greedy T24 on Gaussian, heavy-tailed & adversarial weights."""
    rng = np.random.default_rng(seed)
    results: Dict[str, Dict[str, float]] = {}

    distributions = {
        "gaussian_256x256": rng.normal(0.0, 1.0, (256, 256)),
        "laplace_256x256": rng.laplace(0.0, 1.0, (256, 256)),
        "outlier_12sigma_256x256": rng.normal(0.0, 1.0, (256, 256))
        + (rng.random((256, 256)) < 0.02) * rng.choice([-12.0, 12.0], (256, 256)),
    }

    for name, W in distributions.items():
        m_row = row_24_mask(W)
        t0 = time.perf_counter()
        m_exact = exact_transposable_24_mask(W, metric="l2")
        t_exact_ms = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        m_greedy, dead_blocks = greedy_transposable_24_mask(W, allow_dead_end=True)
        t_greedy_ms = (time.perf_counter() - t0) * 1e3

        total_blocks = (W.shape[0] // 4) * (W.shape[1] // 4)
        results[name] = {
            "row_24_fro_retention": frobenius_retention(W, m_row),
            "exact_t24_fro_retention": frobenius_retention(W, m_exact),
            "greedy_t24_fro_retention": frobenius_retention(W, m_greedy),
            "exact_minus_greedy_retention_pp": (
                frobenius_retention(W, m_exact) - frobenius_retention(W, m_greedy)
            ) * 100.0,
            "greedy_dead_blocks": int(dead_blocks),
            "greedy_dead_block_pct": 100.0 * dead_blocks / total_blocks,
            "exact_t24_valid": bool(is_valid_transposable_24(m_exact)),
            "greedy_t24_valid": bool(is_valid_transposable_24(m_greedy)),
            "exact_t24_runtime_ms": t_exact_ms,
            "greedy_t24_runtime_ms": t_greedy_ms,
        }

    # Counterexample A: Greedy deadlocks at 7 nonzeros (invalid 2:4 mask, cannot run on Sparse Tensor Cores)
    W_deadlock = np.array(
        [
            [10.0, 9.0, 1.0, 1.0],
            [8.0, 1.0, 7.0, 1.0],
            [1.0, 6.0, 5.0, 1.0],
            [1.0, 1.0, 1.0, 4.0],
        ],
        dtype=np.float64,
    )
    m_dl_exact = exact_transposable_24_mask(W_deadlock, metric="l2")
    m_dl_greedy, dl_dead = greedy_transposable_24_mask(W_deadlock, allow_dead_end=True)
    results["adversarial_4x4_deadlock"] = {
        "exact_t24_nnz": int(m_dl_exact.sum()),
        "greedy_t24_nnz": int(m_dl_greedy.sum()),
        "greedy_dead_blocks": int(dl_dead),
        "exact_t24_fro_retention": frobenius_retention(W_deadlock, m_dl_exact),
        "greedy_t24_fro_retention": frobenius_retention(W_deadlock, m_dl_greedy),
        "exact_t24_valid": bool(is_valid_transposable_24(m_dl_exact)),
        "greedy_t24_valid": bool(is_valid_transposable_24(m_dl_greedy)),
    }

    # Counterexample B: Greedy produces a valid 8-nnz transposable mask that is strictly suboptimal (-11.79 pp)
    W_subopt = np.array(
        [
            [4.0, 6.0, 0.0, 6.0],
            [1.0, 1.0, 8.0, 2.0],
            [9.0, 0.0, 9.0, 9.0],
            [1.0, 0.0, 8.0, 3.0],
        ],
        dtype=np.float64,
    )
    m_sub_exact = exact_transposable_24_mask(W_subopt, metric="l2")
    m_sub_greedy, sub_dead = greedy_transposable_24_mask(W_subopt, allow_dead_end=True)
    results["adversarial_4x4_suboptimal"] = {
        "exact_t24_nnz": int(m_sub_exact.sum()),
        "greedy_t24_nnz": int(m_sub_greedy.sum()),
        "greedy_dead_blocks": int(sub_dead),
        "exact_t24_fro_retention": frobenius_retention(W_subopt, m_sub_exact),
        "greedy_t24_fro_retention": frobenius_retention(W_subopt, m_sub_greedy),
        "exact_minus_greedy_retention_pp": (
            frobenius_retention(W_subopt, m_sub_exact) - frobenius_retention(W_subopt, m_sub_greedy)
        ) * 100.0,
        "exact_t24_valid": bool(is_valid_transposable_24(m_sub_exact)),
        "greedy_t24_valid": bool(is_valid_transposable_24(m_sub_greedy)),
    }
    return results


def benchmark_metadata_packing(seed: int = 7) -> Dict[str, float]:
    """Verify bit-exact 2:4 FP16 packing and exact 9/16 (0.5625x) memory ratio."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 1.0, (128, 256)).astype(np.float16)
    mask = exact_transposable_24_mask(W.astype(np.float64))
    vals, meta = pack_24_metadata(W, mask)
    W_rec, mask_rec = unpack_24_metadata(vals, meta, W.shape)
    W_expected = np.where(mask == 1, W, np.float16(0.0))
    bit_mismatches = int(np.sum(W_rec.view(np.uint16) != W_expected.view(np.uint16)))
    mask_mismatches = int(np.sum(mask_rec != mask))

    dense_bytes = W.nbytes
    sparse_val_bytes = vals.nbytes
    sparse_meta_bytes = meta.nbytes
    return {
        "bit_mismatches": bit_mismatches,
        "mask_mismatches": mask_mismatches,
        "dense_bytes": dense_bytes,
        "sparse_total_bytes": sparse_val_bytes + sparse_meta_bytes,
        "compression_ratio_vs_dense": (sparse_val_bytes + sparse_meta_bytes) / dense_bytes,
        "metadata_factor_over_vals": (sparse_val_bytes + sparse_meta_bytes) / sparse_val_bytes,
        "num_transposable_4x4_patterns": int(TRANSPOSABLE_24_PATTERNS_U8.shape[0]),
        "cell_appearance_count_min": int(TRANSPOSABLE_24_PATTERNS_U8.sum(axis=0).min()),
        "cell_appearance_count_max": int(TRANSPOSABLE_24_PATTERNS_U8.sum(axis=0).max()),
    }


def benchmark_training_all(steps: int = 400, batch_size: int = 16) -> Dict[str, Dict[str, float]]:
    """Run all 9 training regimes on identical dataset & initial weights."""
    X_tr, Y_tr, X_val, Y_val = make_synthetic_dataset(
        n_train=128, n_val=64, seq_len=6, d_model=20, d_ff=40, seed=42
    )
    init_w = init_block_weights(20, 40, np.random.default_rng(99))
    regimes = [
        "dense_bf16",
        "fwd_24_srste",
        "greedy_t24_undamped",
        "exact_t24_undamped",
        "exact_t24_hyst_ste",
        "dd_t24_curriculum",
        "rigl_50",
        "rigl_75",
        "rigl_90",
    ]
    out: Dict[str, Dict[str, float]] = {}
    for reg in regimes:
        out[reg] = run_training_regime(
            reg, X_tr, Y_tr, X_val, Y_val, init_w, steps=steps, batch_size=batch_size, lr=1.5e-2, seed=123
        )
    return out


def run_all_benchmarks(steps: int = 400, batch_size: int = 16) -> Dict:
    t0 = time.perf_counter()
    proj = benchmark_projection_quality()
    pack = benchmark_metadata_packing()
    train = benchmark_training_all(steps=steps, batch_size=batch_size)
    roof = roofline_sweep_summary(B_tokens=4096, D_in=4096, D_out=4096)
    elapsed_s = time.perf_counter() - t0
    return {
        "elapsed_seconds": elapsed_s,
        "steps": steps,
        "batch_size": batch_size,
        "metadata_and_patterns": pack,
        "projection_quality": proj,
        "training_convergence": train,
        "roofline": roof,
    }


if __name__ == "__main__":
    res = run_all_benchmarks(steps=400, batch_size=16)
    out_path = Path(__file__).resolve().parent / "benchmark_results.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Completed all benchmarks in {res['elapsed_seconds']:.2f}s -> {out_path}")
    print("\n--- Projection Quality ---")
    for k, v in res["projection_quality"].items():
        print(f"  {k}: {v}")
    print("\n--- Training Convergence (400 steps) ---")
    for k, v in res["training_convergence"].items():
        print(
            f"  {k:22s}: val_loss={v['val_loss']:.5f}, "
            f"flip_rate={v['mean_mask_flip_rate']*100:.3f}%, "
            f"late_flip={v['late_mask_flip_rate']*100:.3f}%, "
            f"dead_blocks={v['total_dead_blocks']}, "
            f"t24_valid={v['t24_valid_step_ratio']:.2f}"
        )
    print("\n--- Roofline (4096x4096x4096) ---")
    for gpu_name, g in res["roofline"].items():
        print(f"  {gpu_name} (RigL crossover s* = {g['rigl_crossover_sparsity']*100:.2f}%):")
        for reg, m in g["regimes"].items():
            print(
                f"    {reg:28s}: speedup={m['speedup']:.3f}x "
                f"(ideal={m['ideal_amdahl_ceiling']:.3f}x, step={m['step_ms']:.3f}ms)"
            )
