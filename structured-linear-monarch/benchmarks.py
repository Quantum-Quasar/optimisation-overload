"""Comprehensive runnable benchmark suite for structured-linear-monarch/.

Runs:
  1. Exact algebraic parity checks (FP64 < 1e-12) for Monarch, Butterfly,
     Kaleidoscope, Kronecker, and Winograd F(2x2/4x4/6x6, 3x3).
  2. Post-hoc projection & expressivity stress test (Monarch Block-SVD,
     Kronecker Van Loan SVD, Low-Rank Eckart-Young) on dense Gaussian,
     identity, residual, and random orthogonal matrices.
  3. Winograd Vandermonde condition-number and FP64/FP32/FP16/BF16 numerical
     breakdown across F(2x2, 3x3), F(4x4, 3x3), F(6x6, 3x3).
  4. H100-SXM5 and B200-SXM Tensor Core roofline sweep over
     N in {512, 1024, 2048, 4096, 8192, 16384} and B in {1, 16, 128, 1024},
     deriving exact wall-clock crossover N* (unfused vs. SRAM-fused).
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Dict, List

import numpy as np

from operators import (
    ButterflyLinear,
    DenseLinear,
    KaleidoscopeLinear,
    KroneckerLinear,
    MonarchLinear,
    build_winograd_2d,
    direct_conv2d_tile,
    project_to_kronecker,
    project_to_low_rank,
    project_to_monarch,
    winograd_conv2d_tile,
)
from roofline import (
    B200_SXM,
    H100_SXM,
    analytical_large_batch_crossover_N,
    find_continuous_crossover_N,
    find_empirical_crossover_N,
    model_butterfly,
    model_dense_gemm,
    model_kronecker,
    model_monarch,
)


def run_exact_parity_suite() -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    results: Dict[str, Any] = {}

    # 1. Monarch parity across b in {sqrt(N), 64, 128} at N=256 and N=512
    monarch_errors = {}
    for N, b in [(256, 16), (256, 64), (512, 64), (512, 128)]:
        op = MonarchLinear.random(N, block_size=b, rng=rng)
        x = rng.standard_normal((8, N))
        y_fast = op.forward(x)
        M_dense = op.to_dense()
        y_dense = DenseLinear(M_dense).forward(x)
        max_err = float(np.max(np.abs(y_fast - y_dense)))
        # Exact Block-SVD recovery on true Monarch matrix
        op_rec, rel_svd = project_to_monarch(M_dense, block_size=b)
        rec_err = float(np.linalg.norm(M_dense - op_rec.to_dense(), "fro") / np.linalg.norm(M_dense, "fro"))
        monarch_errors[f"N{N}_b{b}"] = {
            "forward_max_abs_err": max_err,
            "svd_recovery_rel_fro_err": rec_err,
            "svd_reported_rel_err": rel_svd,
        }
    results["monarch"] = monarch_errors

    # 2. Butterfly & Kaleidoscope parity + Hadamard orthogonality
    N_bf = 256
    x_bf = rng.standard_normal((8, N_bf))
    bf = ButterflyLinear.random(N_bf, rng=rng)
    bf_err = float(np.max(np.abs(bf.forward(x_bf) - x_bf @ bf.to_dense().T)))

    ks = KaleidoscopeLinear.random(N_bf, rng=rng)
    ks_err = float(np.max(np.abs(ks.forward(x_bf) - x_bf @ ks.to_dense().T)))

    wht = ButterflyLinear.hadamard(N_bf)
    H = wht.to_dense()
    wht_ortho_err = float(np.max(np.abs(H.T @ H - np.eye(N_bf))))

    results["butterfly"] = {
        "N": N_bf,
        "forward_max_abs_err": bf_err,
        "kaleidoscope_max_abs_err": ks_err,
        "wht_orthogonality_max_err": wht_ortho_err,
    }

    # 3. Kronecker parity + Van Loan exact recovery
    kron = KroneckerLinear.random(256, block_size=16, rng=rng)
    x_k = rng.standard_normal((8, 256))
    M_k = kron.to_dense()
    kron_err = float(np.max(np.abs(kron.forward(x_k) - x_k @ M_k.T)))
    kron_rec, kron_svd_rel = project_to_kronecker(M_k, block_size=16)
    kron_rec_err = float(np.linalg.norm(M_k - kron_rec.to_dense(), "fro") / np.linalg.norm(M_k, "fro"))
    results["kronecker"] = {
        "N": 256,
        "forward_max_abs_err": kron_err,
        "van_loan_recovery_rel_fro_err": kron_rec_err,
        "van_loan_reported_rel_err": kron_svd_rel,
    }

    return results


def run_expressivity_suite() -> Dict[str, Any]:
    """Quantify post-hoc projection error on dense, identity, residual, and orthogonal matrices."""
    rng = np.random.default_rng(123)
    N = 256
    b = 16  # sqrt(256)
    rank = 16

    # Target matrices
    G_dense = rng.standard_normal((N, N)) / math.sqrt(N)
    I_mat = np.eye(N, dtype=np.float64)
    # High-rank residual: I + 0.5 * dense
    Res_mat = I_mat + 0.5 * G_dense
    # Random orthogonal matrix Q in O(N) (maximal rank, flat spectrum = all 1s)
    Q_orth, _ = np.linalg.qr(rng.standard_normal((N, N)))

    targets = {
        "dense_gaussian": G_dense,
        "identity": I_mat,
        "residual_I_plus_0.5G": Res_mat,
        "random_orthogonal": Q_orth,
    }

    out: Dict[str, Any] = {"N": N, "block_size": b, "low_rank_r": rank, "targets": {}}
    for name, M in targets.items():
        _, err_mon = project_to_monarch(M, block_size=b)
        _, err_kron = project_to_kronecker(M, block_size=b)
        _, err_lr = project_to_low_rank(M, rank=rank)
        out["targets"][name] = {
            "monarch_rel_fro_err": round(err_mon, 6),
            "kronecker_rel_fro_err": round(err_kron, 6),
            "low_rank_rel_fro_err": round(err_lr, 6),
        }

    # Marchenko-Pastur theoretical expectation for Monarch on i.i.d. Gaussian N=256 (16x16 submatrices)
    # Top singular value of p x p Gaussian is ~2*sqrt(p), squared energy ~4*p out of p^2 -> captured ~4/p
    # Residual rel fro error ~ sqrt(1 - 4/p) (asymptotic upper bound; finite p=16 captures slightly less)
    out["marchenko_pastur_asymptotic_rel_err_p16"] = round(math.sqrt(1.0 - 4.0 / b), 6)
    return out


def run_winograd_suite() -> Dict[str, Any]:
    """Run FP64 exact parity and FP32/FP16/BF16 numerical breakdown for F(2x2/4x4/6x6, 3x3)."""
    rng = np.random.default_rng(7)
    C_in, C_out = 32, 32
    suite: Dict[str, Any] = {"C_in": C_in, "C_out": C_out, "tiles": {}}

    configs = [
        ("F(2x2,3x3)", 2, "optimal"),
        ("F(4x4,3x3)", 4, "optimal"),
        ("F(6x6,3x3)_opt", 6, "optimal"),
        ("F(6x6,3x3)_int", 6, "integer"),
    ]
    for label, m, pset in configs:
        cfg = build_winograd_2d(m=m, r=3, point_set=pset)
        d = rng.standard_normal((C_in, cfg.n, cfg.n))
        g = rng.standard_normal((C_out, C_in, 3, 3)) / math.sqrt(C_in * 9)
        y_ref = direct_conv2d_tile(d, g, m=m)
        ref_norm = float(np.linalg.norm(y_ref))

        prec_metrics = {}
        for prec in ["fp64", "fp32", "fp16", "bf16"]:
            y_wino = winograd_conv2d_tile(d, g, cfg, precision=prec)
            diff = y_wino - y_ref
            has_nonfinite = bool(not np.all(np.isfinite(y_wino)))
            if has_nonfinite:
                max_abs = float("inf")
                rel_l2 = float("inf")
            else:
                max_abs = float(np.max(np.abs(diff)))
                rel_l2 = float(np.linalg.norm(diff) / ref_norm)
            prec_metrics[prec] = {
                "max_abs_err": max_abs,
                "rel_l2_err": rel_l2,
                "has_nonfinite": has_nonfinite,
            }

        suite["tiles"][label] = {
            "m": m,
            "n": cfg.n,
            "mul_reduction": cfg.mul_reduction,
            "cond_B_2d": round(cfg.cond_B_2d, 4),
            "cond_G_2d": round(cfg.cond_G_2d, 4),
            "cond_A_2d": round(cfg.cond_A_2d, 4),
            "cond_total_2d": round(cfg.cond_total_2d, 4),
            "linf_amplification_2d": round(cfg.linf_amplification_2d, 4),
            "precision": prec_metrics,
        }

    return suite


def run_roofline_suite() -> Dict[str, Any]:
    Ns = [512, 1024, 2048, 4096, 8192, 16384]
    Bs = [1, 16, 128, 1024]
    gpus = [H100_SXM, B200_SXM]

    suite: Dict[str, Any] = {"gpus": {}}
    for gpu in gpus:
        gpu_data: Dict[str, Any] = {
            "ridge_point_flop_per_byte": round(gpu.ridge_point, 2),
            "analytical_asymptotic_crossover_N": {
                "sram_fused": round(analytical_large_batch_crossover_N(gpu, "sram_fused"), 1),
                "unfused": round(analytical_large_batch_crossover_N(gpu, "unfused"), 1),
                "unfused_naive": round(analytical_large_batch_crossover_N(gpu, "unfused_naive"), 1),
            },
            "crossover_N_by_batch": {},
            "grid": [],
            "block_size_sweep_N4096_B1024": {},
        }

        for B in Bs:
            gpu_data["crossover_N_by_batch"][f"B={B}"] = {
                "sram_fused_grid_N": find_empirical_crossover_N(gpu, B, "sram_fused", Ns),
                "unfused_grid_N": find_empirical_crossover_N(gpu, B, "unfused", Ns),
                "unfused_naive_grid_N": find_empirical_crossover_N(gpu, B, "unfused_naive", Ns),
                "sram_fused_continuous_N": find_continuous_crossover_N(gpu, B, "sram_fused"),
                "unfused_continuous_N": find_continuous_crossover_N(gpu, B, "unfused"),
                "unfused_naive_continuous_N": find_continuous_crossover_N(gpu, B, "unfused_naive"),
            }

        for B in Bs:
            for N in Ns:
                d = model_dense_gemm(gpu, N, B)
                m_unf = model_monarch(gpu, N, B, block_size=None, fusion="unfused")
                m_naive = model_monarch(gpu, N, B, block_size=None, fusion="unfused_naive")
                m_fus = model_monarch(gpu, N, B, block_size=None, fusion="sram_fused")
                bf_unf = model_butterfly(gpu, N, B, fusion="unfused")
                bf_fus = model_butterfly(gpu, N, B, fusion="sram_fused")
                kr_fus = model_kronecker(gpu, N, B, block_size=None, fusion="sram_fused")

                gpu_data["grid"].append({
                    "N": N,
                    "B": B,
                    "flops_ratio_monarch": round(d.flops / m_fus.flops, 2),
                    "flops_ratio_butterfly": round(d.flops / bf_unf.flops, 2),
                    "dense_us": round(d.total_us, 3),
                    "monarch_unfused_us": round(m_unf.total_us, 3),
                    "monarch_unfused_naive_us": round(m_naive.total_us, 3),
                    "monarch_sram_fused_us": round(m_fus.total_us, 3),
                    "butterfly_unfused_us": round(bf_unf.total_us, 3),
                    "butterfly_sram_fused_us": round(bf_fus.total_us, 3),
                    "kronecker_sram_fused_us": round(kr_fus.total_us, 3),
                    "speedup_monarch_unfused": round(d.total_us / m_unf.total_us, 3),
                    "speedup_monarch_unfused_naive": round(d.total_us / m_naive.total_us, 3),
                    "speedup_monarch_sram_fused": round(d.total_us / m_fus.total_us, 3),
                    "speedup_butterfly_unfused": round(d.total_us / bf_unf.total_us, 3),
                    "speedup_butterfly_sram_fused": round(d.total_us / bf_fus.total_us, 3),
                    "ai_monarch_unfused": round(m_unf.arithmetic_intensity, 2),
                    "ai_monarch_sram_fused": round(m_fus.arithmetic_intensity, 2),
                    "ai_butterfly_unfused": round(bf_unf.arithmetic_intensity, 2),
                    "monarch_unfused_bottleneck": m_unf.bottleneck,
                    "monarch_sram_fused_bottleneck": m_fus.bottleneck,
                })

        # Block size sweep b in {sqrt(N)=64, 128} at N=4096, and b in {sqrt(N)=128, 64} at N=16384
        for N_chk in [4096, 16384]:
            d_chk = model_dense_gemm(gpu, N_chk, 1024)
            b_entries = {}
            for b in [64, 128]:
                m_u = model_monarch(gpu, N_chk, 1024, block_size=b, fusion="unfused")
                m_f = model_monarch(gpu, N_chk, 1024, block_size=b, fusion="sram_fused")
                b_entries[f"b={b}"] = {
                    "flops_ratio": round(d_chk.flops / m_f.flops, 2),
                    "unfused_speedup": round(d_chk.total_us / m_u.total_us, 3),
                    "sram_fused_speedup": round(d_chk.total_us / m_f.total_us, 3),
                }
            gpu_data[f"block_size_sweep_N{N_chk}_B1024"] = b_entries

        suite["gpus"][gpu.name] = gpu_data

    return suite


def main() -> None:
    report = {
        "exact_parity": run_exact_parity_suite(),
        "expressivity": run_expressivity_suite(),
        "winograd": run_winograd_suite(),
        "roofline": run_roofline_suite(),
    }

    out_path = pathlib.Path(__file__).parent / "benchmark_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    # Print concise human-readable summary
    print("=== 1. EXACT ALGEBRAIC PARITY (FP64) ===")
    for k, v in report["exact_parity"]["monarch"].items():
        print(f"  Monarch {k}: fwd_err={v['forward_max_abs_err']:.2e}, svd_rec_err={v['svd_recovery_rel_fro_err']:.2e}")
    bf = report["exact_parity"]["butterfly"]
    print(f"  Butterfly N={bf['N']}: fwd_err={bf['forward_max_abs_err']:.2e}, "
          f"Kaleidoscope={bf['kaleidoscope_max_abs_err']:.2e}, WHT_ortho={bf['wht_orthogonality_max_err']:.2e}")
    kr = report["exact_parity"]["kronecker"]
    print(f"  Kronecker N={kr['N']}: fwd_err={kr['forward_max_abs_err']:.2e}, "
          f"van_loan_rec={kr['van_loan_recovery_rel_fro_err']:.2e}")

    print("\n=== 2. POST-HOC PROJECTION EXPRESSIVITY (N=256, b=16, r=16) ===")
    for tname, errs in report["expressivity"]["targets"].items():
        print(f"  {tname:22s}: Monarch={errs['monarch_rel_fro_err']:.4f}, "
              f"Kronecker={errs['kronecker_rel_fro_err']:.4f}, LowRank={errs['low_rank_rel_fro_err']:.4f}")

    print("\n=== 3. WINOGRAD 2D CONDITION NUMBERS & PRECISION BREAKDOWN ===")
    for tname, info in report["winograd"]["tiles"].items():
        p = info["precision"]
        print(
            f"  {tname:12s} | mul_red={info['mul_reduction']:.2f}x | cond_total_2d={info['cond_total_2d']:12.1f} | "
            f"FP64_max={p['fp64']['max_abs_err']:.2e} | FP16_rel={p['fp16']['rel_l2_err']:.4f} | "
            f"BF16_rel={p['bf16']['rel_l2_err']:.4f}"
        )

    print("\n=== 4. H100 & B200 ROOFLINE CROSSOVER N* (WALL-CLOCK) ===")
    for gname, gdata in report["roofline"]["gpus"].items():
        print(f"  {gname} (ridge={gdata['ridge_point_flop_per_byte']} FLOP/B) | "
              f"asymptotic N*: fused={gdata['analytical_asymptotic_crossover_N']['sram_fused']}, "
              f"unfused={gdata['analytical_asymptotic_crossover_N']['unfused']}, "
              f"naive={gdata['analytical_asymptotic_crossover_N']['unfused_naive']}")
        for bkey, cdata in gdata["crossover_N_by_batch"].items():
            print(f"    {bkey:6s}: fused_N*={cdata['sram_fused_continuous_N']}, "
                  f"unfused_N*={cdata['unfused_continuous_N']}, "
                  f"naive_N*={cdata['unfused_naive_continuous_N']}")
        print(f"    Sample B=1024 speedups (Dense / Op):")
        for row in gdata["grid"]:
            if row["B"] == 1024:
                print(
                    f"      N={row['N']:5d} | FLOP_red={row['flops_ratio_monarch']:5.1f}x | "
                    f"Mon_fused={row['speedup_monarch_sram_fused']:5.2f}x | "
                    f"Mon_unf={row['speedup_monarch_unfused']:5.2f}x | "
                    f"Mon_naive={row['speedup_monarch_unfused_naive']:5.2f}x | "
                    f"BF_unf={row['speedup_butterfly_unfused']:5.2f}x | "
                    f"BF_fus={row['speedup_butterfly_sram_fused']:5.2f}x"
                )


if __name__ == "__main__":
    main()
