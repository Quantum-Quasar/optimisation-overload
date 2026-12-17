"""Run full benchmark suite across Pathways A, B, C, and D and save results."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

from .hybrid_sta import evaluate_hybrid_radial, evaluate_hybrid_sta
from .metrics import AttentionMetrics
from .sage_sparge import (
    analyze_sparge_short_sequence_overhead,
    evaluate_sage_attention2,
    evaluate_sparge_attn,
)
from .sparse_patterns import (
    analyze_asymptotic_scaling,
    evaluate_radial_attention,
    evaluate_sta,
    evaluate_token_3d_window,
    flash_attention_3_dense,
)
from .video_sim import generate_video_attention_batch


def run_all_benchmarks(out_dir: Path) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Primary accuracy + efficiency geometry: T=16, H=16, W=16 -> N=4096, D=64
    T, H, W, D = 16, 16, 16, 64
    tile_shape_64 = (2, 4, 8)   # B = 64 -> tile grid (8, 4, 2) = 64 tiles
    tile_shape_128 = (2, 8, 8)  # B = 128 -> tile grid (8, 2, 2) = 32 tiles

    regimes = ["smooth_local", "hard_scene_cuts", "long_range_reentry"]
    all_metrics: List[AttentionMetrics] = []
    tile_alignment_rows: List[Dict[str, object]] = []

    for idx, regime in enumerate(regimes):
        batch = generate_video_attention_batch(
            regime=regime, T=T, H=H, W=W, D=D, seed=100 + idx, add_dit_outliers=True
        )
        O_exact, P_exact = flash_attention_3_dense(
            batch.Q, batch.K, batch.V, tile_size=64, return_probs=True
        )

        # 0. Exact Dense FA-3 baseline
        all_metrics.append(
            AttentionMetrics(
                method="FA-3 Dense (Exact)",
                regime=regime,
                tile_size=64,
                N=batch.N,
                D=batch.D,
                rel_l2_error=0.0,
                stress_rel_l2_error=0.0,
                p99_token_rel_l2=0.0,
                mean_cosine_sim=1.0,
                stress_cosine_sim=1.0,
                attn_mass_recall=1.0,
                stress_attn_mass_recall=1.0,
                token_density=1.0,
                tile_density_qk=1.0,
                tile_density_pv=1.0,
                wasted_masked_compute_pct=0.0,
                overhead_flops_ratio=0.0,
                effective_flop_reduction=1.0,
                est_hopper_speedup=1.0,
            )
        )

        # Pathway B: Token-level 3D Window (Raster & 3D-Tiled) vs STA vs Radial
        _, m_tok_raster_64 = evaluate_token_3d_window(
            batch, O_exact, P_exact,
            window_radius=(2, 4, 4), tile_size=64,
            tile_shape_for_reorder=None,
            label="Token-3D-Win (Raster, B=64)",
        )
        all_metrics.append(m_tok_raster_64)

        _, m_tok_tiled_64 = evaluate_token_3d_window(
            batch, O_exact, P_exact,
            window_radius=(2, 4, 4), tile_size=64,
            tile_shape_for_reorder=tile_shape_64,
            label="Token-3D-Win (3D-Order, B=64)",
        )
        all_metrics.append(m_tok_tiled_64)

        if regime == "smooth_local":
            for B_val, t_shape in [(64, tile_shape_64), (128, tile_shape_128)]:
                _, m_r = evaluate_token_3d_window(
                    batch, O_exact, P_exact, (2, 4, 4), B_val, None, f"Token-3D-Raster-B{B_val}"
                )
                _, m_t = evaluate_token_3d_window(
                    batch, O_exact, P_exact, (2, 4, 4), B_val, t_shape, f"Token-3D-Tiled-B{B_val}"
                )
                _, m_s = evaluate_sta(
                    batch, O_exact, P_exact, t_shape, (1, 1, 1), f"STA-B{B_val}"
                )
                for m in (m_r, m_t, m_s):
                    tile_alignment_rows.append(
                        {
                            "method": m.method,
                            "tile_size": B_val,
                            "token_density_pct": round(100 * m.token_density, 2),
                            "tile_density_pct": round(100 * m.tile_density_qk, 2),
                            "wasted_masked_compute_pct": round(m.wasted_masked_compute_pct, 2),
                            "effective_flop_reduction": round(m.effective_flop_reduction, 2),
                            "rel_l2_error": round(m.rel_l2_error, 4),
                        }
                    )

        _, m_sta = evaluate_sta(
            batch, O_exact, P_exact,
            tile_shape=tile_shape_64, tile_window_radius=(1, 1, 1),
            label="STA (B=64, r=1,1,1)",
        )
        all_metrics.append(m_sta)

        _, m_radial = evaluate_radial_attention(
            batch, O_exact, P_exact,
            tile_size=64, decay_factor=1.0,
            label="Radial-Attn (B=64)",
        )
        all_metrics.append(m_radial)

        # Pathway C: SageAttention2 (with & without smoothing) + SpargeAttn
        _, m_sage_nosmooth = evaluate_sage_attention2(
            batch, O_exact, P_exact,
            tile_size=64, smooth_k=False, smooth_v=False,
            label="SageAttn2-NoSmooth (INT4/FP8)",
        )
        all_metrics.append(m_sage_nosmooth)

        _, m_sage_smooth = evaluate_sage_attention2(
            batch, O_exact, P_exact,
            tile_size=64, smooth_k=True, smooth_v=True,
            label="SageAttn2-Smooth (INT4/FP8)",
        )
        all_metrics.append(m_sage_smooth)

        for cdf in (0.85, 0.90, 0.95):
            _, m_sparge = evaluate_sparge_attn(
                batch, O_exact, P_exact,
                tile_shape=tile_shape_64, top_cdf=cdf, pv_skip_thresh=0.03,
                use_3d_tile_order=True, quantized=True,
                label=f"SpargeAttn (cdf={cdf:.2f}, INT4/FP8)",
            )
            all_metrics.append(m_sparge)

        # Pathway D: Hybrid STA + Anchor/Sink Blocks (CoarseDot vs HighNormSink vs DualRep)
        _, m_h_dot = evaluate_hybrid_sta(
            batch, O_exact, P_exact,
            tile_shape=tile_shape_64, tile_window_radius=(1, 1, 1),
            anchor_budget_frac=0.05, strategy="coarse_dot", use_sage2=False,
            label="Hybrid-STA+5%-CoarseDot",
        )
        all_metrics.append(m_h_dot)

        _, m_h_norm = evaluate_hybrid_sta(
            batch, O_exact, P_exact,
            tile_shape=tile_shape_64, tile_window_radius=(1, 1, 1),
            anchor_budget_frac=0.05, strategy="high_norm_sink", use_sage2=False,
            label="Hybrid-STA+5%-HighNormSink",
        )
        all_metrics.append(m_h_norm)

        for budget in (0.02, 0.03, 0.05):
            _, m_h_dual = evaluate_hybrid_sta(
                batch, O_exact, P_exact,
                tile_shape=tile_shape_64, tile_window_radius=(1, 1, 1),
                anchor_budget_frac=budget, strategy="dual_rep", use_sage2=False,
                label=f"Hybrid-STA+{int(budget*100)}%-DualRep",
            )
            all_metrics.append(m_h_dual)

        _, m_h_dual_sage = evaluate_hybrid_sta(
            batch, O_exact, P_exact,
            tile_shape=tile_shape_64, tile_window_radius=(1, 1, 1),
            anchor_budget_frac=0.05, strategy="dual_rep", use_sage2=True,
            label="Hybrid-STA+5%-DualRep+Sage2",
        )
        all_metrics.append(m_h_dual_sage)

        _, m_hr_dual = evaluate_hybrid_radial(
            batch, O_exact, P_exact,
            tile_size=64, decay_factor=1.0,
            anchor_budget_frac=0.03, strategy="dual_rep",
            label="Hybrid-Radial+3%-DualRep",
        )
        all_metrics.append(m_hr_dual)

    scaling_rows = analyze_asymptotic_scaling(tile_size=128)
    overhead_rows = analyze_sparge_short_sequence_overhead(D=64, tile_size=64)

    payload = {
        "config": {"T": T, "H": H, "W": W, "N": T * H * W, "D": D},
        "metrics": [m.to_dict() for m in all_metrics],
        "tile_alignment_comparison": tile_alignment_rows,
        "asymptotic_scaling_B128": scaling_rows,
        "sparge_short_seq_overhead_B64": overhead_rows,
    }

    json_path = out_dir / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    csv_path = out_dir / "summary_table.csv"
    fieldnames = list(all_metrics[0].to_dict().keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m in all_metrics:
            writer.writerow(m.to_dict())

    return payload


def _print_report(payload: Dict[str, object]) -> None:
    metrics = payload["metrics"]
    for regime in ["smooth_local", "hard_scene_cuts", "long_range_reentry"]:
        print(f"\n=== REGIME: {regime} (N={payload['config']['N']}, D={payload['config']['D']}) ===")
        header = (
            f"{'Method':<34} | {'TileQK':>6} | {'TilePV':>6} | {'Waste%':>6} | "
            f"{'FLOPx':>5} | {'H100x':>5} | {'RelL2':>6} | {'StrL2':>6} | {'p99L2':>6} | {'StrRec':>6}"
        )
        print(header)
        print("-" * len(header))
        for m in metrics:
            if m["regime"] != regime:
                continue
            print(
                f"{m['method']:<34} | {100*m['tile_density_qk']:5.1f}% | "
                f"{100*m['tile_density_pv']:5.1f}% | {m['wasted_masked_compute_pct']:5.1f}% | "
                f"{m['effective_flop_reduction']:5.2f} | {m['est_hopper_speedup']:5.2f} | "
                f"{m['rel_l2_error']:6.4f} | {m['stress_rel_l2_error']:6.4f} | "
                f"{m['p99_token_rel_l2']:6.4f} | {100*m['stress_attn_mass_recall']:5.1f}%"
            )


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent / "results"
    res = run_all_benchmarks(base)
    _print_report(res)
