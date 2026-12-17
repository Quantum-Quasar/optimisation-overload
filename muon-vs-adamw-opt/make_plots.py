"""
make_plots.py — Generate publication-quality figures for Pathways A, B, C, and D.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 150,
})


def plot_pathway_a() -> None:
    d = json.loads((ROOT / "pathway_a_results.json").read_text())
    kappas = [10, 100, 1000, 10000]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    scheds = [
        ("cubic_5", "Cubic NS (5-step)", "--", "#7f7f7f"),
        ("jordan_5", "Jordan Quintic (5-step)", "-o", "#d62728"),
        ("polar_express_3", "Polar-Express (3-step)", "-s", "#1f77b4"),
        ("polar_express_4", "Polar-Express (4-step)", "-^", "#ff7f0e"),
        ("polar_express_5", "Polar-Express (5-step)", "-D", "#2ca02c"),
    ]

    for ax, prec, title in [(axes[0], "fp32", "FP32 Spectral Error"), (axes[1], "bf16", "Simulated BF16 Spectral Error")]:
        for key, label, style, color in scheds:
            ys = [d["condition_sweep"][prec][str(k)][key]["rel_frob_err"] for k in kappas]
            ax.plot(kappas, ys, style, label=label, color=color, linewidth=1.8, markersize=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Condition Number κ")
        ax.set_ylabel("Rel. Frobenius Error ||X_k - UV^T||_F / √r")
        ax.set_title(title)
        ax.legend(loc="lower right")

    # Timing bar chart on 256x1024
    ax = axes[2]
    t = d["timing"]["256x1024"]
    names = ["PE-3", "PE-4", "Jordan-5", "PE-5", "Exact SVD"]
    vals = [
        t["polar_express_3"]["ms_per_call"],
        t["polar_express_4"]["ms_per_call"],
        t["jordan_5"]["ms_per_call"],
        t["polar_express_5"]["ms_per_call"],
        t["exact_svd"]["ms_per_call"],
    ]
    colors = ["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#7f7f7f"]
    bars = ax.bar(names, vals, color=colors, alpha=0.88)
    ax.set_yscale("log")
    ax.set_ylabel("Latency per Call (ms, log)")
    ax.set_title("Wall-Clock Latency (256×1024)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.1f}ms", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(ROOT / "pathway_a_polar.png")
    plt.close(fig)


def plot_pathway_b() -> None:
    d = json.loads((ROOT / "pathway_b_results.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # B1: Q step suppression vs ||Gv||/||Gq||
    ax = axes[0]
    ratios = [1, 2, 5, 10]
    supp = [d["b1_spectral_leakage"][f"ratio_{r}x"]["Q_step_suppression_pct"] for r in ratios]
    cos_q = [d["b1_spectral_leakage"][f"ratio_{r}x"]["cos_sim_Q_fused_vs_split"] * 100.0 for r in ratios]
    ax.plot(ratios, supp, "-o", color="#d62728", linewidth=2, label="Q Update Norm Suppression (%)")
    ax.plot(ratios, [100 - c for c in cos_q], "-s", color="#ff7f0e", linewidth=2, label="Q Angular Distortion (1-cos, %)")
    ax.set_xlabel("Gradient Norm Ratio ||G_V|| / ||G_Q||")
    ax.set_ylabel("Degradation (%)")
    ax.set_title("Fused QKV Spectral Leakage")
    ax.legend()

    # B2: Training curves Split vs Fused
    ax = axes[1]
    styles = [
        ("muon_split_qkv", "Muon (Split Q/K/V)", "-o", "#2ca02c"),
        ("muon_fused_qkv", "Muon (Fused QKV)", "-s", "#d62728"),
        ("adamw_split_qkv", "AdamW (Split/Fused identical)", "--", "#7f7f7f"),
    ]
    for key, label, style, color in styles:
        c = d["b2_qkv_training"][key]["curve"][1:]  # skip step 1 for zoom
        ax.plot([p["step"] for p in c], [p["val_loss"] for p in c], style, color=color, linewidth=1.8, markersize=4, label=label)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Validation Loss (nats)")
    ax.set_title("End-to-End LM: Split vs. Fused QKV")
    ax.legend()

    # B3: RMS across aspect ratios
    ax = axes[2]
    rows = d["b3_rms_aspect_ratios"]["shapes"]
    labels = [r["shape"] for r in rows]
    x = np.arange(len(labels))
    ax.plot(x, [r["rms_unscaled"] for r in rows], "-o", color="#d62728", label="Unscaled (1/√max(A,B))")
    ax.plot(x, [r["rms_aspect_sqrt_max1_A_B"] for r in rows], "-s", color="#ff7f0e", label="Aspect √max(1, A/B)")
    ax.plot(x, [r["rms_moonlight_0p2_sqrt_maxAB"] for r in rows], "-D", color="#2ca02c", linewidth=2, label="Moonlight 0.2√max(A,B)")
    ax.axhline(0.2, color="#2ca02c", linestyle=":", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Update RMS ||ΔW||_F / √(AB)")
    ax.set_title("Update RMS Across Rectangular Shapes")
    ax.legend(fontsize=7.8)

    fig.tight_layout()
    fig.savefig(ROOT / "pathway_b_qkv_rms.png")
    plt.close(fig)


def plot_pathway_c() -> None:
    d = json.loads((ROOT / "pathway_c_results.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    styles = [
        ("AdamW", "AdamW (Cosine)", "--", "#7f7f7f"),
        ("ScheduleFree", "Schedule-Free AdamW", "-.", "#9467bd"),
        ("Muon-Jordan5", "Muon (Jordan 5-step)", "-o", "#1f77b4"),
        ("Muon-PE3", "Muon (Polar-Express 3-step)", "-D", "#2ca02c"),
        ("SOAP-2S", "SOAP (Two-Sided)", "-s", "#d62728"),
        ("SOAP-1S", "SOAP (One-Sided)", "-^", "#ff7f0e"),
    ]

    for ax, key, title in [
        (axes[0], "small_batch", "Small-Batch Noisy Regime (B=8)"),
        (axes[1], "large_batch", "Large-Batch Regime (B=128)"),
    ]:
        reg = d[key]
        for opt_name, label, style, color in styles:
            c = reg["optimizers"][opt_name]["curve"][1:]  # skip step 0
            ax.plot([p["wall_s"] for p in c], [p["val_loss"] for p in c], style, color=color, linewidth=1.8, markersize=4, label=label)
        ax.axhline(reg["target_val"], color="black", linestyle=":", alpha=0.5, label=f"AdamW Best ({reg['target_val']:.3f})")
        ax.set_xlabel("Wall-Clock Training Time (s)")
        ax.set_ylabel("Validation Loss (nats)")
        ax.set_title(title)
        ax.legend(fontsize=7.8)

    fig.tight_layout()
    fig.savefig(ROOT / "pathway_c_training.png")
    plt.close(fig)


def plot_pathway_d() -> None:
    d = json.loads((ROOT / "pathway_d_results.json").read_text())
    res = d["results"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    # Left: Memory vs Final Val Loss Pareto
    ax = axes[0]
    items = [
        ("AdamW-FP32", "#7f7f7f", "o"),
        ("Muon-FP32", "#1f77b4", "D"),
        ("Muon-BF16-Mom+NS", "#2ca02c", "s"),
        ("Muon-Int8-Mom", "#17becf", "*"),
        ("LowRank-Muon-r50", "#ff7f0e", "^"),
        ("LowRank-Muon-r25", "#d62728", "v"),
    ]
    for name, color, marker in items:
        r = res[name]
        x = r["bytes_per_2d_param"]
        y = r["final_val_loss"]
        ms = 12 if marker == "*" else 8
        ax.scatter([x], [y], color=color, marker=marker, s=ms**2, zorder=5, label=name)
        offset_y = 0.0022 if "BF16" not in name else -0.0038
        ax.annotate(name, (x, y), xytext=(5, 4 if offset_y > 0 else -12), textcoords="offset points", fontsize=8)
    ax.set_xlabel("2D Hidden Optimizer State (Bytes / Param)")
    ax.set_ylabel("Final Validation Loss (nats, lower is better)")
    ax.set_title("Memory vs. Quality Pareto Frontier (B=128)")
    ax.set_xlim(0.4, 9.2)

    # Right: FLOPs to AdamW target
    ax = axes[1]
    names = ["Muon-Int8", "Muon-FP32", "Muon-BF16", "LR-Muon r50", "LR-Muon r25", "AdamW-FP32"]
    keys = ["Muon-Int8-Mom", "Muon-FP32", "Muon-BF16-Mom+NS", "LowRank-Muon-r50", "LowRank-Muon-r25", "AdamW-FP32"]
    colors = ["#17becf", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#7f7f7f"]
    flops_g = [res[k]["to_adamw_target"]["total_flops"] / 1e9 for k in keys]
    bars = ax.barh(names, flops_g, color=colors, alpha=0.88)
    ax.set_xlabel("Total FLOPs to AdamW Target Loss (GFLOPs, lower is better)")
    ax.set_title("Compute Efficiency to Equal Loss")
    for b, v in zip(bars, flops_g):
        ax.text(v + 3, b.get_y() + b.get_height() / 2, f"{v:.1f}G", va="center", fontsize=8.5)
    ax.set_xlim(0, max(flops_g) * 1.18)

    fig.tight_layout()
    fig.savefig(ROOT / "pathway_d_memory.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_pathway_a()
    plot_pathway_b()
    plot_pathway_c()
    plot_pathway_d()
    print("Generated all 4 pathway plots.")
