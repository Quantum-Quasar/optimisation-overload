"""Master runner for Problem 8: Breaking the Scalar Rate-Distortion Wall.

Executes Pathways A, B, C, and D, saves complete results to results.json,
and generates a 4-panel summary figure rate_distortion_analysis.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pathway_a_rate_distortion import run_pathway_a
from pathway_b_trellis_qtip import run_pathway_b
from pathway_c_curvetq_vs_hadamard import run_pathway_c
from pathway_d_pareto_trap import run_pathway_d
from tcq_bindings import MODE_3INST, MODE_CUBIC, MODE_LUT_GAUSS


def make_figure(res_a: dict, res_b: dict, res_c: dict, res_d: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), dpi=160)
    plt.subplots_adjust(hspace=0.34, wspace=0.26)

    # ------------------------------------------------------------------
    # Panel A: Effective Bits (K_eff) vs. Actual Bit-Rate (BPW)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ks = np.linspace(1.8, 4.6, 100)
    ax.plot(ks, ks, "k--", lw=1.5, label="Shannon Bound ($K_{\\mathrm{eff}} = K$)")
    ax.plot(ks, ks - 0.722, ":", color="#7f7f7f", lw=1.3, label="Panter-Dite Scalar Asymptote ($K - 0.722$)")

    # Plot Lloyd-Max, Uniform, E8 from Pathway A
    def extract_a(prefix: str):
        pts = [(r["bpw"], r["k_eff"]) for r in res_a["results"] if r["method"].startswith(prefix)]
        pts.sort()
        return [p[0] for p in pts], [p[1] for p in pts]

    lm_x, lm_y = extract_a("Lloyd-Max")
    un_x, un_y = extract_a("Uniform INT")
    # Filter only optimal clip
    un_pts = [(r["bpw"], r["k_eff"]) for r in res_a["results"] if "optimal clip" in r["method"]]
    e8_pts = [(r["bpw"], r["k_eff"]) for r in res_a["results"] if r["method"].startswith("E8 Lattice")]
    ax.plot(lm_x, lm_y, "o-", color="#d62728", lw=1.8, ms=6, label="Lloyd-Max Optimal Scalar")
    ax.plot([p[0] for p in un_pts], [p[1] for p in un_pts], "s--", color="#ff7f0e", lw=1.4, ms=5, label="Uniform INT (opt. clip)")
    ax.plot([p[0] for p in e8_pts], [p[1] for p in e8_pts], "^-", color="#2ca02c", lw=1.8, ms=6, label="E8 Lattice (QuIP#-style)")

    # Plot TCQ L=8 CUBIC from Pathway B
    tcq8 = [r for r in res_b["results"] if r["L"] == 8 and r["mode"] == MODE_CUBIC]
    ax.plot(
        [r["bpw_effective_stream"] for r in tcq8],
        [r["k_eff"] for r in tcq8],
        "D-", color="#1f77b4", lw=2.2, ms=7, label="TCQ L=8 CUBIC (lookup-free)",
    )

    # Hardware 4-bit points
    for name, marker, color in [
        ("OCP MXFP4 (blk-32 E8M0)", "X", "#9467bd"),
        ("NF4 (blk-64 absmax)", "P", "#8c564b"),
    ]:
        pt = [r for r in res_a["results"] if r["method"] == name][0]
        ax.scatter([pt["bpw"]], [pt["k_eff"]], marker=marker, s=75, color=color, zorder=5, label=name)

    ax.set_title("A. Breaking the Scalar Rate-Distortion Wall ($\\mathcal{N}(0,1)$)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Actual Storage Rate (bits/weight, incl. metadata)")
    ax.set_ylabel("Effective Bits $K_{\\mathrm{eff}} = -\\log_4(\\mathrm{MSE})$")
    ax.set_xlim(1.85, 4.6)
    ax.set_ylim(1.2, 4.4)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Pathway B — TCQ K_eff vs. Offline Viterbi Cost (L=4,6,8)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    colors_k = {2: "#1f77b4", 3: "#2ca02c", 4: "#d62728"}
    for K in [2, 3, 4]:
        sub_c = [r for r in res_b["results"] if r["K"] == K and r["mode"] == MODE_CUBIC]
        sub_3 = [r for r in res_b["results"] if r["K"] == K and r["mode"] == MODE_3INST]
        ax.plot(
            [r["encode_4096x4096_1core_s"] for r in sub_c],
            [K - r["k_eff"] for r in sub_c],
            "o-", color=colors_k[K], lw=2.0, ms=6, label=f"K={K} CUBIC (L=4,6,8)",
        )
        ax.plot(
            [r["encode_4096x4096_1core_s"] for r in sub_3],
            [K - r["k_eff"] for r in sub_3],
            "s--", color=colors_k[K], lw=1.3, ms=5, alpha=0.7, label=f"K={K} 3INST (L=4,6,8)",
        )
        for r in sub_c:
            ax.annotate(
                f"L={r['L']}",
                (r["encode_4096x4096_1core_s"], K - r["k_eff"]),
                textcoords="offset points", xytext=(5, 4), fontsize=7.5, color=colors_k[K],
            )

    ax.set_xscale("log")
    ax.set_title("B. TCQ Rate Gap vs. Offline Viterbi Cost (4096² Layer, 1 CPU Core)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Offline Viterbi Encode Time per 4096×4096 Layer (sec, log)")
    ax.set_ylabel("Rate Gap to Shannon $K - K_{\\mathrm{eff}}$ (bits/wt, lower=better)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right", ncol=2, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Pathway C — CurveTQ vs. Hadamard across 3 Regimes (K=2 & K=4)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    regimes = ["R1_Activation_Outliers", "R2_Correlated_H_HeavyTail_W", "R3_Extreme_Weight_Outliers"]
    reg_labels = ["R1: Act. Outliers\n(100x H_jj)", "R2: Correlated H\n+ Student-t W", "R3: Extreme W\nOutliers (12σ)"]
    methods_c = [
        ("AWQ Channel-Scaled Scalar", "#7f7f7f"),
        ("CurveTQ-Diag (H_jj Viterbi)", "#ff7f0e"),
        ("CurveTQ-LDL (LDL + Viterbi)", "#1f77b4"),
        ("Hadamard + TCQ (QTIP-style)", "#2ca02c"),
        ("Hadamard + E8 (QuIP#-style)", "#9467bd"),
    ]
    x_pos = np.arange(len(regimes))
    width = 0.15
    for idx, (m_name, col) in enumerate(methods_c):
        vals = [
            [r["rel_hessian_mse"] for r in res_c["results"] if r["regime"] == reg and r["K"] == 2 and r["method"] == m_name][0]
            for reg in regimes
        ]
        short = m_name.split(" (")[0]
        ax.bar(x_pos + (idx - 2) * width, vals, width=width, color=col, label=short)

    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(reg_labels, fontsize=8.5)
    ax.set_title("C. CurveTQ (Zero Rotation) vs. Hadamard+TCQ/E8 at K=2", fontsize=11, fontweight="bold")
    ax.set_ylabel("Relative Hessian Proxy Loss (log, lower=better)")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: Pathway D — Small-Model Pareto Frontier (Equal Byte Budget)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    budgets = [16, 32, 64, 128, 192]
    # Show alpha=0.75 (typical LLM decay) and alpha=0.50 (shallow)
    for m_key, lbl, col, ls in [
        ("INT2_RTN", "2-bit Scalar RTN (2.13 bpw)", "#d62728", ":"),
        ("TCQ2_L6", "2-bit TCQ L=6 (2.09 bpw)", "#ff7f0e", "--"),
        ("MXFP4", "4-bit MXFP4 (4.25 bpw)", "#9467bd", "-."),
        ("NF4", "4-bit NF4 (4.25 bpw)", "#2ca02c", "-"),
        ("TCQ4_L6", "4-bit TCQ L=6 (4.09 bpw)", "#1f77b4", "-"),
    ]:
        ys = [
            [r["total_mse"] for r in res_d["results"] if r["alpha"] == 0.75 and r["budget_kb"] == b and r["method"] == m_key][0]
            for b in budgets
        ]
        ax.plot(budgets, ys, linestyle=ls, marker="o", ms=5, lw=1.8, color=col, label=lbl)

    ax.set_yscale("log")
    ax.set_title("D. Small-Model Pareto Trap (Equal Byte Budget, $\\alpha=0.75$)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Total Layer Byte Budget (KB, incl. scale & state metadata)")
    ax.set_ylabel("End-to-End Projection MSE (log, lower=better)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left", framealpha=0.92)

    fig.suptitle(
        "Problem 8: Breaking the Scalar Rate-Distortion Wall — TCQ (QTIP/CurveTQ) vs. E8 (QuIP#) vs. Scalar (MXFP4/NF4/AWQ)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    print("Running Pathway A...")
    res_a = run_pathway_a()
    print("Running Pathway B...")
    res_b = run_pathway_b()
    print("Running Pathway C...")
    res_c = run_pathway_c()
    print("Running Pathway D...")
    res_d = run_pathway_d()

    payload = {
        "pathway_a": res_a,
        "pathway_b": res_b,
        "pathway_c": res_c,
        "pathway_d": res_d,
    }
    json_path = out_dir / "results.json"
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved {json_path}")

    fig_path = out_dir / "rate_distortion_analysis.png"
    make_figure(res_a, res_b, res_c, res_d, fig_path)
    print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
