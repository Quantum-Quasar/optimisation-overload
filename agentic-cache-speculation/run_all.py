"""Master experiment runner for Problem 10: Agentic Serving Efficiency.

Runs all four pathways (A, B, C, D), saves JSON outputs to `results/all_results.json`,
and generates summary plots in `results/`.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pathway_a_compaction import run_pathway_a_experiments
from pathway_b_routing import run_pathway_b_experiments
from pathway_c_paste import run_pathway_c_experiments
from pathway_d_unified import run_pathway_d_experiments


RESULTS_DIR = Path(__file__).parent / "results"


def plot_pathway_a(res_a: dict) -> None:
    hm = res_a["heatmap"]
    data = np.array(hm["pct_gpu_time_delta"])
    rhos = hm["rhos"]
    Rs = hm["Rs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: Heatmap of % GPU-time change (red = worse, green = better)
    im = ax1.imshow(data, cmap="RdYlGn_r", aspect="auto", vmin=-45, vmax=45)
    ax1.set_xticks(range(len(Rs)))
    ax1.set_xticklabels([str(r) for r in Rs])
    ax1.set_yticks(range(len(rhos)))
    ax1.set_yticklabels([f"{rho:.1f} ({1/rho:.1f}x)" for rho in rhos])
    ax1.set_xlabel("Remaining Turns (R)")
    ax1.set_ylabel("Retention Ratio rho (Compression)")
    ax1.set_title("Pathway A: GPU-Time Delta (%) vs. Keeping Cached Prefix\n(Red = Strictly Worse / Cache Invalidation Loss)")
    for i in range(len(rhos)):
        for j in range(len(Rs)):
            val = data[i, j]
            ax1.text(j, i, f"{val:+.0f}%", ha="center", va="center", fontsize=8,
                     color="white" if abs(val) > 25 else "black")
    fig.colorbar(im, ax=ax1, label="GPU-Time Change (%)")

    # Right: Analytical R* curves (H100 BF16 vs H200 FP8 vs Anthropic API)
    bf16 = res_a["hw_breakeven"]["70B-BF16-H100-TP2"]
    fp8 = res_a["hw_breakeven"]["70B-FP8-H200"]
    api = res_a["api_breakeven"]["Anthropic_Cache (0.10x read, 1.25x write)"]
    xs = [r["rho"] for r in bf16]
    ax2.plot(xs, [r["r_star_analytical_llmlingua"] for r in bf16], "o-", label="H100 70B-BF16 (LLMLingua-2)")
    ax2.plot(xs, [r["r_star_analytical_llmlingua"] for r in fp8], "s-", label="H200 70B-FP8 (LLMLingua-2)")
    ax2.plot(xs, [r["r_star_analytical"] for r in api], "^--", label="Anthropic API Cache (0.1x read / 1.25x write)")
    ax2.set_xlabel("Retention Ratio rho")
    ax2.set_ylabel("Break-Even Remaining Turns R*")
    ax2.set_title("Exact Break-Even Horizon R*(rho)\n(Below Curve = Compaction Strictly Worse)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "pathway_a_breakeven.png", dpi=150)
    plt.close(fig)


def plot_pathway_b(res_b: dict) -> None:
    sweep = res_b["coding_8rep_sweep"]
    rates = [row["req_per_sec"] for row in sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    styles = {
        "round_robin": ("gray", "--", "o", "Round-Robin"),
        "least_loaded": ("#1f77b4", "-.", "s", "Least-Loaded"),
        "parrot_strict": ("#d62728", "-", "^", "Parrot Strict Affinity"),
        "bounded_p2c": ("#2ca02c", "-", "D", "Bounded-Imbalance P2C"),
    }

    for pol, (col, ls, mk, label) in styles.items():
        p99 = [row[pol]["p99_ttft_ms"] for row in sweep]
        hit = [row[pol]["cache_hit_rate_pct"] for row in sweep]
        ax1.plot(rates, p99, color=col, linestyle=ls, marker=mk, label=label, linewidth=2)
        ax2.plot(rates, hit, color=col, linestyle=ls, marker=mk, label=label, linewidth=2)

    ax1.set_xlabel("Cluster Request Arrival Rate (req/s, 8 Replicas)")
    ax1.set_ylabel("p99 TTFT (ms)")
    ax1.set_title("Pathway B: p99 TTFT vs. Arrival Rate\n(Parrot Hot-Spotting Knee)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.set_xlabel("Cluster Request Arrival Rate (req/s, 8 Replicas)")
    ax2.set_ylabel("KV Prefix Cache Hit Rate (%)")
    ax2.set_title("KV Cache Hit Rate vs. Arrival Rate")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "pathway_b_routing_hotspot.png", dpi=150)
    plt.close(fig)


def plot_pathway_c(res_c: dict) -> None:
    grid = res_c["research_pareto_grid"]
    p_hits = sorted(list({g["p_hit"] for g in grid}))
    scales = sorted(list({g["t_tool_scale"] for g in grid}))

    econ_mat = np.zeros((len(p_hits), len(scales)))
    lat_mat = np.zeros((len(p_hits), len(scales)))
    for g in grid:
        i = p_hits.index(g["p_hit"])
        j = scales.index(g["t_tool_scale"])
        econ_mat[i, j] = g["econ_saving_pct"]
        lat_mat[i, j] = g["lat_saving_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    im1 = ax1.imshow(lat_mat, cmap="RdYlGn", aspect="auto", vmin=-15, vmax=35)
    ax1.set_xticks(range(len(scales)))
    ax1.set_xticklabels([f"{s}x" for s in scales])
    ax1.set_yticks(range(len(p_hits)))
    ax1.set_yticklabels([f"{p:.1f}" for p in p_hits])
    ax1.set_xlabel("Tool Latency Scale (vs. Baseline Research Tools)")
    ax1.set_ylabel("Speculation Accuracy p_hit")
    ax1.set_title("Pathway C: PASTE Latency Saving (%) vs. Serial ReAct")
    for i in range(len(p_hits)):
        for j in range(len(scales)):
            ax1.text(j, i, f"{lat_mat[i, j]:+.1f}%", ha="center", va="center", fontsize=8)
    fig.colorbar(im1, ax=ax1, label="Latency Saving (%)")

    im2 = ax2.imshow(econ_mat, cmap="RdYlGn", aspect="auto", vmin=-30, vmax=25)
    ax2.set_xticks(range(len(scales)))
    ax2.set_xticklabels([f"{s}x" for s in scales])
    ax2.set_yticks(range(len(p_hits)))
    ax2.set_yticklabels([f"{p:.1f}" for p in p_hits])
    ax2.set_xlabel("Tool Latency Scale (vs. Baseline Research Tools)")
    ax2.set_ylabel("Speculation Accuracy p_hit")
    ax2.set_title("PASTE Net Economic Saving (%)\n(Red = Dead-End Regime: Wasted Quota > Latency Value)")
    for i in range(len(p_hits)):
        for j in range(len(scales)):
            ax2.text(j, i, f"{econ_mat[i, j]:+.1f}%", ha="center", va="center", fontsize=8)
    fig.colorbar(im2, ax=ax2, label="Net Economic Saving (%)")

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "pathway_c_paste_pareto.png", dpi=150)
    plt.close(fig)


def plot_pathway_d(res_d: dict) -> None:
    rows = res_d["unified_comparison"]
    names = [r["policy"] for r in rows]
    p50 = [r["p50_task_sec"] for r in rows]
    p99 = [r["p99_task_sec"] for r in rows]
    gpu = [r["total_gpu_sec"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x = np.arange(len(names))
    w = 0.35

    ax1.bar(x - w / 2, p50, w, label="p50 Task Completion (s)", color="#1f77b4")
    ax1.bar(x + w / 2, p99, w, label="p99 Task Completion (s)", color="#ff7f0e")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylabel("Task Completion Time (s)")
    ax1.set_title("Pathway D: End-to-End Task Completion Time (8 Replicas)")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend()

    colors = ["#7f7f7f", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#17becf"]
    ax2.bar(x, gpu, color=colors[: len(names)])
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax2.set_ylabel("Total Cluster GPU-Seconds")
    ax2.set_title("Total GPU-Seconds Consumed Across 120 Multi-Turn Sessions")
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "pathway_d_unified.png", dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("Running Pathway A (Context Compaction vs KV Prefix-Cache Invalidation)...")
    res_a = run_pathway_a_experiments()
    plot_pathway_a(res_a)

    print("Running Pathway B (Parrot Co-Location vs Load-Imbalance Hot-Spotting)...")
    res_b = run_pathway_b_experiments()
    plot_pathway_b(res_b)

    print("Running Pathway C (PASTE Speculative Tool Execution vs Wasted Quota)...")
    res_c = run_pathway_c_experiments()
    plot_pathway_c(res_c)

    print("Running Pathway D (Unified Agentic Serving Controller)...")
    res_d = run_pathway_d_experiments()
    plot_pathway_d(res_d)

    all_results = {
        "pathway_a": res_a,
        "pathway_b": res_b,
        "pathway_c": res_c,
        "pathway_d": res_d,
    }
    out_path = RESULTS_DIR / "all_results.json"
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"Done in {time.perf_counter() - t0:.2f}s. Saved results to {out_path}")


if __name__ == "__main__":
    main()
