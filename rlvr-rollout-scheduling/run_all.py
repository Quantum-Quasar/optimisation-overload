"""Master runner for Problem 13 (RLVR Rollout-vs-Train Engine Scheduling).

Executes Pathways A, B, C, and D, saves structured JSON outputs to results/,
and generates four publication-quality figures in results/.
"""

from __future__ import annotations

import json
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathway_a_cluster_sim import run_pathway_a_experiments
from pathway_b_stragglers import run_pathway_b_experiments
from pathway_c_rl_staleness import run_pathway_c_experiments
from pathway_d_hetero_pools import run_pathway_d_experiments


RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def plot_pathway_a(res_a: dict, out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)

    # Left: Scale sweep (64, 128, 256 GPUs)
    scales = [r["n_gpus"] for r in res_a["scale_sweep"]]
    x = np.arange(len(scales))
    w = 0.19
    verl = [r["verl_colocated"]["mean_step_s"] for r in res_a["scale_sweep"]]
    static = [r["static_disagg"]["mean_step_s"] for r in res_a["scale_sweep"]]
    st1 = [r["stream_tau1"]["mean_step_s"] for r in res_a["scale_sweep"]]
    st2 = [r["stream_tau2"]["mean_step_s"] for r in res_a["scale_sweep"]]

    ax = axes[0]
    ax.bar(x - 1.5 * w, verl, w, label="Colocated veRL (tau=0)", color="#4C72B0")
    ax.bar(x - 0.5 * w, static, w, label="Static Disagg (tau=1)", color="#DD8452")
    ax.bar(x + 0.5 * w, st1, w, label="StreamRL (tau_max=1)", color="#55A868")
    ax.bar(x + 1.5 * w, st2, w, label="StreamRL (tau_max=2)", color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n} H100s" for n in scales])
    ax.set_ylabel("Mean RL Step Wall-Clock Time (s)")
    ax.set_title("Cluster Scale Sweep (70B, G=8, Pareto alpha=1.65)")
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Right: Tail-heaviness speedup vs veRL
    ax = axes[1]
    regimes = [r["regime"].replace("_", "\n") for r in res_a["tail_sweep"]]
    p99_p50 = [r["p99_to_p50_ratio"] for r in res_a["tail_sweep"]]
    sp_static = [r["static_speedup_vs_verl"] for r in res_a["tail_sweep"]]
    sp_stream = [r["stream_speedup_vs_verl"] for r in res_a["tail_sweep"]]

    ax.plot(p99_p50, sp_stream, "o-", linewidth=2.2, color="#C44E52", label="StreamRL (tau_max=2)")
    ax.plot(p99_p50, sp_static, "s--", linewidth=2.0, color="#DD8452", label="Static Disagg (tau=1)")
    ax.axhline(1.0, color="#4C72B0", linestyle=":", linewidth=1.4, label="veRL Colocated (1.0x)")
    ax.set_xlabel("CoT Heavy-Tail Ratio (P99 / P50 Length)")
    ax.set_ylabel("Throughput Speedup vs. veRL")
    ax.set_title("Speedup vs. CoT Tail Heaviness (128x H100)")
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pathway_b(res_b: dict, out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=160)

    # Left: Straggler mitigation comparison
    methods = res_b["methods_colocated"]
    labels = [m["method"].replace(" (", "\n(") for m in methods]
    speedups = [m["speedup_vs_base"] for m in methods]
    cost_effs = [m["cost_efficiency_vs_base"] for m in methods]
    y = np.arange(len(methods))

    ax = axes[0]
    ax.barh(y - 0.18, speedups, 0.35, label="Wall-Clock Speedup", color="#4C72B0")
    ax.barh(y + 0.18, cost_effs, 0.35, label="Cost Efficiency (Speedup / $)", color="#55A868")
    ax.axvline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Multiplier vs. Baseline 128x H100 veRL")
    ax.set_title("Straggler Mitigation: Speedup vs. Cost Efficiency")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    # Right: EAGLE-3 batch-size saturation & RL policy drift
    ax = axes[1]
    bs = [r["active_batch"] for r in res_b["eagle_batch_saturation"]]
    sf = [r["speedup_fresh"] for r in res_b["eagle_batch_saturation"]]
    sd = [r["speedup_kl_0.25"] for r in res_b["eagle_batch_saturation"]]
    ax.plot(bs, sf, "o-", linewidth=2.2, color="#2A9D8F", label="EAGLE-3 Fresh Draft (KL=0)")
    ax.plot(bs, sd, "s--", linewidth=2.0, color="#E76F51", label="EAGLE-3 Stale Draft (KL=0.25)")
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.2, label="Break-even (1.0x)")
    ax.axvspan(1, 12, color="#2A9D8F", alpha=0.10, label="Straggler Tail Regime (B<=12)")
    ax.set_xlabel("Active Decode Batch Size per TP=4 Replica")
    ax.set_ylabel("Effective Token Speedup vs. Standard AR")
    ax.set_title("EAGLE-3 Compute-Bound Saturation & Drift Cliff")
    ax.legend(fontsize=8.0, frameon=True)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pathway_c(res_c: dict, out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)

    # Left: Staleness cliff across update rules (Steps to 80% Pass@1 & Final Pass@1)
    ax = axes[0]
    styles = {
        "ppo_clip": ("o-", "#4C72B0", "GRPO PPO-Clip (eps=0.2)"),
        "dapo_clip_higher": ("s-", "#55A868", "DAPO Clip-Higher (0.2/0.28)"),
        "seq_is_clip": ("^--", "#C44E52", "Sequence-Level IS Clip"),
        "unclipped_naive": ("d:", "#8172B3", "Unclipped Naive IS"),
    }
    for mode, (fmt, col, lbl) in styles.items():
        rows = [r for r in res_c["staleness_sweep"] if r["update_mode"] == mode]
        taus = [r["tau"] for r in rows]
        p1 = [r["final_pass1"] * 100.0 for r in rows]
        ax.plot(taus, p1, fmt, color=col, linewidth=2.1, label=lbl)

    pm = res_c["partial_mix_sweep"]
    ax.plot(
        [r["tau"] for r in pm],
        [r["final_pass1"] * 100.0 for r in pm],
        "v-.", color="#E76F51", linewidth=2.0, label="StreamRL Partial-Rollout Mix (PPO)"
    )
    ax.axvline(4, color="gray", linestyle="--", alpha=0.6)
    ax.text(4.3, 74.0, "Staleness Cliff\n(tau >= 4..8)", fontsize=8, color="gray")
    ax.set_xlabel("Off-Policy Staleness tau (RL Steps)")
    ax.set_ylabel("Final Pass@1 (%)")
    ax.set_title("Off-Policy Staleness Cliff Across GRPO Objectives")
    ax.set_ylim(68, 102)
    ax.legend(fontsize=7.8, loc="lower left")
    ax.grid(alpha=0.3)

    # Right: Zero-advantage collapse analytical curve across regimes
    ax = axes[1]
    reg_styles = {
        "early_rl_hard": ("o-", "#C44E52", "Early RL (mean p=0.17)"),
        "mid_rl_balanced": ("s-", "#55A868", "Mid RL (mean p=0.50)"),
        "late_rl_saturated": ("^-", "#4C72B0", "Late RL (mean p=0.85)"),
        "bimodal_polarized": ("d--", "#DD8452", "Polarized Bimodal"),
    }
    for reg, (fmt, col, lbl) in reg_styles.items():
        rows = [r for r in res_c["zero_advantage_lab"]["analytical_collapse"] if r["regime"] == reg]
        gs = [r["G"] for r in rows]
        pz = [r["zero_adv_collapse_pct"] for r in rows]
        ax.plot(gs, pz, fmt, color=col, linewidth=2.1, label=lbl)
    ax.set_xlabel("GRPO Group Size G")
    ax.set_ylabel("Zero-Advantage Prompt Collapse (%)")
    ax.set_title("GRPO Zero-Advantage Collapse E[p^G + (1-p)^G]")
    ax.set_xticks([4, 8, 16, 32])
    ax.legend(fontsize=8.2, frameon=True)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pathway_d(res_d: dict, out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=160)

    # Left: Cost-per-RL-Step vs Step Wall-Clock Pareto plot
    ax = axes[0]
    color_map = {
        "homo_colocated": "#4C72B0",
        "homo_stream": "#55A868",
        "hetero_stream": "#C44E52",
    }
    marker_map = {
        "homo_colocated": "o",
        "homo_stream": "s",
        "hetero_stream": "^",
    }
    seen_arch = set()
    for c in res_d["all_configs"]:
        arch = c["arch"]
        lbl = arch.replace("_", " ").title() if arch not in seen_arch else None
        seen_arch.add(arch)
        ax.scatter(
            c["mean_step_s"], c["cost_per_rl_step_usd"],
            color=color_map[arch], marker=marker_map[arch], s=75, label=lbl, zorder=3
        )
        short_lbl = c["label"].replace("StreamRL: ", "").replace("veRL Colocated: ", "veRL ")
        ax.annotate(
            short_lbl,
            (c["mean_step_s"], c["cost_per_rl_step_usd"]),
            textcoords="offset points", xytext=(6, 4), fontsize=7.2
        )

    ax.set_xlabel("Mean RL Step Wall-Clock Latency (s)")
    ax.set_ylabel("Cost per RL Step ($ USD)")
    ax.set_title("Iso-Budget (~$384/hr) Cost vs. Latency Trade-Off")
    ax.legend(fontsize=8.2, loc="upper left")
    ax.grid(alpha=0.3)

    # Right: H20 Prefill / Long-Prompt Compute Cliff
    ax = axes[1]
    rows = res_d["h20_prefill_cliff"]
    pl = [r["prompt_len"] for r in rows]
    ax.plot(pl, [r["h20_b200_cost_usd"] for r in rows], "o-", linewidth=2.2, color="#C44E52", label="Hetero H20(R) + B200(T)")
    ax.plot(pl, [r["h200_b200_cost_usd"] for r in rows], "s-", linewidth=2.1, color="#DD8452", label="Hetero H200(R) + B200(T)")
    ax.plot(pl, [r["b200_homo_cost_usd"] for r in rows], "^-", linewidth=2.2, color="#55A868", label="Homo StreamRL B200")
    ax.set_xlabel("Initial Prompt Length (Tokens)")
    ax.set_ylabel("Cost per RL Step ($ USD)")
    ax.set_title("Long-Prompt / Re-Prefill Compute Cliff on Low-FLOP H20")
    ax.legend(fontsize=8.2, frameon=True)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()

    print("[1/4] Running Pathway A (Heavy-Tailed RLVR Cluster Simulator)...")
    res_a = run_pathway_a_experiments()
    print("[2/4] Running Pathway B (Straggler Mitigation: EAGLE-3 vs Migration vs Length-Budget)...")
    res_b = run_pathway_b_experiments()
    print("[3/4] Running Pathway C (Off-Policy Staleness Cliff & GRPO Zero-Advantage Lab)...")
    res_c = run_pathway_c_experiments()
    print("[4/4] Running Pathway D (Heterogeneous GPU Pool Co-Design & Pareto Curves)...")
    res_d = run_pathway_d_experiments()

    all_res = {
        "pathway_a": res_a,
        "pathway_b": res_b,
        "pathway_c": res_c,
        "pathway_d": res_d,
    }
    json_path = os.path.join(RESULTS_DIR, "all_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)

    plot_pathway_a(res_a, os.path.join(RESULTS_DIR, "pathway_a_cluster_scaling.png"))
    plot_pathway_b(res_b, os.path.join(RESULTS_DIR, "pathway_b_stragglers.png"))
    plot_pathway_c(res_c, os.path.join(RESULTS_DIR, "pathway_c_staleness_grpo.png"))
    plot_pathway_d(res_d, os.path.join(RESULTS_DIR, "pathway_d_hetero_pareto.png"))

    print(f"Done in {time.time() - t0:.1f}s. Saved JSON and 4 plots to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
