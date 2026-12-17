"""Pathway C: PASTE Speculative Tool Execution vs. Wasted-Quota & Rollback Cost.

Simulates realistic agent tool-transition Markov chains:
  1. Coding workflow:   read_file -> grep_search -> edit_file -> pytest -> git_diff -> finish
  2. Research workflow: web_search -> fetch_url -> extract_table -> cite_check -> finish

Compares:
  - serial_react:       Sequential LLM -> Tool -> LLM barriers
  - llmcompiler_dag:    Parallel DAG compilation of independent read-only tool calls
  - paste_always:       Always speculatively executes predicted read-only tool during LLM decode
  - paste_gated:        Confidence-gated PASTE: only speculates when predicted accuracy
                        exceeds max(p_lat*, p_econ*) and tool is verified read-only

Sweeps speculation accuracy p_hit in [0.2, 0.9] and tool latency T_tool in [0.2, 10.0] s
to identify the exact Pareto frontier and dead-end regime ([NOT PROMISING]).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from models import (
    H100_70B_BF16,
    paste_economic_breakeven_phit,
    paste_latency_breakeven_phit,
)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    read_only: bool
    mean_latency_sec: float
    api_cpu_cost_usd: float  # Cost per tool invocation (API fee or sandbox CPU)
    rollback_sec: float  # Cleanup / abort latency on mis-speculation
    parallelizable_fanout: int = 1  # Avg independent calls LLMCompiler can batch


CODING_TOOLS: Dict[str, ToolSpec] = {
    "read_file": ToolSpec("read_file", True, 0.25, 0.0005, 0.02, parallelizable_fanout=2),
    "grep_search": ToolSpec("grep_search", True, 0.40, 0.0008, 0.02, parallelizable_fanout=2),
    "edit_file": ToolSpec("edit_file", False, 0.20, 0.0005, 0.00, parallelizable_fanout=1),
    "pytest": ToolSpec("pytest", True, 3.50, 0.0060, 0.15, parallelizable_fanout=1),
    "git_diff": ToolSpec("git_diff", True, 0.30, 0.0005, 0.02, parallelizable_fanout=1),
}

# Realistic coding Markov chain transition matrix (rows sum to 1)
CODING_TRANSITIONS: Dict[str, List[Tuple[str, float]]] = {
    "START": [("grep_search", 0.55), ("read_file", 0.45)],
    "grep_search": [("read_file", 0.78), ("grep_search", 0.12), ("edit_file", 0.10)],
    "read_file": [("edit_file", 0.52), ("read_file", 0.28), ("grep_search", 0.15), ("FINISH", 0.05)],
    "edit_file": [("pytest", 0.82), ("git_diff", 0.10), ("edit_file", 0.08)],
    "pytest": [("FINISH", 0.38), ("read_file", 0.37), ("edit_file", 0.25)],
    "git_diff": [("pytest", 0.50), ("FINISH", 0.50)],
}

RESEARCH_TOOLS: Dict[str, ToolSpec] = {
    "web_search": ToolSpec("web_search", True, 1.20, 0.0100, 0.05, parallelizable_fanout=3),
    "fetch_url": ToolSpec("fetch_url", True, 2.80, 0.0080, 0.10, parallelizable_fanout=3),
    "extract_table": ToolSpec("extract_table", True, 0.80, 0.0020, 0.04, parallelizable_fanout=2),
    "cite_check": ToolSpec("cite_check", True, 1.50, 0.0050, 0.05, parallelizable_fanout=2),
}

RESEARCH_TRANSITIONS: Dict[str, List[Tuple[str, float]]] = {
    "START": [("web_search", 0.85), ("fetch_url", 0.15)],
    "web_search": [("fetch_url", 0.72), ("web_search", 0.20), ("FINISH", 0.08)],
    "fetch_url": [("extract_table", 0.35), ("fetch_url", 0.30), ("cite_check", 0.20), ("FINISH", 0.15)],
    "extract_table": [("cite_check", 0.50), ("web_search", 0.25), ("FINISH", 0.25)],
    "cite_check": [("FINISH", 0.65), ("web_search", 0.20), ("fetch_url", 0.15)],
}


def sample_trajectory(
    transitions: Dict[str, List[Tuple[str, float]]],
    rng: np.random.Generator,
    max_steps: int = 16,
) -> List[str]:
    """Sample a single agent tool trajectory from the Markov chain."""
    state = "START"
    traj: List[str] = []
    for _ in range(max_steps):
        choices, probs = zip(*transitions[state])
        nxt = str(rng.choice(choices, p=probs))
        if nxt == "FINISH":
            break
        traj.append(nxt)
        state = nxt
    if not traj:
        traj.append(transitions["START"][0][0])
    return traj


def simulate_workflow(
    workflow_name: str,
    mode: str,
    p_hit_override: float | None = None,
    t_tool_scale: float = 1.0,
    t_llm_sec: float = 2.2,
    c_wait_per_sec: float = H100_70B_BF16.gpu_cost_per_sec,
    num_episodes: int = 400,
    seed: int = 42,
) -> Dict[str, object]:
    """Simulate `num_episodes` agent trajectories under the specified execution mode.

    Modes:
      - "serial_react"
      - "llmcompiler_dag"
      - "paste_always"
      - "paste_gated"
    """
    rng = np.random.default_rng(seed)
    if workflow_name == "coding":
        tools, transitions = CODING_TOOLS, CODING_TRANSITIONS
    elif workflow_name == "research":
        tools, transitions = RESEARCH_TOOLS, RESEARCH_TRANSITIONS
    else:
        raise ValueError(f"Unknown workflow: {workflow_name}")

    # Precompute Markov most-likely next tool & transition probability from each state
    markov_top1: Dict[str, Tuple[str, float]] = {}
    for st, edges in transitions.items():
        best_tool, best_p = max(edges, key=lambda x: x[1])
        markov_top1[st] = (best_tool, best_p)

    episode_latencies = []
    episode_tool_costs = []
    episode_total_econ_costs = []
    total_tool_calls = 0
    wasted_spec_calls = 0
    spec_attempts = 0
    spec_hits = 0

    for _ in range(num_episodes):
        traj = sample_trajectory(transitions, rng)
        ep_lat = 0.0
        ep_tool_usd = 0.0

        if mode == "serial_react":
            for tool_name in traj:
                spec = tools[tool_name]
                t_tool = max(0.05, rng.lognormal(np.log(spec.mean_latency_sec * t_tool_scale), 0.25))
                t_llm = max(0.3, rng.normal(t_llm_sec, 0.25))
                ep_lat += t_llm + t_tool
                ep_tool_usd += spec.api_cpu_cost_usd
                total_tool_calls += 1

        elif mode == "llmcompiler_dag":
            # Planner overhead at start + occasional replanning on invalid DAG (8%)
            ep_lat += 0.65 * t_llm_sec
            i = 0
            while i < len(traj):
                tool_name = traj[i]
                spec = tools[tool_name]
                # Group up to `parallelizable_fanout` consecutive read-only calls into one parallel wave
                wave = [tool_name]
                if spec.read_only and spec.parallelizable_fanout > 1:
                    j = i + 1
                    while (
                        j < len(traj)
                        and len(wave) < spec.parallelizable_fanout
                        and tools[traj[j]].read_only
                    ):
                        wave.append(traj[j])
                        j += 1
                # Wave runs concurrently: latency = 1 LLM planning/join step + max(tool_latencies)
                wave_t_tools = [
                    max(0.05, rng.lognormal(np.log(tools[w].mean_latency_sec * t_tool_scale), 0.25))
                    for w in wave
                ]
                t_llm = max(0.3, rng.normal(t_llm_sec, 0.25))
                ep_lat += t_llm + max(wave_t_tools)
                for w in wave:
                    ep_tool_usd += tools[w].api_cpu_cost_usd
                    total_tool_calls += 1

                # Invalid DAG replanning penalty (8% chance per wave if wave > 1)
                if len(wave) > 1 and rng.random() < 0.08:
                    ep_lat += 0.8 * t_llm_sec
                i += len(wave)

        elif mode in ("paste_always", "paste_gated"):
            prev_state = "START"
            for tool_name in traj:
                spec = tools[tool_name]
                t_tool = max(0.05, rng.lognormal(np.log(spec.mean_latency_sec * t_tool_scale), 0.25))
                t_llm = max(0.3, rng.normal(t_llm_sec, 0.25))

                pred_tool, markov_p = markov_top1[prev_state]
                # If p_hit_override is given, use it as the calibrated predictor accuracy
                eff_p_hit = p_hit_override if p_hit_override is not None else markov_p

                can_speculate = (pred_tool != "FINISH") and (pred_tool in tools) and tools[pred_tool].read_only
                do_speculate = False
                if can_speculate:
                    pred_spec = tools[pred_tool]
                    pred_t_tool = pred_spec.mean_latency_sec * t_tool_scale
                    if mode == "paste_always":
                        do_speculate = True
                    else:
                        p_lat_star = paste_latency_breakeven_phit(t_llm_sec, pred_t_tool, pred_spec.rollback_sec)
                        p_econ_star = paste_economic_breakeven_phit(
                            t_llm_sec, pred_t_tool, pred_spec.api_cpu_cost_usd, c_wait_per_sec, pred_spec.rollback_sec
                        )
                        do_speculate = eff_p_hit >= max(p_lat_star, p_econ_star)

                if do_speculate:
                    spec_attempts += 1
                    pred_spec = tools[pred_tool]
                    # Hit occurs with probability eff_p_hit (when override is set) or exact state match
                    is_hit = (rng.random() < eff_p_hit) if (p_hit_override is not None) else (pred_tool == tool_name)
                    if is_hit:
                        spec_hits += 1
                        # Overlap LLM decode with speculative tool execution!
                        ep_lat += max(t_llm, t_tool)
                        ep_tool_usd += spec.api_cpu_cost_usd
                        total_tool_calls += 1
                    else:
                        wasted_spec_calls += 1
                        # Miss: discard speculative call (pay its quota + rollback), then run real tool serially
                        ep_lat += t_llm + pred_spec.rollback_sec + t_tool
                        ep_tool_usd += pred_spec.api_cpu_cost_usd + spec.api_cpu_cost_usd
                        total_tool_calls += 2
                else:
                    # Non-speculative serial step (e.g., side-effecting edit_file or low-confidence gate)
                    ep_lat += t_llm + t_tool
                    ep_tool_usd += spec.api_cpu_cost_usd
                    total_tool_calls += 1

                prev_state = tool_name
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Total economic cost = GPU/KV-residency cost over episode + tool API/CPU cost
        ep_econ_usd = ep_lat * c_wait_per_sec + ep_tool_usd
        episode_latencies.append(ep_lat)
        episode_tool_costs.append(ep_tool_usd)
        episode_total_econ_costs.append(ep_econ_usd)

    lat_arr = np.array(episode_latencies)
    tool_arr = np.array(episode_tool_costs)
    econ_arr = np.array(episode_total_econ_costs)

    return {
        "workflow": workflow_name,
        "mode": mode,
        "p_hit_override": p_hit_override,
        "t_tool_scale": t_tool_scale,
        "p50_latency_sec": round(float(np.percentile(lat_arr, 50)), 3),
        "p99_latency_sec": round(float(np.percentile(lat_arr, 99)), 3),
        "mean_latency_sec": round(float(lat_arr.mean()), 3),
        "mean_tool_cost_usd": round(float(tool_arr.mean()), 5),
        "mean_total_econ_usd": round(float(econ_arr.mean()), 5),
        "wasted_quota_pct": round(100.0 * wasted_spec_calls / max(1, total_tool_calls), 2),
        "spec_hit_rate_pct": round(100.0 * spec_hits / max(1, spec_attempts), 2),
        "spec_attempts": spec_attempts,
    }


def run_pathway_c_experiments() -> Dict[str, object]:
    """Run full Pathway C comparison and (p_hit, T_tool) Pareto/dead-end sweep."""
    # 1. Head-to-head workflow comparison (natural Markov transition probabilities)
    workflow_comparison = {}
    for wf in ["coding", "research"]:
        wf_res = {}
        for mode in ["serial_react", "llmcompiler_dag", "paste_always", "paste_gated"]:
            wf_res[mode] = simulate_workflow(wf, mode, num_episodes=500, seed=42)
        workflow_comparison[wf] = wf_res

    # 2. Exact (p_hit, T_tool) Pareto frontier & dead-end sweep on single-step & coding workflow
    p_hits = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    t_tools = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    t_llm = 2.2
    c_wait = H100_70B_BF16.gpu_cost_per_sec  # $0.0022/s
    c_tool_api = 0.008  # $0.008/call (realistic search/API or sandbox pytest cost)
    t_rollback = 0.15

    analytical_frontier = []
    for t_tool in t_tools:
        p_lat = paste_latency_breakeven_phit(t_llm, t_tool, t_rollback)
        p_econ = paste_economic_breakeven_phit(t_llm, t_tool, c_tool_api, c_wait, t_rollback)
        analytical_frontier.append({
            "t_tool_sec": t_tool,
            "p_hit_latency_breakeven": round(p_lat, 3),
            "p_hit_economic_breakeven": round(p_econ, 3),
            "max_latency_saving_pct_at_p90": round(
                100.0 * (0.9 * min(t_llm, t_tool) - 0.1 * t_rollback) / (t_llm + t_tool), 2
            ),
        })

    # Empirical 2D grid of (p_hit, t_tool_scale) on research workflow (high API cost)
    pareto_grid = []
    baseline_by_scale = {}
    for scale in [0.25, 0.5, 1.0, 2.0, 3.0]:
        baseline_by_scale[scale] = simulate_workflow(
            "research", "serial_react", t_tool_scale=scale, num_episodes=300, seed=42
        )

    for p_hit in p_hits:
        for scale in [0.25, 0.5, 1.0, 2.0, 3.0]:
            res = simulate_workflow(
                "research", "paste_always", p_hit_override=p_hit, t_tool_scale=scale, num_episodes=300, seed=42
            )
            base = baseline_by_scale[scale]
            lat_saving_pct = 100.0 * (base["mean_latency_sec"] - res["mean_latency_sec"]) / base["mean_latency_sec"]
            econ_saving_pct = 100.0 * (base["mean_total_econ_usd"] - res["mean_total_econ_usd"]) / base["mean_total_econ_usd"]
            pareto_grid.append({
                "p_hit": p_hit,
                "t_tool_scale": scale,
                "mean_latency_sec": res["mean_latency_sec"],
                "lat_saving_pct": round(lat_saving_pct, 2),
                "econ_saving_pct": round(econ_saving_pct, 2),
                "wasted_quota_pct": res["wasted_quota_pct"],
                "regime": "PROMISING" if (lat_saving_pct > 5.0 and econ_saving_pct > 0.0) else "DEAD_END",
            })

    return {
        "workflow_comparison": workflow_comparison,
        "analytical_frontier": analytical_frontier,
        "research_pareto_grid": pareto_grid,
    }


if __name__ == "__main__":
    import json
    res = run_pathway_c_experiments()
    print(json.dumps(res["workflow_comparison"], indent=2))
    print(json.dumps(res["analytical_frontier"], indent=2))
