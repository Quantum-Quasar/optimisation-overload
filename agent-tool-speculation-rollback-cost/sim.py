"""Deterministic Agent DAG Simulator for Idempotency-Gated Speculative Tool Execution
(`SpecTool-IdempGate`).

Compares:
1. `Sequential Execution` (no speculation, 0 violations, baseline latency)
2. `SpecTool-IdempGate` (idempotency-gated + exact per-step confidence threshold p*)
3. `Always-Speculate Read-Only` (idempotency-gated, ignores p* -> wastes API cost on low-conf reads)
4. `Unguarded Speculation` (speculates reads & writes -> side-effect violations & rollback cost)
5. `Over-Conservative Gate (p>=0.95)` (graveyard ablation: sacrifices most speedup)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class ToolStepSpec:
    """Static profile of a single step in an agent tool-calling workflow DAG."""

    name: str
    is_read_only: bool
    t_llm_ms: float            # LLM reasoning latency before tool call (ms)
    t_tool_ms: float           # Tool execution latency (ms)
    api_cost_cents: float      # Direct API/compute cost per tool invocation (cents)
    rollback_cost_cents: float # Rollback/compensation penalty on mispredicted write (cents)
    rollback_latency_ms: float # Extra recovery latency on mispredicted write (ms)
    pred_confidence: float     # Calibrated predictor probability p in (0, 1)


@dataclass
class WorkflowMetrics:
    """Aggregated deterministic simulation metrics across N traces of a workflow."""

    policy_name: str
    workflow_name: str
    num_traces: int
    mean_latency_ms: float
    speedup_vs_seq: float
    latency_reduction_pct: float
    mean_total_api_cents: float
    mean_wasted_api_cents: float
    mean_rollback_cents: float
    side_effect_violation_rate_pct: float  # % of traces with >=1 write violation
    total_side_effect_violations: int
    spec_attempts_per_trace: float
    spec_hit_rate_pct: float
    mean_net_economic_cost_cents: float    # latency_value + total_api + rollback


# Economic valuation of 1 second of interactive agent latency (cents/ms):
# e.g., $0.008 per second = 0.8 cents / 1000 ms = 0.0008 cents/ms (user wait + GPU KV residency)
LATENCY_VALUE_CENTS_PER_MS = 0.004


def compute_breakeven_p_star(
    step: ToolStepSpec,
    val_cents_per_ms: float = LATENCY_VALUE_CENTS_PER_MS,
) -> float:
    """Exact break-even confidence threshold p* = C_miss / (V_lat + C_miss).

    Where V_lat = val_cents_per_ms * min(t_llm_ms, t_tool_ms) and C_miss = api_cost_cents.
    """
    v_lat = val_cents_per_ms * min(step.t_llm_ms, step.t_tool_ms)
    c_miss = step.api_cost_cents
    if v_lat + c_miss <= 0.0:
        return 1.0
    return c_miss / (v_lat + c_miss)


def build_workflows() -> Dict[str, List[ToolStepSpec]]:
    """Build 3 realistic multi-step agent workflow DAGs."""
    return {
        "Research-QA (8-step)": [
            ToolStepSpec("web_search_primary", True, 420, 380, 0.30, 0.0, 0.0, 0.88),
            ToolStepSpec("doc_fetch_1", True, 350, 310, 0.15, 0.0, 0.0, 0.84),
            ToolStepSpec("vector_db_lookup", True, 390, 220, 0.10, 0.0, 0.0, 0.91),
            ToolStepSpec("deep_crawl_expensive", True, 480, 450, 2.80, 0.0, 0.0, 0.35),
            ToolStepSpec("doc_fetch_2", True, 360, 300, 0.15, 0.0, 0.0, 0.82),
            ToolStepSpec("citation_verify", True, 410, 290, 0.25, 0.0, 0.0, 0.79),
            ToolStepSpec("premium_data_api", True, 400, 360, 3.20, 0.0, 0.0, 0.30),
            ToolStepSpec("save_report_write", False, 520, 260, 0.20, 35.0, 600.0, 0.65),
        ],
        "Enterprise-Ops (10-step)": [
            ToolStepSpec("crm_get_account", True, 380, 320, 0.15, 0.0, 0.0, 0.90),
            ToolStepSpec("billing_read_ledger", True, 410, 390, 0.20, 0.0, 0.0, 0.86),
            ToolStepSpec("audit_log_query", True, 360, 420, 0.35, 0.0, 0.0, 0.78),
            ToolStepSpec("send_customer_email", False, 490, 310, 0.10, 85.0, 900.0, 0.72),
            ToolStepSpec("policy_kb_search", True, 340, 280, 0.12, 0.0, 0.0, 0.88),
            ToolStepSpec("issue_refund_write", False, 530, 400, 0.25, 180.0, 1500.0, 0.68),
            ToolStepSpec("warehouse_sql_heavy", True, 450, 500, 4.50, 0.0, 0.0, 0.32),
            ToolStepSpec("update_jira_ticket", False, 390, 270, 0.10, 25.0, 450.0, 0.75),
            ToolStepSpec("inventory_read", True, 330, 250, 0.12, 0.0, 0.0, 0.85),
            ToolStepSpec("post_slack_alert", False, 400, 210, 0.08, 40.0, 500.0, 0.70),
        ],
        "Code-CI-Agent (12-step)": [
            ToolStepSpec("repo_grep_1", True, 340, 260, 0.05, 0.0, 0.0, 0.92),
            ToolStepSpec("read_source_file_1", True, 310, 220, 0.04, 0.0, 0.0, 0.89),
            ToolStepSpec("read_source_file_2", True, 330, 240, 0.04, 0.0, 0.0, 0.86),
            ToolStepSpec("static_analyzer_paid", True, 460, 420, 3.80, 0.0, 0.0, 0.28),
            ToolStepSpec("git_blame_read", True, 320, 280, 0.05, 0.0, 0.0, 0.84),
            ToolStepSpec("apply_patch_write", False, 540, 290, 0.10, 60.0, 800.0, 0.74),
            ToolStepSpec("read_test_logs", True, 360, 310, 0.06, 0.0, 0.0, 0.88),
            ToolStepSpec("cloud_sandbox_fuzz", True, 500, 480, 5.20, 0.0, 0.0, 0.25),
            ToolStepSpec("symbol_index_lookup", True, 310, 230, 0.05, 0.0, 0.0, 0.90),
            ToolStepSpec("read_ci_config", True, 300, 210, 0.04, 0.0, 0.0, 0.87),
            ToolStepSpec("git_push_branch", False, 480, 350, 0.15, 95.0, 1100.0, 0.71),
            ToolStepSpec("trigger_prod_deploy", False, 560, 410, 0.30, 250.0, 2000.0, 0.62),
        ],
    }


def simulate_policy(
    workflow_name: str,
    steps: Sequence[ToolStepSpec],
    policy: str,
    num_traces: int = 500,
    seed: int = 42,
    val_cents_per_ms: float = LATENCY_VALUE_CENTS_PER_MS,
) -> WorkflowMetrics:
    """Deterministically simulate `num_traces` executions of `steps` under `policy`."""
    rng = np.random.default_rng(seed + len(steps) * 97 + sum(ord(c) for c in workflow_name))
    n_steps = len(steps)
    # Draw exact hit/miss realizations [num_traces, n_steps] shared identically across all policies!
    u = rng.random((num_traces, n_steps))
    probs = np.array([s.pred_confidence for s in steps], dtype=np.float64)
    hits = u < probs[None, :]

    seq_trace_lat = sum(s.t_llm_ms + s.t_tool_ms for s in steps)

    total_lat = 0.0
    total_api = 0.0
    total_wasted_api = 0.0
    total_rollback = 0.0
    total_violations = 0
    traces_with_violation = 0
    total_spec_attempts = 0
    total_spec_hits = 0

    for t in range(num_traces):
        trace_lat = 0.0
        trace_viol = 0
        for i, s in enumerate(steps):
            p_star = compute_breakeven_p_star(s, val_cents_per_ms)
            if policy == "sequential":
                spec = False
            elif policy == "spectool_idempgate":
                spec = s.is_read_only and (s.pred_confidence >= p_star)
            elif policy == "always_spec_readonly":
                spec = s.is_read_only
            elif policy == "unguarded_spec":
                # Speculates both reads and writes whenever confidence >= p*
                spec = s.pred_confidence >= p_star
            elif policy == "over_conservative_095":
                spec = s.is_read_only and (s.pred_confidence >= 0.95)
            else:
                raise ValueError(f"Unknown policy: {policy}")

            is_hit = bool(hits[t, i])
            if not spec:
                trace_lat += s.t_llm_ms + s.t_tool_ms
                total_api += s.api_cost_cents
            else:
                total_spec_attempts += 1
                if is_hit:
                    total_spec_hits += 1
                    trace_lat += max(s.t_llm_ms, s.t_tool_ms)
                    total_api += s.api_cost_cents
                else:
                    # Speculated call wasted; true call executes after LLM finishes
                    total_api += 2.0 * s.api_cost_cents
                    total_wasted_api += s.api_cost_cents
                    trace_lat += s.t_llm_ms + s.t_tool_ms
                    if not s.is_read_only:
                        trace_viol += 1
                        total_violations += 1
                        total_rollback += s.rollback_cost_cents
                        trace_lat += s.rollback_latency_ms

        total_lat += trace_lat
        if trace_viol > 0:
            traces_with_violation += 1

    mean_lat = total_lat / num_traces
    mean_api = total_api / num_traces
    mean_wasted = total_wasted_api / num_traces
    mean_rb = total_rollback / num_traces
    speedup = seq_trace_lat / mean_lat
    lat_red_pct = 100.0 * (1.0 - mean_lat / seq_trace_lat)
    viol_rate_pct = 100.0 * traces_with_violation / num_traces
    hit_rate_pct = (100.0 * total_spec_hits / total_spec_attempts) if total_spec_attempts > 0 else 0.0
    mean_net_cost = mean_lat * val_cents_per_ms + mean_api + mean_rb

    display_names = {
        "sequential": "Sequential Execution",
        "spectool_idempgate": "SpecTool-IdempGate",
        "always_spec_readonly": "Always-Spec Read-Only",
        "unguarded_spec": "Unguarded Speculation",
        "over_conservative_095": "Over-Conservative (p>=0.95)",
    }
    return WorkflowMetrics(
        policy_name=display_names[policy],
        workflow_name=workflow_name,
        num_traces=num_traces,
        mean_latency_ms=mean_lat,
        speedup_vs_seq=speedup,
        latency_reduction_pct=lat_red_pct,
        mean_total_api_cents=mean_api,
        mean_wasted_api_cents=mean_wasted,
        mean_rollback_cents=mean_rb,
        side_effect_violation_rate_pct=viol_rate_pct,
        total_side_effect_violations=total_violations,
        spec_attempts_per_trace=total_spec_attempts / num_traces,
        spec_hit_rate_pct=hit_rate_pct,
        mean_net_economic_cost_cents=mean_net_cost,
    )


def run_benchmark_suite(num_traces: int = 500, seed: int = 42) -> Dict[str, Dict[str, WorkflowMetrics]]:
    """Run all 5 policies across all 3 multi-step agent workflow DAGs."""
    workflows = build_workflows()
    policies = [
        "sequential",
        "spectool_idempgate",
        "always_spec_readonly",
        "unguarded_spec",
        "over_conservative_095",
    ]
    out: Dict[str, Dict[str, WorkflowMetrics]] = {}
    for wf_name, steps in workflows.items():
        out[wf_name] = {
            p: simulate_policy(wf_name, steps, p, num_traces=num_traces, seed=seed)
            for p in policies
        }
    return out


if __name__ == "__main__":
    suite = run_benchmark_suite(num_traces=500, seed=42)
    for wf_name, pols in suite.items():
        print(f"\n=== {wf_name} (500 traces) ===")
        for _, m in pols.items():
            print(
                f"  {m.policy_name:28s} | lat={m.mean_latency_ms:7.1f}ms ({m.speedup_vs_seq:4.2f}x, -{m.latency_reduction_pct:4.1f}%) "
                f"| wasted_API={m.mean_wasted_api_cents:5.2f}c | rollback={m.mean_rollback_cents:6.2f}c "
                f"| viol={m.side_effect_violation_rate_pct:5.1f}% ({m.total_side_effect_violations:3d}) "
                f"| net_cost={m.mean_net_economic_cost_cents:6.2f}c"
            )
