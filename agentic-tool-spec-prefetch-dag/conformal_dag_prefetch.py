"""Conformal Uncertainty-Gated Speculative Tool & RAG Prefetching over Dynamic Agentic DAGs.

Implements:
- Novel Algorithm 2 (`Conformal-DAG-SpecPrefetch`): Online Adaptive Conformal
  Inference (ACI) uncertainty gating + DAG critical-path value-of-speculation
  prefetching + strict read-only tool purity enforcement.
- Strong Baseline (`NonSpec-Parallel-DAG`): Executes independent DAG nodes in
  parallel (LLMCompiler-style) without speculative tool/RAG prefetching.
- Dead End 1 (`Always-Speculate-AllBranches`): Eagerly prefetches candidate tool
  and RAG calls at every DAG node without conformal gating or critical-path
  filtering (explodes rollback waste & API cost under uncertainty/OOD shifts).
- Dead End 2 (`Static-Confidence-NoConformal`): Fixed uncalibrated softmax
  threshold (p >= 0.70) tuned in-distribution; collapses under overconfident OOD
  distribution shift, violating the target rollback/miscoverage budget alpha.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class DAGNode:
    """Single node in an agentic execution DAG."""

    node_id: int
    parents: Tuple[int, ...]
    llm_ms: float            # LLM reasoning / tool-call generation latency (ms)
    tool_ms: float           # External tool or RAG retrieval latency (ms)
    tool_cost: float         # Dollar / compute cost per tool/RAG invocation
    is_read_only: bool       # Only read-only/idempotent tools may be speculated
    pred_confidence: float   # Predictor's raw softmax confidence p_hat in [0, 1]
    actual_hit: bool         # Ground-truth realization: did speculative args match?


@dataclass(frozen=True)
class AgenticDAG:
    dag_id: int
    regime: str  # "in_dist" or "ood_shift"
    nodes: Tuple[DAGNode, ...]


@dataclass(frozen=True)
class DAGMetrics:
    policy: str
    mean_makespan_ms: float
    p95_makespan_ms: float
    p99_makespan_ms: float
    speedup_vs_nonspec: float
    total_spec_launches: int
    spec_hits: int
    spec_misses: int
    empirical_miss_rate: float
    ood_miss_rate: float
    wasted_tool_cost: float
    total_tool_cost: float
    waste_cost_pct: float
    side_effect_violations: int
    non_critical_wasted_launches: int


def compute_dag_critical_slack(nodes: Sequence[DAGNode]) -> Tuple[float, Dict[int, float]]:
    """Exact max-plus topological DP for baseline makespan and per-node critical-path slack."""
    est: Dict[int, float] = {}
    eft: Dict[int, float] = {}
    children: Dict[int, List[int]] = {n.node_id: [] for n in nodes}
    by_id: Dict[int, DAGNode] = {n.node_id: n for n in nodes}

    for n in nodes:
        for p in n.parents:
            children[p].append(n.node_id)

    for n in nodes:
        start = max((eft[p] for p in n.parents), default=0.0)
        est[n.node_id] = start
        eft[n.node_id] = start + n.llm_ms + n.tool_ms

    makespan = max(eft.values()) if eft else 0.0

    # Backward pass: latest finish time (lft) and slack = lft - eft
    lft: Dict[int, float] = {}
    slack: Dict[int, float] = {}
    for n in reversed(nodes):
        if not children[n.node_id]:
            lft[n.node_id] = makespan
        else:
            lft[n.node_id] = min(lft[c] - (by_id[c].llm_ms + by_id[c].tool_ms) for c in children[n.node_id])
        slack[n.node_id] = max(0.0, lft[n.node_id] - eft[n.node_id])

    return makespan, slack


def generate_agentic_dag_stream(
    num_dags: int = 300,
    shift_at: int = 150,
    seed: int = 2026,
) -> List[AgenticDAG]:
    """Generate a non-stationary stream of 6-node dynamic agentic DAGs.

    DAG topology per task (6 nodes):
      0 (Root planner + RAG prefetch, read-only, critical)
      ├── 1 (Critical branch A: code/doc search, read-only)
      │   └── 3 (Critical synthesis + RAG lookup, read-only)
      ├── 2 (Non-critical fast side-check: lightweight lookup, high slack, read-only)
      └── 4 (Critical branch B: schema/API fetch, read-only)
      5 (Final join & write action: parents=(3, 2, 4), is_read_only=False -> MUTATING!)

    Regimes:
    - First half (`dag_id < shift_at`, in-distribution): predictor is well-calibrated;
      high confidence (~0.88-0.96) correlates with ~92% actual speculative hit rate.
    - Second half (`dag_id >= shift_at`, OOD distribution shift): predictor becomes
      overconfident on ambiguous open-ended queries — still outputs raw softmax
      confidence 0.72-0.84, while true hit probability drops to ~0.48 on ambiguous
      nodes (while remaining ~0.94 on high-certainty >=0.91 nodes).
    """
    rng = np.random.default_rng(seed)
    dags: List[AgenticDAG] = []

    for d in range(num_dags):
        is_ood = d >= shift_at
        regime = "ood_shift" if is_ood else "in_dist"

        def make_node(
            nid: int,
            parents: Tuple[int, ...],
            llm_ms: float,
            tool_ms: float,
            cost: float,
            read_only: bool,
            easy_template: bool,
        ) -> DAGNode:
            if not is_ood:
                # In-distribution: well-calibrated
                if easy_template:
                    conf = float(rng.uniform(0.88, 0.97))
                    true_p = conf - 0.02
                else:
                    conf = float(rng.uniform(0.55, 0.78))
                    true_p = conf - 0.03
            else:
                # OOD shift: overconfident on ambiguous queries (0.72-0.84 -> true p=0.45)
                # while truly deterministic templates (>=0.92) stay accurate (true p=0.94)
                if easy_template and rng.random() < 0.35:
                    conf = float(rng.uniform(0.92, 0.98))
                    true_p = 0.94
                else:
                    conf = float(rng.uniform(0.72, 0.85))
                    true_p = 0.44
            hit = bool(rng.random() < true_p)
            return DAGNode(
                node_id=nid,
                parents=parents,
                llm_ms=llm_ms,
                tool_ms=tool_ms,
                tool_cost=cost,
                is_read_only=read_only,
                pred_confidence=conf,
                actual_hit=hit,
            )

        n0 = make_node(0, (), float(rng.uniform(140, 200)), float(rng.uniform(160, 240)), 0.010, True, True)
        n1 = make_node(1, (0,), float(rng.uniform(150, 210)), float(rng.uniform(180, 260)), 0.012, True, True)
        # Node 2 is a fast non-critical branch (large slack relative to 1->3 path)
        n2 = make_node(2, (0,), float(rng.uniform(60, 90)), float(rng.uniform(50, 80)), 0.010, True, False)
        n3 = make_node(3, (1,), float(rng.uniform(150, 210)), float(rng.uniform(180, 260)), 0.012, True, True)
        n4 = make_node(4, (0,), float(rng.uniform(130, 180)), float(rng.uniform(150, 210)), 0.010, True, False)
        # Node 5 is a side-effecting write/commit tool (MUST NEVER be speculatively executed)
        n5 = make_node(5, (2, 3, 4), float(rng.uniform(120, 160)), float(rng.uniform(100, 140)), 0.015, False, True)

        dags.append(AgenticDAG(dag_id=d, regime=regime, nodes=(n0, n1, n2, n3, n4, n5)))

    return dags


def simulate_dag_policy(
    dags: Sequence[AgenticDAG],
    policy: str,
    alpha_target: float = 0.10,
    aci_gamma: float = 0.025,
    rollback_ms: float = 18.0,
    cost_weight_ms_per_dollar: float = 3500.0,
    static_conf_threshold: float = 0.70,
    slack_tolerance_ms: float = 25.0,
    nonspec_mean_ms: float | None = None,
) -> DAGMetrics:
    """Evaluate a speculative prefetching policy over a stream of dynamic agentic DAGs.

    Supported policies:
    - 'NonSpec-Parallel-DAG': Strong baseline (parallel DAG execution, 0 speculation).
    - 'Conformal-DAG-SpecPrefetch': Novel Algorithm 2 (ACI conformal uncertainty gate +
      critical-path slack filter + expected-utility gate + read-only purity guard).
    - 'Always-Speculate-AllBranches': Dead End 1 (eagerly speculates all read-only nodes,
      ignoring uncertainty and critical-path slack).
    - 'Static-Confidence-NoConformal': Dead End 2 (fixed p_hat >= 0.70 threshold without
      conformal adaptation under OOD shift).
    """
    # Online Adaptive Conformal Inference (ACI) nonconformity threshold q_t
    # Nonconformity score s_v = 1 - pred_confidence. Launch only if s_v <= q_t.
    # Start calibrated at q_0 = 0.14 (corresponds to p_hat >= 0.86 in-distribution).
    q_t = 0.14

    makespans: List[float] = []
    total_spec_launches = 0
    spec_hits = 0
    spec_misses = 0
    ood_launches = 0
    ood_misses = 0
    wasted_cost = 0.0
    total_cost = 0.0
    side_effect_violations = 0
    non_critical_wasted = 0

    for dag in dags:
        _, slack_map = compute_dag_critical_slack(dag.nodes)
        eft: Dict[int, float] = {}

        for n in dag.nodes:
            start = max((eft[p] for p in n.parents), default=0.0)
            score = 1.0 - n.pred_confidence
            is_near_critical = slack_map[n.node_id] <= slack_tolerance_ms

            launch_spec = False
            if policy == "NonSpec-Parallel-DAG":
                launch_spec = False
            elif policy == "Always-Speculate-AllBranches":
                # Dead End 1: speculates every read-only node (ignores uncertainty & slack)
                launch_spec = n.is_read_only
            elif policy == "Static-Confidence-NoConformal":
                # Dead End 2: static uncalibrated threshold, ignores OOD calibration drift
                launch_spec = n.is_read_only and (n.pred_confidence >= static_conf_threshold) and is_near_critical
            elif policy == "Conformal-DAG-SpecPrefetch":
                # Novel Algorithm 2:
                # 1. Strict read-only purity guard
                # 2. Critical-path slack filter (never waste speculation on high-slack branches)
                # 3. Online ACI conformal uncertainty gate (score <= q_t)
                # 4. Positive expected net utility gate
                if n.is_read_only and is_near_critical and (score <= q_t):
                    overlap_gain = min(n.llm_ms, n.tool_ms)
                    # Conservative hit prob lower-bounded by (1 - q_t)
                    p_cons = max(0.0, min(1.0, 1.0 - max(score, alpha_target)))
                    expected_gain = p_cons * overlap_gain
                    expected_loss = (1.0 - p_cons) * (rollback_ms + cost_weight_ms_per_dollar * n.tool_cost)
                    launch_spec = expected_gain > expected_loss
            else:
                raise ValueError(f"Unknown policy: {policy}")

            if launch_spec:
                if not n.is_read_only:
                    side_effect_violations += 1
                total_spec_launches += 1
                if dag.regime == "ood_shift":
                    ood_launches += 1
                if not is_near_critical:
                    non_critical_wasted += 1

                if n.actual_hit:
                    spec_hits += 1
                    # Speculative hit: overlap tool/RAG latency with LLM decode!
                    node_ms = max(n.llm_ms, n.tool_ms)
                    total_cost += n.tool_cost
                    err_t = 0.0
                else:
                    spec_misses += 1
                    if dag.regime == "ood_shift":
                        ood_misses += 1
                    # Speculative miss: rollback KV branch + re-execute actual tool call
                    node_ms = n.llm_ms + rollback_ms + n.tool_ms
                    wasted_cost += n.tool_cost
                    total_cost += 2.0 * n.tool_cost
                    err_t = 1.0

                # Online ACI update (Gibbs & Candes): q_{t+1} = clip(q_t + gamma*(alpha - err_t))
                if policy == "Conformal-DAG-SpecPrefetch":
                    q_t = float(np.clip(q_t + aci_gamma * (alpha_target - err_t), 0.02, 0.35))
            else:
                # Non-speculative execution
                node_ms = n.llm_ms + n.tool_ms
                total_cost += n.tool_cost

            eft[n.node_id] = start + node_ms

        makespans.append(max(eft.values()))

    ms_arr = np.asarray(makespans, dtype=np.float64)
    mean_ms = float(np.mean(ms_arr))
    speedup = (nonspec_mean_ms / mean_ms) if nonspec_mean_ms is not None else 1.0
    emp_miss = float(spec_misses) / float(max(total_spec_launches, 1))
    ood_miss = float(ood_misses) / float(max(ood_launches, 1))
    waste_pct = 100.0 * wasted_cost / max(total_cost, 1e-9)

    return DAGMetrics(
        policy=policy,
        mean_makespan_ms=mean_ms,
        p95_makespan_ms=float(np.percentile(ms_arr, 95)),
        p99_makespan_ms=float(np.percentile(ms_arr, 99)),
        speedup_vs_nonspec=speedup,
        total_spec_launches=total_spec_launches,
        spec_hits=spec_hits,
        spec_misses=spec_misses,
        empirical_miss_rate=emp_miss,
        ood_miss_rate=ood_miss,
        wasted_tool_cost=wasted_cost,
        total_tool_cost=total_cost,
        waste_cost_pct=waste_pct,
        side_effect_violations=side_effect_violations,
        non_critical_wasted_launches=non_critical_wasted,
    )
