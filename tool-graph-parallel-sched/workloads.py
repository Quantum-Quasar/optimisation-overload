"""Deterministic workloads, latency distributions, and agentic tool-graph DAG builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import numpy as np


@dataclass(frozen=True)
class LatencyModel:
    """Parametric latency distribution for an LLM think step or tool invocation.

    Supported kinds:
      - 'deterministic': fixed duration `mean_ms`.
      - 'lognormal': LogNormal with target mean `mean_ms` and log-std `sigma`.
      - 'pareto': Shifted Lomax / Pareto heavy tail with shape `alpha > 1`,
        shift `min_ms`, and scale chosen so E[T] = mean_ms (if mean_ms > min_ms).
      - 'correlated_burst': Base lognormal latency multiplied by `burst_mult`
        during correlated rate-limit burst episodes (driven by burst_state).
    """

    kind: str
    mean_ms: float
    sigma: float = 0.5
    alpha: float = 2.0
    min_ms: float = 20.0
    burst_mult: float = 5.0

    def sample(self, rng: np.random.Generator, in_burst: bool = False) -> float:
        if self.kind == "deterministic":
            return float(self.mean_ms)
        if self.kind == "lognormal":
            mu = math.log(max(self.mean_ms, 1e-6)) - 0.5 * (self.sigma ** 2)
            return float(rng.lognormal(mean=mu, sigma=self.sigma))
        if self.kind == "pareto":
            if self.alpha <= 1.0:
                raise ValueError("Pareto alpha must be > 1.0 for finite mean.")
            # Lomax: X = scale * ((1 - U)^(-1/alpha) - 1), E[X] = scale / (alpha - 1)
            excess_mean = max(self.mean_ms - self.min_ms, 1.0)
            scale = excess_mean * (self.alpha - 1.0)
            u = rng.uniform(1e-12, 1.0 - 1e-12)
            return float(self.min_ms + scale * ((1.0 - u) ** (-1.0 / self.alpha) - 1.0))
        if self.kind == "correlated_burst":
            mu = math.log(max(self.mean_ms, 1e-6)) - 0.5 * (self.sigma ** 2)
            base = float(rng.lognormal(mean=mu, sigma=self.sigma))
            return base * self.burst_mult if in_burst else base
        raise ValueError(f"Unknown latency model kind: {self.kind}")

    def survival(self, t_ms: float) -> float:
        """Exact survival function P(T > t_ms) for analytical tail bounds."""
        if t_ms <= 0.0:
            return 1.0
        if self.kind == "deterministic":
            return 1.0 if t_ms < self.mean_ms else 0.0
        if self.kind == "lognormal":
            mu = math.log(max(self.mean_ms, 1e-6)) - 0.5 * (self.sigma ** 2)
            z = (math.log(t_ms) - mu) / (self.sigma * math.sqrt(2.0))
            return 0.5 * math.erfc(z)
        if self.kind == "pareto":
            if t_ms <= self.min_ms:
                return 1.0
            excess_mean = max(self.mean_ms - self.min_ms, 1.0)
            scale = excess_mean * (self.alpha - 1.0)
            return (1.0 + (t_ms - self.min_ms) / scale) ** (-self.alpha)
        raise ValueError(f"Closed-form survival not defined for kind: {self.kind}")

    def quantile(self, q: float) -> float:
        """Exact quantile F^{-1}(q) for q in (0, 1)."""
        if not (0.0 < q < 1.0):
            raise ValueError("Quantile q must be in (0, 1).")
        if self.kind == "deterministic":
            return float(self.mean_ms)
        if self.kind == "pareto":
            excess_mean = max(self.mean_ms - self.min_ms, 1.0)
            scale = excess_mean * (self.alpha - 1.0)
            return float(self.min_ms + scale * ((1.0 - q) ** (-1.0 / self.alpha) - 1.0))
        if self.kind == "lognormal":
            # Binary search on exact survival function for deterministic precision
            lo, hi = 1e-6, self.mean_ms * 100.0
            while 1.0 - self.survival(hi) < q:
                hi *= 2.0
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if 1.0 - self.survival(mid) < q:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)
        raise ValueError(f"Quantile not defined for kind: {self.kind}")


@dataclass
class ToolNode:
    """A node in an agentic execution DAG (either 'llm' think or 'tool' call)."""

    node_id: str
    kind: str  # 'llm' or 'tool'
    latency: LatencyModel
    deps: Tuple[str, ...] = ()
    api_cost: float = 0.01
    # Optional speculative metadata for conditional branches
    branch_group: Optional[str] = None
    branch_prob: float = 1.0
    cancellable: bool = False


@dataclass
class AgentDAG:
    """Directed acyclic graph representing an agentic workflow."""

    name: str
    topology: str
    nodes: Dict[str, ToolNode] = field(default_factory=dict)

    def topological_order(self) -> List[str]:
        indeg = {nid: len(n.deps) for nid, n in self.nodes.items()}
        children: Dict[str, List[str]] = {nid: [] for nid in self.nodes}
        for nid, n in self.nodes.items():
            for d in n.deps:
                children[d].append(nid)
        ready = sorted([nid for nid, deg in indeg.items() if deg == 0])
        order: List[str] = []
        while ready:
            curr = ready.pop(0)
            order.append(curr)
            for ch in sorted(children[curr]):
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    ready.append(ch)
                    ready.sort()
        if len(order) != len(self.nodes):
            raise ValueError(f"Cycle detected in DAG {self.name}")
        return order

    def children_map(self) -> Dict[str, List[str]]:
        ch: Dict[str, List[str]] = {nid: [] for nid in self.nodes}
        for nid, n in self.nodes.items():
            for d in n.deps:
                ch[d].append(nid)
        return ch

    def upward_ranks(self, durations: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """HEFT / critical-path upward rank: rank(u) = w(u) + max_{v in succ(u)} rank(v)."""
        order = self.topological_order()
        children = self.children_map()
        ranks: Dict[str, float] = {}
        for nid in reversed(order):
            w = durations[nid] if durations is not None else self.nodes[nid].latency.mean_ms
            if not children[nid]:
                ranks[nid] = w
            else:
                ranks[nid] = w + max(ranks[c] for c in children[nid])
        return ranks

    def critical_path_length(self, durations: Optional[Dict[str, float]] = None) -> float:
        ranks = self.upward_ranks(durations)
        return max(ranks.values()) if ranks else 0.0

    def total_work(self, durations: Optional[Dict[str, float]] = None) -> float:
        if durations is not None:
            return sum(durations.values())
        return sum(n.latency.mean_ms for n in self.nodes.values())


def build_chain_dag(
    steps: int = 5,
    llm_ms: float = 250.0,
    tool_ms: float = 180.0,
    tool_dist: str = "lognormal",
) -> AgentDAG:
    """Sequential chain: llm_0 -> tool_0 -> llm_1 -> tool_1 -> ... -> llm_final."""
    nodes: Dict[str, ToolNode] = {}
    prev: Optional[str] = None
    for i in range(steps):
        lid = f"llm_{i}"
        nodes[lid] = ToolNode(
            node_id=lid,
            kind="llm",
            latency=LatencyModel("lognormal", llm_ms, sigma=0.25),
            deps=(prev,) if prev else (),
            api_cost=0.005,
        )
        tid = f"tool_{i}"
        nodes[tid] = ToolNode(
            node_id=tid,
            kind="tool",
            latency=LatencyModel(tool_dist, tool_ms, sigma=0.6, alpha=2.2, min_ms=30.0),
            deps=(lid,),
            api_cost=0.01,
        )
        prev = tid
    nodes["llm_final"] = ToolNode(
        node_id="llm_final",
        kind="llm",
        latency=LatencyModel("lognormal", llm_ms, sigma=0.25),
        deps=(prev,) if prev else (),
        api_cost=0.005,
    )
    return AgentDAG(name=f"chain_{steps}", topology="chain", nodes=nodes)


def build_fanout_mapreduce_dag(
    num_short: int = 6,
    short_ms: float = 100.0,
    long_ms: float = 600.0,
    llm_ms: float = 200.0,
    tool_dist: str = "deterministic",
) -> AgentDAG:
    """Asymmetric fan-out map-reduce DAG:
    llm_plan -> {num_short fast tools + 1 slow straggler tool} -> llm_reduce.
    Ordered intentionally with short tools first to expose naive FIFO blocking.
    """
    nodes: Dict[str, ToolNode] = {}
    nodes["llm_plan"] = ToolNode(
        node_id="llm_plan",
        kind="llm",
        latency=LatencyModel("deterministic" if tool_dist == "deterministic" else "lognormal", llm_ms, sigma=0.2),
        deps=(),
        api_cost=0.005,
    )
    tool_ids: List[str] = []
    for i in range(num_short):
        tid = f"tool_a_short_{i:02d}"
        nodes[tid] = ToolNode(
            node_id=tid,
            kind="tool",
            latency=LatencyModel(tool_dist, short_ms, sigma=0.35, alpha=2.2, min_ms=20.0),
            deps=("llm_plan",),
            api_cost=0.01,
        )
        tool_ids.append(tid)
    # Slow critical-path straggler placed last lexicographically (worst case for FIFO)
    straggler_id = "tool_z_straggler"
    nodes[straggler_id] = ToolNode(
        node_id=straggler_id,
        kind="tool",
        latency=LatencyModel(tool_dist, long_ms, sigma=0.45, alpha=2.0, min_ms=100.0),
        deps=("llm_plan",),
        api_cost=0.02,
    )
    tool_ids.append(straggler_id)
    nodes["llm_reduce"] = ToolNode(
        node_id="llm_reduce",
        kind="llm",
        latency=LatencyModel("deterministic" if tool_dist == "deterministic" else "lognormal", llm_ms, sigma=0.2),
        deps=tuple(tool_ids),
        api_cost=0.005,
    )
    return AgentDAG(name="fanout_asymmetric_mapreduce", topology="fan_out_map_reduce", nodes=nodes)


def build_diamond_dag(
    llm_ms: float = 200.0,
    tool_dist: str = "pareto",
) -> AgentDAG:
    """Multi-branch asymmetric diamond dependency DAG:
    llm_plan ->
      branch A (short: tool_a1 120ms)
      branch B (medium: tool_b1 180ms -> tool_b2 180ms)
      branch C (heavy: tool_c1 350ms -> tool_c2 350ms)
    -> llm_join -> tool_verify (150ms) -> llm_final.
    """
    llm_kind = "deterministic" if tool_dist == "deterministic" else "lognormal"
    nodes: Dict[str, ToolNode] = {
        "llm_plan": ToolNode("llm_plan", "llm", LatencyModel(llm_kind, llm_ms, sigma=0.2), (), 0.005),
        "tool_a1": ToolNode("tool_a1", "tool", LatencyModel(tool_dist, 120.0, sigma=0.4, alpha=2.3, min_ms=30.0), ("llm_plan",), 0.01),
        "tool_b1": ToolNode("tool_b1", "tool", LatencyModel(tool_dist, 180.0, sigma=0.4, alpha=2.3, min_ms=40.0), ("llm_plan",), 0.01),
        "tool_b2": ToolNode("tool_b2", "tool", LatencyModel(tool_dist, 180.0, sigma=0.4, alpha=2.3, min_ms=40.0), ("tool_b1",), 0.01),
        "tool_c1": ToolNode("tool_c1", "tool", LatencyModel(tool_dist, 350.0, sigma=0.5, alpha=2.1, min_ms=80.0), ("llm_plan",), 0.015),
        "tool_c2": ToolNode("tool_c2", "tool", LatencyModel(tool_dist, 350.0, sigma=0.5, alpha=2.1, min_ms=80.0), ("tool_c1",), 0.015),
        "llm_join": ToolNode("llm_join", "llm", LatencyModel(llm_kind, llm_ms, sigma=0.2), ("tool_a1", "tool_b2", "tool_c2"), 0.005),
        "tool_verify": ToolNode("tool_verify", "tool", LatencyModel(tool_dist, 150.0, sigma=0.4, alpha=2.3, min_ms=30.0), ("llm_join",), 0.01),
        "llm_final": ToolNode("llm_final", "llm", LatencyModel(llm_kind, llm_ms, sigma=0.2), ("tool_verify",), 0.005),
    }
    return AgentDAG(name="diamond_asymmetric", topology="diamond", nodes=nodes)


def build_conditional_branch_dag(
    llm_ms: float = 400.0,
    tool_ms: float = 350.0,
    branch_confidence: float = 0.80,
    tool_cost: float = 0.02,
    tool_dist: str = "deterministic",
) -> AgentDAG:
    """Conditional branching DAG where llm_router decides between tool_primary (prob p)
    and tool_alt (prob 1-p), followed by llm_synth.
    """
    llm_kind = "deterministic" if tool_dist == "deterministic" else "lognormal"
    nodes: Dict[str, ToolNode] = {
        "llm_router": ToolNode("llm_router", "llm", LatencyModel(llm_kind, llm_ms, sigma=0.2), (), 0.005),
        "tool_primary": ToolNode(
            "tool_primary",
            "tool",
            LatencyModel(tool_dist, tool_ms, sigma=0.4, alpha=2.2, min_ms=50.0),
            ("llm_router",),
            api_cost=tool_cost,
            branch_group="route_1",
            branch_prob=branch_confidence,
        ),
        "tool_alt": ToolNode(
            "tool_alt",
            "tool",
            LatencyModel(tool_dist, tool_ms, sigma=0.4, alpha=2.2, min_ms=50.0),
            ("llm_router",),
            api_cost=tool_cost,
            branch_group="route_1",
            branch_prob=1.0 - branch_confidence,
        ),
        "llm_synth": ToolNode(
            "llm_synth",
            "llm",
            LatencyModel(llm_kind, llm_ms * 0.5, sigma=0.2),
            ("tool_primary", "tool_alt"),  # logical OR handled by conditional simulator
            api_cost=0.005,
        ),
    }
    return AgentDAG(name="conditional_branch", topology="conditional_branch", nodes=nodes)


def sample_gilbert_elliott_bursts(
    n_steps: int,
    p_enter_burst: float = 0.05,
    p_exit_burst: float = 0.25,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a two-state Markov correlated burst indicator array of length n_steps."""
    if rng is None:
        rng = np.random.default_rng(0)
    states = np.zeros(n_steps, dtype=bool)
    in_burst = False
    for i in range(n_steps):
        if in_burst:
            if rng.random() < p_exit_burst:
                in_burst = False
        else:
            if rng.random() < p_enter_burst:
                in_burst = True
        states[i] = in_burst
    return states
