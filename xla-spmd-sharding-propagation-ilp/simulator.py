"""XLA GSPMD sharding propagation & resharding communication cost minimization."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple

@dataclass(frozen=True)
class MeshSpec:
    num_devices: int = 8
    nvlink_bw_gbps: float = 900.0
    alpha_us: float = 4.0

@dataclass(frozen=True)
class HloNode:
    name: str
    op_type: str  # "matmul", "layernorm", "gelu", "softmax"
    tensor_mb: float
    flops_gf: float

@dataclass(frozen=True)
class ShardingResult:
    method: str
    total_comm_mb: float
    reshard_events: int
    total_latency_us: float
    peak_mem_mb: float
    speedup_vs_replicated: float

SHARDINGS = ("R", "S0", "S1")  # Replicated, Row-sharded, Col-sharded

def build_transformer_block(batch: int = 16, seq: int = 2048, hidden: int = 4096) -> List[HloNode]:
    act_mb = (batch * seq * hidden * 2) / (1024 * 1024)
    mlp_mb = act_mb * 4.0
    return [
        HloNode("ln1", "layernorm", act_mb, 0.2),
        HloNode("qkv_proj", "matmul", act_mb * 3.0, 24.0),
        HloNode("attn_softmax", "softmax", act_mb, 2.0),
        HloNode("out_proj", "matmul", act_mb, 8.0),
        HloNode("ln2", "layernorm", act_mb, 0.2),
        HloNode("mlp_up", "matmul", mlp_mb, 32.0),
        HloNode("gelu", "gelu", mlp_mb, 0.4),
        HloNode("mlp_down", "matmul", act_mb, 32.0),
    ]

def reshard_cost_mb(src: str, dst: str, tensor_mb: float, p: int) -> float:
    if src == dst:
        return 0.0
    if src == "R" and dst in ("S0", "S1"):
        return 0.0  # local slice
    if src in ("S0", "S1") and dst == "R":
        return tensor_mb * (p - 1) / p  # AllGather
    return tensor_mb * (p - 1) / p  # AllToAll between S0 and S1

def op_internal_comm_mb(node: HloNode, sharding: str, p: int) -> float:
    if node.op_type == "matmul":
        if sharding == "S0":
            return node.tensor_mb * (p - 1) / p  # contracting dim split -> AllReduce
        if sharding == "S1":
            return 0.0  # output-sharded -> zero internal comm
        return 0.0
    if node.op_type == "layernorm" and sharding == "S1":
        return (node.tensor_mb / 64.0) * (p - 1) / p  # tiny stats reduction
    return 0.0

def evaluate_plan(nodes: List[HloNode], plan: List[str], mesh: MeshSpec, method: str, baseline_lat: float) -> ShardingResult:
    p = mesh.num_devices
    total_comm = 0.0
    reshards = 0
    peak_mem = 0.0
    for i, (node, sh) in enumerate(zip(nodes, plan)):
        mem = node.tensor_mb if sh == "R" else node.tensor_mb / p
        peak_mem = max(peak_mem, mem)
        total_comm += op_internal_comm_mb(node, sh, p)
        if i > 0:
            rc = reshard_cost_mb(plan[i - 1], sh, nodes[i - 1].tensor_mb, p)
            if rc > 0:
                reshards += 1
                total_comm += rc
    # Convert GB/s -> MB/us: 1 GB/s = 0.001 MB/us * 1024 ~ 1.0 MB/ms = 0.001 MB/us
    comm_us = (total_comm / (mesh.nvlink_bw_gbps * 1e-3)) + reshards * mesh.alpha_us
    compute_us = sum(n.flops_gf * (1.0 if s == "R" else 1.0 / p) for n, s in zip(nodes, plan)) * 10.0
    total_lat = comm_us + compute_us
    speedup = baseline_lat / total_lat if baseline_lat > 0 else 1.0
    return ShardingResult(method, total_comm, reshards, total_lat, peak_mem, speedup)

def run_replicated_baseline(nodes: List[HloNode], mesh: MeshSpec) -> ShardingResult:
    plan = ["R"] * len(nodes)
    r = evaluate_plan(nodes, plan, mesh, "DeadEnd-D1-Fully-Replicated", 0.0)
    return ShardingResult(r.method, r.total_comm_mb, r.reshard_events, r.total_latency_us, r.peak_mem_mb, 1.0)

def run_greedy_local_sharding(nodes: List[HloNode], mesh: MeshSpec, base_lat: float) -> ShardingResult:
    # DeadEnd D2: picks locally cheapest sharding per op ignoring inter-op resharding
    plan = []
    for n in nodes:
        if n.op_type == "matmul":
            plan.append("S0" if "down" in n.name or "out" in n.name else "S1")
        elif n.op_type == "layernorm":
            plan.append("R")
        else:
            plan.append("S1")
    return evaluate_plan(nodes, plan, mesh, "DeadEnd-D2-Greedy-Per-Op", base_lat)

def run_dp_ilp_sharding(nodes: List[HloNode], mesh: MeshSpec, base_lat: float) -> ShardingResult:
    # Algorithm A1: Exact Dynamic Programming / ILP chain solver over sharding states
    p = mesh.num_devices
    n = len(nodes)
    dp: List[Dict[str, Tuple[float, str]]] = [{} for _ in range(n)]
    for sh in SHARDINGS:
        c = op_internal_comm_mb(nodes[0], sh, p) / (mesh.nvlink_bw_gbps * 1e-3) + nodes[0].flops_gf * (1.0 if sh == "R" else 1.0 / p) * 10.0
        dp[0][sh] = (c, "")
    for i in range(1, n):
        for sh in SHARDINGS:
            best_cost = float("inf")
            best_prev = "S1"
            ic = op_internal_comm_mb(nodes[i], sh, p)
            comp = nodes[i].flops_gf * (1.0 if sh == "R" else 1.0 / p) * 10.0
            for prev in SHARDINGS:
                rc = reshard_cost_mb(prev, sh, nodes[i - 1].tensor_mb, p)
                lat = (ic + rc) / (mesh.nvlink_bw_gbps * 1e-3) + (mesh.alpha_us if rc > 0 else 0.0) + comp
                tot = dp[i - 1][prev][0] + lat
                if tot < best_cost:
                    best_cost = tot
                    best_prev = prev
            dp[i][sh] = (best_cost, best_prev)
    last_sh = min(SHARDINGS, key=lambda s: dp[n - 1][s][0])
    plan = [last_sh]
    cur = last_sh
    for i in range(n - 1, 0, -1):
        cur = dp[i][cur][1]
        plan.append(cur)
    plan.reverse()
    return evaluate_plan(nodes, plan, mesh, "Algo-A1-Exact-ILP-DP-Sharding", base_lat)

def run_budgeted_memory_ilp(nodes: List[HloNode], mesh: MeshSpec, base_lat: float, mem_cap_mb: float = 200.0) -> ShardingResult:
    # Algorithm A2: Memory-constrained ILP/DP eliminating replicated states exceeding HBM cap
    p = mesh.num_devices
    n = len(nodes)
    dp: List[Dict[str, Tuple[float, str]]] = [{} for _ in range(n)]
    for i, node in enumerate(nodes):
        feasible = [s for s in SHARDINGS if (node.tensor_mb if s == "R" else node.tensor_mb / p) <= mem_cap_mb]
        if not feasible:
            feasible = ["S1"]
        for sh in feasible:
            ic = op_internal_comm_mb(node, sh, p)
            comp = node.flops_gf * (1.0 if sh == "R" else 1.0 / p) * 10.0
            if i == 0:
                dp[0][sh] = (ic / (mesh.nvlink_bw_gbps * 1e-3) + comp, "")
            else:
                best_cost, best_prev = float("inf"), ""
                for prev, (pcost, _) in dp[i - 1].items():
                    rc = reshard_cost_mb(prev, sh, nodes[i - 1].tensor_mb, p)
                    lat = (ic + rc) / (mesh.nvlink_bw_gbps * 1e-3) + (mesh.alpha_us if rc > 0 else 0.0) + comp
                    if pcost + lat < best_cost:
                        best_cost = pcost + lat
                        best_prev = prev
                dp[i][sh] = (best_cost, best_prev)
    last_sh = min(dp[n - 1], key=lambda s: dp[n - 1][s][0])
    plan = [last_sh]
    cur = last_sh
    for i in range(n - 1, 0, -1):
        cur = dp[i][cur][1]
        plan.append(cur)
    plan.reverse()
    return evaluate_plan(nodes, plan, mesh, "Algo-A2-Memory-Capped-ILP", base_lat)

def run_all() -> List[ShardingResult]:
    mesh = MeshSpec()
    nodes = build_transformer_block()
    d1 = run_replicated_baseline(nodes, mesh)
    d2 = run_greedy_local_sharding(nodes, mesh, d1.total_latency_us)
    a1 = run_dp_ilp_sharding(nodes, mesh, d1.total_latency_us)
    a2 = run_budgeted_memory_ilp(nodes, mesh, d1.total_latency_us)
    return [d1, d2, a1, a2]
