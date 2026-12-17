"""
MoE Routing, Load-Balancing, Node-Limited Routing & EPLB Simulator.

Simulates fine-grained Mixture-of-Experts (E in {64, 256}, top-k in {2, 6, 8})
under Uniform, Zipfian-skewed, and Domain-Shifted token streams, comparing:
  (a) Naive top-k with hard capacity factor C in {1.0, 1.25, 1.5, 2.0}
  (b) Auxiliary-loss load balancing (Switch/GShard) with gradient-interference tracking
  (c) Auxiliary-loss-free dynamic bias routing (DeepSeek-V3 style) + gamma oscillation sweep
  (d) Node-limited routing (M_nodes cap on inter-node RDMA fan-out)
  (e) Redundant Hot-Expert Replication (EPLB) for serving with exact output parity
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class MoEConfig:
    num_experts: int = 256
    top_k: int = 8
    ep_size: int = 32
    gpus_per_node: int = 8
    d_model: int = 7168
    batch_tokens: int = 4096
    num_domains: int = 16

    @property
    def num_nodes(self) -> int:
        assert self.ep_size % self.gpus_per_node == 0 or self.ep_size < self.gpus_per_node
        return max(1, (self.ep_size + self.gpus_per_node - 1) // self.gpus_per_node)

    @property
    def experts_per_gpu(self) -> int:
        assert self.num_experts % self.ep_size == 0
        return self.num_experts // self.ep_size

    @property
    def experts_per_node(self) -> int:
        assert self.num_experts % self.num_nodes == 0
        return self.num_experts // self.num_nodes


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def topk_indices_and_values(scores: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Exact deterministic top-k along axis=-1, sorted descending per row."""
    part = np.argpartition(-scores, kth=k - 1, axis=-1)[:, :k]
    part_vals = np.take_along_axis(scores, part, axis=-1)
    order = np.argsort(-part_vals, axis=-1, kind="stable")
    idx = np.take_along_axis(part, order, axis=-1)
    vals = np.take_along_axis(part_vals, order, axis=-1)
    return idx, vals


def generate_stream_logits(
    cfg: MoEConfig,
    rng: np.random.Generator,
    mode: str = "zipf",
    zipf_alpha: float = 1.0,
    domain_shift_hot_frac: float = 0.125,
    domain_shift_boost: float = 2.4,
    fixed_perm: Optional[np.ndarray] = None,
    cross_node_domains: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic router logits [T, E], true semantic affinities [T, E],
    and token domain IDs [T].

    - `uniform`: balanced expert popularity
    - `zipf`: stationary heavy-tailed Zipfian popularity bias + per-token semantic affinity
    - `domain_shift`: sudden burst onto a hot subset of experts (e.g., code/math shift)
    """
    T, E = cfg.batch_tokens, cfg.num_experts
    D = cfg.num_domains
    experts_per_domain = E // D

    if mode == "uniform":
        domains = rng.integers(0, D, size=T)
        pop_bias = np.zeros(E, dtype=np.float64)
    elif mode == "zipf":
        ranks = np.arange(1, D + 1, dtype=np.float64)
        dom_probs = 1.0 / (ranks ** zipf_alpha)
        dom_probs /= dom_probs.sum()
        domains = rng.choice(D, size=T, p=dom_probs)

        e_ranks = np.arange(1, E + 1, dtype=np.float64)
        if fixed_perm is None:
            # Deterministic stationary permutation so hot experts stay consistent across steps
            perm_rng = np.random.default_rng(12345 + E)
            perm = perm_rng.permutation(E)
        else:
            perm = fixed_perm
        inv_ranks = np.empty(E, dtype=np.float64)
        inv_ranks[perm] = e_ranks
        pop_bias = -0.30 * zipf_alpha * np.log(inv_ranks)
        pop_bias -= np.mean(pop_bias)
    elif mode == "domain_shift":
        # Abrupt shift: 65% of tokens hit the last `hot_d` domains (disjoint from Zipf's top domains!)
        hot_d = max(1, int(round(D * domain_shift_hot_frac)))
        dom_probs = np.full(D, 0.35 / max(1, D - hot_d), dtype=np.float64)
        dom_probs[-hot_d:] = 0.65 / hot_d
        dom_probs /= dom_probs.sum()
        domains = rng.choice(D, size=T, p=dom_probs)
        pop_bias = np.zeros(E, dtype=np.float64)
        hot_e = max(1, int(round(E * domain_shift_hot_frac)))
        pop_bias[-hot_e:] = domain_shift_boost * 0.4
    else:
        raise ValueError(f"Unknown stream mode: {mode}")

    # Semantic affinity: each token prefers experts in its domain + per-token noise
    noise = rng.normal(0.0, 0.85, size=(T, E))
    semantic = noise.copy()
    if cross_node_domains:
        # Strided domain experts across nodes (realistic when semantic experts aren't pre-clustered on 1 node)
        for d in range(D):
            mask = domains == d
            if np.any(mask):
                e_idx = np.arange(d, E, D)
                semantic[np.ix_(mask, e_idx)] += 1.9
    else:
        for d in range(D):
            mask = domains == d
            if np.any(mask):
                e_start = d * experts_per_domain
                e_end = (d + 1) * experts_per_domain
                semantic[mask, e_start:e_end] += 2.0

    logits = semantic + pop_bias[None, :]
    return logits, semantic, domains


def compute_load_stats(
    expert_loads: np.ndarray,
    ep_size: int,
) -> Dict[str, float]:
    """Compute expert-level and GPU-rank-level load imbalance metrics."""
    E = expert_loads.shape[0]
    total = float(np.sum(expert_loads))
    mean_e = total / E if E > 0 else 0.0
    max_e = float(np.max(expert_loads))
    min_e = float(np.min(expert_loads))
    imbalance_e = (max_e / mean_e) if mean_e > 0 else 1.0
    cv_e = (float(np.std(expert_loads)) / mean_e) if mean_e > 0 else 0.0

    epg = E // ep_size
    gpu_loads = expert_loads.reshape(ep_size, epg).sum(axis=1)
    mean_g = float(np.mean(gpu_loads))
    max_g = float(np.max(gpu_loads))
    imbalance_g = (max_g / mean_g) if mean_g > 0 else 1.0

    return {
        "total_assignments": total,
        "mean_expert_load": mean_e,
        "max_expert_load": max_e,
        "min_expert_load": min_e,
        "expert_imbalance": imbalance_e,
        "expert_cv": cv_e,
        "mean_gpu_load": mean_g,
        "max_gpu_load": max_g,
        "gpu_imbalance": imbalance_g,
    }


def simulate_capacity_factor_routing(
    logits: np.ndarray,
    top_k: int,
    capacity_factor: float,
    ep_size: int,
) -> Dict[str, float]:
    """
    (a) Naive top-k routing with hard capacity factor C.
    Tokens exceeding an expert's capacity K_cap = ceil(C * T * k / E) are dropped.
    """
    T, E = logits.shape
    probs = softmax(logits, axis=-1)
    topk_idx, topk_p = topk_indices_and_values(probs, top_k)
    topk_g = topk_p / np.sum(topk_p, axis=-1, keepdims=True)

    cap = int(np.ceil(capacity_factor * (T * top_k) / E))

    flat_e = topk_idx.reshape(-1)
    flat_g = topk_g.reshape(-1)
    total_slots = T * top_k

    raw_loads = np.bincount(flat_e, minlength=E).astype(np.int64)
    routed_loads = np.minimum(raw_loads, cap)

    order = np.argsort(flat_e, kind="stable")
    sorted_e = flat_e[order]
    sorted_g = flat_g[order]
    starts = np.searchsorted(sorted_e, np.arange(E))
    pos_in_e = np.arange(total_slots) - starts[sorted_e]
    kept_mask = pos_in_e < cap

    kept_count = int(np.sum(kept_mask))
    dropped_count = int(total_slots - kept_count)
    assert kept_count == int(np.sum(routed_loads))
    assert kept_count + dropped_count == total_slots

    total_gate_mass = float(np.sum(sorted_g))
    dropped_gate_mass = float(np.sum(sorted_g[~kept_mask]))

    orig_kept = np.empty(total_slots, dtype=bool)
    orig_kept[order] = kept_mask
    orig_kept_2d = orig_kept.reshape(T, top_k)
    top1_dropped_rate = float(np.mean(~orig_kept_2d[:, 0]))

    padded_capacity = E * cap
    padding_waste_frac = float(padded_capacity - kept_count) / float(padded_capacity)

    stats_raw = compute_load_stats(raw_loads, ep_size)
    stats_routed = compute_load_stats(routed_loads, ep_size)

    return {
        "capacity_factor": capacity_factor,
        "capacity_per_expert": float(cap),
        "total_slots": float(total_slots),
        "routed_slots": float(kept_count),
        "dropped_slots": float(dropped_count),
        "token_drop_rate": float(dropped_count) / float(total_slots),
        "top1_drop_rate": top1_dropped_rate,
        "dropped_gate_mass_frac": dropped_gate_mass / total_gate_mass,
        "padding_waste_frac": padding_waste_frac,
        "raw_expert_imbalance": stats_raw["expert_imbalance"],
        "routed_expert_imbalance": stats_routed["expert_imbalance"],
        "raw_gpu_imbalance": stats_raw["gpu_imbalance"],
        "routed_gpu_imbalance": stats_routed["gpu_imbalance"],
    }


def simulate_aux_loss_vs_bias_training(
    num_experts: int = 64,
    top_k: int = 6,
    ep_size: int = 16,
    d_in: int = 32,
    num_domains: int = 8,
    batch_tokens: int = 1024,
    steps: int = 150,
    aux_alpha: float = 0.0,
    bias_gamma: float = 0.0,
    lr: float = 2.0,
    zipf_alpha: float = 1.1,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Controlled differentiable MoE router training comparing:
      - (b) Auxiliary-loss balancing (aux_alpha > 0, bias_gamma = 0)
      - (c) Auxiliary-loss-free dynamic bias routing (aux_alpha = 0, bias_gamma > 0)

    Task loss L_task = CE(q*(d_t) || softmax(x W_r)) measures semantic routing quality.
    Aux loss L_aux = alpha_aux * E * sum_e f_e * P_e (Switch/GShard).
    Aux-loss-free updates b_e <- b_e - gamma * sign(L_e - L_bar) with zero gradient interference.
    """
    rng = np.random.default_rng(seed)
    E, D = num_experts, num_domains
    epd = E // D

    proto = rng.normal(0.0, 1.0, size=(D, d_in))
    proto /= np.linalg.norm(proto, axis=1, keepdims=True)

    ranks = np.arange(1, D + 1, dtype=np.float64)
    dom_probs = 1.0 / (ranks ** zipf_alpha)
    dom_probs /= dom_probs.sum()

    W = rng.normal(0.0, 0.25, size=(d_in, E))
    bias = np.zeros(E, dtype=np.float64)

    target_by_dom = np.full((D, E), 0.02 / max(1, E - epd), dtype=np.float64)
    for d in range(D):
        target_by_dom[d, d * epd : (d + 1) * epd] = 0.98 / epd

    imbalances: List[float] = []
    gpu_imbalances: List[float] = []
    task_losses: List[float] = []
    domain_purities: List[float] = []
    grad_cosines: List[float] = []

    for _ in range(steps):
        domains = rng.choice(D, size=batch_tokens, p=dom_probs)
        X = proto[domains] + rng.normal(0.0, 0.30, size=(batch_tokens, d_in))
        logits = X @ W
        probs = softmax(logits, axis=-1)

        sel_scores = logits + bias[None, :] if bias_gamma > 0.0 else logits
        topk_idx, _ = topk_indices_and_values(sel_scores, top_k)

        loads = np.bincount(topk_idx.reshape(-1), minlength=E).astype(np.float64)
        mean_l = (batch_tokens * top_k) / E
        stats = compute_load_stats(loads, ep_size)
        imbalances.append(stats["expert_imbalance"])
        gpu_imbalances.append(stats["gpu_imbalance"])

        routed_doms = topk_idx // epd
        purity = float(np.mean(routed_doms == domains[:, None]))
        domain_purities.append(purity)

        q_star = target_by_dom[domains]
        task_loss = float(-np.mean(np.sum(q_star * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1)))
        task_losses.append(task_loss)

        dlogits_task = (probs - q_star) / batch_tokens
        g_task = X.T @ dlogits_task

        if aux_alpha > 0.0:
            f_e = loads / (batch_tokens * top_k)
            dot_fp = np.sum(probs * f_e[None, :], axis=-1, keepdims=True)
            dlogits_aux = (aux_alpha * E / batch_tokens) * probs * (f_e[None, :] - dot_fp)
            g_aux = X.T @ dlogits_aux
            denom = (np.linalg.norm(g_task) * np.linalg.norm(g_aux)) + 1e-12
            grad_cosines.append(float(np.sum(g_task * g_aux) / denom))
            g_total = g_task + g_aux
        else:
            grad_cosines.append(0.0)
            g_total = g_task

        W -= lr * g_total

        if bias_gamma > 0.0:
            bias -= bias_gamma * np.sign(loads - mean_l)
            bias -= np.mean(bias)

    tail = slice(max(0, steps - 30), steps)
    return {
        "aux_alpha": aux_alpha,
        "bias_gamma": bias_gamma,
        "final_expert_imbalance": float(np.mean(imbalances[tail])),
        "max_tail_expert_imbalance": float(np.max(imbalances[tail])),
        "tail_imbalance_std": float(np.std(imbalances[tail])),
        "final_gpu_imbalance": float(np.mean(gpu_imbalances[tail])),
        "final_task_loss": float(np.mean(task_losses[tail])),
        "final_domain_purity": float(np.mean(domain_purities[tail])),
        "mean_grad_cosine": float(np.mean(grad_cosines[tail])),
        "token_drop_rate": 0.0,
    }


def simulate_bias_oscillation_and_shift(
    cfg: MoEConfig,
    gamma: float,
    steps_pre: int = 80,
    steps_post: int = 80,
    zipf_alpha: float = 1.0,
    seed: int = 7,
) -> Dict[str, float]:
    """
    Simulate DeepSeek-V3 dynamic bias routing across a stationary Zipfian phase
    followed by an abrupt domain shift at step `steps_pre`.
    Quantifies steady-state imbalance, bang-bang oscillation amplitude,
    and recovery steps after domain shift.
    """
    rng = np.random.default_rng(seed)
    E = cfg.num_experts
    bias = np.zeros(E, dtype=np.float64)
    mean_l = (cfg.batch_tokens * cfg.top_k) / E
    fixed_perm = np.random.default_rng(999).permutation(E)

    pre_imbs: List[float] = []
    post_imbs: List[float] = []
    step_load_deltas: List[float] = []
    prev_loads: Optional[np.ndarray] = None

    total_steps = steps_pre + steps_post
    for s in range(total_steps):
        mode = "zipf" if s < steps_pre else "domain_shift"
        logits, _, _ = generate_stream_logits(
            cfg, rng, mode=mode, zipf_alpha=zipf_alpha, fixed_perm=fixed_perm
        )
        sel = logits + bias[None, :]
        topk_idx, _ = topk_indices_and_values(sel, cfg.top_k)
        loads = np.bincount(topk_idx.reshape(-1), minlength=E).astype(np.float64)
        stats = compute_load_stats(loads, cfg.ep_size)

        if prev_loads is not None and steps_pre - 25 <= s < steps_pre:
            step_load_deltas.append(float(np.mean(np.abs(loads - prev_loads)) / mean_l))
        prev_loads = loads

        if s < steps_pre:
            pre_imbs.append(stats["expert_imbalance"])
        else:
            post_imbs.append(stats["expert_imbalance"])

        if gamma > 0.0:
            bias -= gamma * np.sign(loads - mean_l)
            bias -= np.mean(bias)

    recovery_steps = steps_post
    for idx, imb in enumerate(post_imbs):
        if imb <= 1.30:
            recovery_steps = idx + 1
            break

    return {
        "gamma": gamma,
        "pre_steady_imbalance": float(np.mean(pre_imbs[-25:])),
        "pre_steady_std": float(np.std(pre_imbs[-25:])),
        "step_to_step_l1_oscillation": float(np.mean(step_load_deltas)) if step_load_deltas else 0.0,
        "shift_peak_imbalance": float(np.max(post_imbs[:10])),
        "post_steady_imbalance": float(np.mean(post_imbs[-25:])),
        "recovery_steps_to_1_30x": float(recovery_steps),
    }


def simulate_node_limited_routing(
    logits: np.ndarray,
    cfg: MoEConfig,
    m_nodes: Optional[int] = None,
    group_top_m: int = 2,
) -> Dict[str, float]:
    """
    (d) DeepSeek-V3 Node-Limited Routing.
    Each token selects at most `m_nodes` nodes (scored by sum of top-`group_top_m`
    expert affinities per node), then picks top-k experts within those nodes.
    """
    T, E = logits.shape
    N = cfg.num_nodes
    epn = cfg.experts_per_node
    k = cfg.top_k
    probs = softmax(logits, axis=-1)

    ref_idx, ref_p = topk_indices_and_values(probs, k)
    ref_mass = float(np.sum(ref_p))

    if m_nodes is None or m_nodes >= N:
        sel_idx, sel_p = ref_idx, ref_p
        effective_m = N
    else:
        assert m_nodes * epn >= k, "Selected nodes must contain at least top_k experts"
        effective_m = m_nodes
        node_probs = probs.reshape(T, N, epn)
        m_top = min(group_top_m, epn)
        part_n = np.partition(node_probs, epn - m_top, axis=-1)[:, :, -m_top:]
        node_scores = np.sum(part_n, axis=-1)
        top_nodes, _ = topk_indices_and_values(node_scores, m_nodes)

        node_mask = np.zeros((T, N), dtype=bool)
        np.put_along_axis(node_mask, top_nodes, True, axis=1)
        expert_mask = np.repeat(node_mask, epn, axis=1)

        masked_probs = np.where(expert_mask, probs, -1.0)
        sel_idx, sel_p = topk_indices_and_values(masked_probs, k)

    sel_nodes = sel_idx // epn
    sorted_nodes = np.sort(sel_nodes, axis=-1)
    distinct_nodes = 1 + np.sum(sorted_nodes[:, 1:] != sorted_nodes[:, :-1], axis=-1)
    max_distinct_nodes = int(np.max(distinct_nodes))
    mean_distinct_nodes = float(np.mean(distinct_nodes))

    src_nodes = np.arange(T) % N
    has_local = np.any(sel_nodes == src_nodes[:, None], axis=-1)
    remote_nodes_per_tok = distinct_nodes - has_local.astype(np.int64)
    mean_remote_nodes = float(np.mean(remote_nodes_per_tok))

    flat_remote_experts = np.sum(sel_nodes != src_nodes[:, None], axis=-1)
    mean_flat_remote = float(np.mean(flat_remote_experts))

    sel_mass = float(np.sum(sel_p))
    mass_retention = sel_mass / ref_mass if ref_mass > 0 else 1.0

    # Vectorized exact top-k overlap fraction
    overlap = int(np.sum(np.any(sel_idx[:, :, None] == ref_idx[:, None, :], axis=-1)))
    topk_overlap_frac = overlap / float(T * k)

    loads = np.bincount(sel_idx.reshape(-1), minlength=E).astype(np.float64)
    stats = compute_load_stats(loads, cfg.ep_size)

    return {
        "m_nodes": float(effective_m),
        "num_nodes": float(N),
        "max_distinct_nodes": float(max_distinct_nodes),
        "mean_distinct_nodes": mean_distinct_nodes,
        "mean_remote_nodes_dedup": mean_remote_nodes,
        "mean_remote_experts_flat": mean_flat_remote,
        "affinity_mass_retention": mass_retention,
        "topk_overlap_frac": topk_overlap_frac,
        "expert_imbalance": stats["expert_imbalance"],
        "gpu_imbalance": stats["gpu_imbalance"],
    }


def plan_eplb_replicas(
    expert_loads: np.ndarray,
    ep_size: int,
    redundancy_slots: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    (e) EPLB (Expert Parallelism Load Balancer) — Redundant Hot-Expert Replication.

    1. Greedy highest-averages (D'Hondt) replica allocation: argmax_e (L_e / r_e).
    2. Capacity-constrained LPT bin-packing of physical slots onto `ep_size` GPUs.
    """
    E = expert_loads.shape[0]
    total_slots = E + redundancy_slots
    assert total_slots % ep_size == 0, "E + redundancy_slots must be divisible by ep_size"
    slots_per_gpu = total_slots // ep_size

    r = np.ones(E, dtype=np.int64)
    for _ in range(redundancy_slots):
        per_rep_load = expert_loads / r
        hot_e = int(np.argmax(per_rep_load))
        r[hot_e] += 1

    slot_load = np.repeat(expert_loads / r, r)
    order = np.argsort(-slot_load, kind="stable")
    gpu_loads = np.zeros(ep_size, dtype=np.float64)
    gpu_counts = np.zeros(ep_size, dtype=np.int64)
    slot_to_gpu = np.empty(total_slots, dtype=np.int64)

    for s_idx in order:
        avail = np.where(gpu_counts < slots_per_gpu)[0]
        best_g = avail[int(np.argmin(gpu_loads[avail]))]
        slot_to_gpu[s_idx] = best_g
        gpu_loads[best_g] += slot_load[s_idx]
        gpu_counts[best_g] += 1

    base_stats = compute_load_stats(expert_loads, ep_size)
    mean_g = float(np.mean(gpu_loads))
    max_g = float(np.max(gpu_loads))
    eplb_gpu_imb = max_g / mean_g if mean_g > 0 else 1.0
    max_slot_imb = float(np.max(slot_load) / (np.sum(expert_loads) / total_slots))

    metrics = {
        "redundancy_slots": float(redundancy_slots),
        "hbm_weight_overhead_pct": 100.0 * float(redundancy_slots) / float(E),
        "baseline_gpu_imbalance": base_stats["gpu_imbalance"],
        "eplb_gpu_imbalance": eplb_gpu_imb,
        "imbalance_reduction_ratio": base_stats["gpu_imbalance"] / eplb_gpu_imb,
        "max_replicas_for_hottest": float(np.max(r)),
        "max_slot_imbalance": max_slot_imb,
    }
    return r, slot_to_gpu, metrics


def verify_eplb_exact_output_parity(
    num_experts: int = 32,
    top_k: int = 4,
    ep_size: int = 8,
    redundancy_slots: int = 8,
    d_model: int = 16,
    batch_tokens: int = 256,
    seed: int = 123,
) -> float:
    """
    Verify mathematically exact forward-pass output parity (0.0 max abs diff) between
    un-replicated MoE and EPLB-replicated MoE with round-robin dispatch across replicas.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(batch_tokens, d_model))
    W_experts = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(num_experts, d_model, d_model))

    logits = rng.normal(0.0, 1.0, size=(batch_tokens, num_experts))
    logits[:, :4] += 2.0
    probs = softmax(logits, axis=-1)
    topk_idx, topk_p = topk_indices_and_values(probs, top_k)
    topk_g = topk_p / np.sum(topk_p, axis=-1, keepdims=True)

    y_ref = np.zeros((batch_tokens, d_model), dtype=np.float64)
    for t in range(batch_tokens):
        for j in range(top_k):
            e = int(topk_idx[t, j])
            y_ref[t] += topk_g[t, j] * (X[t] @ W_experts[e])

    loads = np.bincount(topk_idx.reshape(-1), minlength=num_experts).astype(np.float64)
    r, _, _ = plan_eplb_replicas(loads, ep_size, redundancy_slots)

    slot_expert = np.repeat(np.arange(num_experts, dtype=np.int64), r)
    W_slots = W_experts[slot_expert]
    expert_to_slots = [np.where(slot_expert == e)[0] for e in range(num_experts)]
    rr_counter = np.zeros(num_experts, dtype=np.int64)

    y_eplb = np.zeros((batch_tokens, d_model), dtype=np.float64)
    for t in range(batch_tokens):
        for j in range(top_k):
            e = int(topk_idx[t, j])
            slots = expert_to_slots[e]
            phys_slot = int(slots[rr_counter[e] % len(slots)])
            rr_counter[e] += 1
            y_eplb[t] += topk_g[t, j] * (X[t] @ W_slots[phys_slot])

    return float(np.max(np.abs(y_ref - y_eplb)))
