"""MoE inference-time expert pruning, merging, and routing compaction algorithms.

Implements:
1. `compress_full_unpruned`      : Exact unpruned MoE baseline.
2. `compress_naive_freq_prune`   : Global activation-frequency pruning (drops lowest-count experts).
3. `compress_naive_avg_merge`    : Unaligned unweighted average merging of redundant/low-freq pairs.
4. `compress_tailsafe_perm_merge`: Novel `TailSafe-PermMerge` (task-stratified activation-frequency
                                   floor + Hungarian permutation-aligned Fisher-weighted merging +
                                   router logit re-normalization).
"""

from __future__ import annotations

from typing import List, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from moe_model import MoELayer, MultiDomainDataset


def _compute_domain_frequencies(
    moe: MoELayer, dataset: MultiDomainDataset
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(global_freq, domain_freq)` where `domain_freq` has shape `(num_domains, E)`."""
    topk_idx, _ = moe.route(dataset.x_cal)
    n_tot = max(1, dataset.x_cal.shape[0] * moe.top_k)
    global_counts = np.bincount(topk_idx.ravel(), minlength=moe.num_experts).astype(np.float64)
    global_freq = global_counts / n_tot

    domains = np.unique(dataset.d_cal)
    domain_freq = np.zeros((int(np.max(domains)) + 1, moe.num_experts), dtype=np.float64)
    for d in domains:
        mask = dataset.d_cal == d
        sub_idx = topk_idx[mask]
        denom = max(1, sub_idx.size)
        domain_freq[int(d)] = (
            np.bincount(sub_idx.ravel(), minlength=moe.num_experts).astype(np.float64) / denom
        )
    return global_freq, domain_freq


def _compute_functional_similarity_matrix(
    moe: MoELayer, x_probe: np.ndarray
) -> np.ndarray:
    """Compute `(E, E)` pairwise functional output cosine similarity on probe tokens."""
    n_e = moe.num_experts
    # Flatten expert outputs over probe tokens into a functional signature vector per expert
    sigs = np.zeros((n_e, x_probe.shape[0] * moe.d_model), dtype=np.float64)
    for e in range(n_e):
        if moe.active_mask[e]:
            out = moe.expert_forward(e, x_probe).ravel()
            norm = np.linalg.norm(out) + 1e-12
            sigs[e] = out / norm
    sim = sigs @ sigs.T
    np.fill_diagonal(sim, -2.0)
    return sim


def _hungarian_neuron_alignment(
    w_up_i: np.ndarray,
    w_down_i: np.ndarray,
    w_up_j: np.ndarray,
    w_down_j: np.ndarray,
) -> np.ndarray:
    """Exact Hungarian linear assignment matching expert j's neurons to expert i's basis."""
    # Joint neuron descriptor: concatenate normalized up-column and down-row
    feat_i = np.hstack([w_up_i.T, w_down_i])  # (d_ff, 2 * d_model)
    feat_j = np.hstack([w_up_j.T, w_down_j])  # (d_ff, 2 * d_model)
    feat_i = feat_i / (np.linalg.norm(feat_i, axis=1, keepdims=True) + 1e-12)
    feat_j = feat_j / (np.linalg.norm(feat_j, axis=1, keepdims=True) + 1e-12)
    sim_mat = feat_i @ feat_j.T
    _, col_ind = linear_sum_assignment(-sim_mat)
    return col_ind


def compress_full_unpruned(
    moe: MoELayer, dataset: MultiDomainDataset, prune_ratio: float
) -> MoELayer:
    """Baseline 1: Full unpruned MoE (ignores prune_ratio)."""
    _ = (dataset, prune_ratio)
    return moe.copy()


def compress_naive_freq_prune(
    moe: MoELayer, dataset: MultiDomainDataset, prune_ratio: float
) -> MoELayer:
    """Baseline 2: Naive global activation-frequency pruning.

    Removes the `R = round(E * prune_ratio)` experts with lowest global routing frequency.
    Because rare-domain specialists have low global frequency, they are pruned first!
    """
    comp = moe.copy()
    r_remove = int(round(comp.num_experts * prune_ratio))
    r_remove = max(0, min(r_remove, comp.num_experts - comp.top_k))
    if r_remove == 0:
        return comp

    global_freq, _ = _compute_domain_frequencies(comp, dataset)
    order = np.argsort(global_freq, kind="stable")
    to_drop = order[:r_remove]
    comp.active_mask[to_drop] = False
    return comp


def compress_naive_avg_merge(
    moe: MoELayer, dataset: MultiDomainDataset, prune_ratio: float
) -> MoELayer:
    """Baseline 3: Naive unweighted average merging without permutation alignment.

    Iteratively merges pairs of experts by simple `(W_i + W_j) / 2` in raw neuron index
    order, causing functional interference and hidden-activation norm collapse.
    """
    comp = moe.copy()
    r_remove = int(round(comp.num_experts * prune_ratio))
    r_remove = max(0, min(r_remove, comp.num_experts - comp.top_k))
    if r_remove == 0:
        return comp

    # Use a compact probe slice for functional pairing
    x_probe = dataset.x_cal[:64]
    sim = _compute_functional_similarity_matrix(comp, x_probe)
    active = set(range(comp.num_experts))

    for _ in range(r_remove):
        # Find highest-similarity active pair
        best_sim = -3.0
        best_pair = (-1, -1)
        act_list = sorted(active)
        sub = sim[np.ix_(act_list, act_list)]
        idx_flat = int(np.argmax(sub))
        a_pos, b_pos = divmod(idx_flat, len(act_list))
        i, j = act_list[a_pos], act_list[b_pos]
        if i == j:
            break
        best_sim = float(sub[a_pos, b_pos])
        best_pair = (i, j)
        _ = best_sim

        i, j = best_pair
        # Naive unweighted unaligned average -> destructive neuron interference
        comp.w_up[i] = 0.5 * (comp.w_up[i] + comp.w_up[j])
        comp.w_down[i] = 0.5 * (comp.w_down[i] + comp.w_down[j])
        comp.w_gate[:, i] = 0.5 * (comp.w_gate[:, i] + comp.w_gate[:, j])
        comp.router_bias[i] = 0.5 * (comp.router_bias[i] + comp.router_bias[j])
        comp.active_mask[j] = False
        active.remove(j)

        # Refresh row/col i similarity
        out_i = comp.expert_forward(i, x_probe).ravel()
        out_i = out_i / (np.linalg.norm(out_i) + 1e-12)
        for other in active:
            if other == i:
                sim[i, i] = -2.0
            else:
                out_o = comp.expert_forward(other, x_probe).ravel()
                out_o = out_o / (np.linalg.norm(out_o) + 1e-12)
                s_val = float(np.dot(out_i, out_o))
                sim[i, other] = s_val
                sim[other, i] = s_val

    return comp


def compress_tailsafe_perm_merge(
    moe: MoELayer,
    dataset: MultiDomainDataset,
    prune_ratio: float,
    rare_domain_freq_floor: float = 0.06,
) -> MoELayer:
    """Novel `TailSafe-PermMerge`:
    1. Task-stratified activation-frequency floor pinning all rare-domain specialists
       (`max_{d >= 1} f_{e, d} >= rare_domain_freq_floor`).
    2. Iterative functional-similarity pairing among unpinned head experts.
    3. Exact Hungarian permutation alignment (`linear_sum_assignment`) of hidden neurons.
    4. Elementwise diagonal Fisher-weighted merging of aligned weights.
    5. Mass-preserving router logit re-normalization.
    """
    comp = moe.copy()
    r_remove = int(round(comp.num_experts * prune_ratio))
    r_remove = max(0, min(r_remove, comp.num_experts - comp.top_k))
    if r_remove == 0:
        return comp

    _, domain_freq = _compute_domain_frequencies(comp, dataset)
    f_up, f_down, counts = comp.estimate_diagonal_fisher(dataset.x_cal)

    # Step 1: Task-stratified activation-frequency floor protecting rare-domain specialists
    pinned: Set[int] = set()
    if domain_freq.shape[0] > 1:
        max_rare_freq = np.max(domain_freq[1:, :], axis=0)
        for e in range(comp.num_experts):
            if max_rare_freq[e] >= rare_domain_freq_floor:
                pinned.add(e)

    # Compute functional similarity on a compact general+rare probe set
    x_probe = dataset.x_cal[:80]
    sim = _compute_functional_similarity_matrix(comp, x_probe)

    active: Set[int] = set(range(comp.num_experts))
    unpinned_active: Set[int] = active - pinned

    for _ in range(r_remove):
        # Prefer merging strictly within unpinned head experts
        pool = sorted(unpinned_active) if len(unpinned_active) >= 2 else sorted(active)
        if len(pool) < 2:
            break
        sub = sim[np.ix_(pool, pool)]
        idx_flat = int(np.argmax(sub))
        a_pos, b_pos = divmod(idx_flat, len(pool))
        i, j = pool[a_pos], pool[b_pos]
        if i == j:
            break

        # Keep the higher-count expert as target `i`, merge `j` into `i`
        if counts[j] > counts[i]:
            i, j = j, i

        # Step 3: Exact Hungarian neuron permutation alignment
        perm = _hungarian_neuron_alignment(
            comp.w_up[i], comp.w_down[i], comp.w_up[j], comp.w_down[j]
        )
        w_up_j_al = comp.w_up[j][:, perm]
        w_down_j_al = comp.w_down[j][perm, :]
        f_up_j_al = f_up[j][:, perm]
        f_down_j_al = f_down[j][perm, :]

        # Step 4: Elementwise diagonal Fisher-weighted convex combination
        denom_up = f_up[i] + f_up_j_al + 1e-12
        comp.w_up[i] = (f_up[i] * comp.w_up[i] + f_up_j_al * w_up_j_al) / denom_up
        f_up[i] = f_up[i] + f_up_j_al

        denom_down = f_down[i] + f_down_j_al + 1e-12
        comp.w_down[i] = (f_down[i] * comp.w_down[i] + f_down_j_al * w_down_j_al) / denom_down
        f_down[i] = f_down[i] + f_down_j_al

        # Step 5: Router logit re-normalization (count-weighted direction + prior mass update)
        ci = counts[i] + 1e-6
        cj = counts[j] + 1e-6
        comp.w_gate[:, i] = (ci * comp.w_gate[:, i] + cj * comp.w_gate[:, j]) / (ci + cj)
        # Mild log-mass compensation keeps merged expert's routing share calibrated
        comp.router_bias[i] = (ci * comp.router_bias[i] + cj * comp.router_bias[j]) / (
            ci + cj
        ) + 0.08 * float(np.log1p(cj / ci))
        counts[i] = ci + cj

        comp.active_mask[j] = False
        active.discard(j)
        unpinned_active.discard(j)

        # Refresh functional similarity for updated survivor `i`
        out_i = comp.expert_forward(i, x_probe).ravel()
        out_i = out_i / (np.linalg.norm(out_i) + 1e-12)
        for other in active:
            if other == i:
                sim[i, i] = -2.0
            else:
                out_o = comp.expert_forward(other, x_probe).ravel()
                out_o = out_o / (np.linalg.norm(out_o) + 1e-12)
                s_val = float(np.dot(out_i, out_o))
                sim[i, other] = s_val
                sim[other, i] = s_val

    return comp
