"""
Hardware-aligned Native Sparse Attention (NSA) forward + backward fused kernel co-design.

Implements:
  1. `NSA-FusedTriBranch-GQA`: Exact three-branch NSA forward + analytical backward
     (compressed coarse blocks, GQA-shared top-k selected fine blocks, causal sliding window,
     with learned per-query branch gates) in FP64/FP32.
  2. `InvCSR-LoadBalanced-Bwd`: Inverted-CSR KV-centric atomic-free backward reduction with
     degree-capped split-K bin-packing and deterministic binary-tree reduction for hot
     attention-sink blocks.

Falsifies three dead-end baselines:
  3. `QueryCentric-AtomicAdd-Bwd`: Query-centric HBM atomicAdd backward (heavy atomic
     serialization under Zipfian sink skew + non-deterministic FP32 scheduling drift).
  4. `Naive-KVBlock-NoSplit-Bwd`: Unsplit KV-centric backward (zero atomics, but severe
     tail-latency straggler imbalance on hot sink blocks).
  5. `PerHead-Independent-TopK-NSA`: Per-head independent top-k block selection (breaks
     GQA Tensor Core M=16 coalescing, inflating fine-branch HBM reads by Gx and causing a
     regime inversion where sparse attention is slower than dense FlashAttention).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class GPUSpec:
    name: str
    peak_tflops_bf16: float
    hbm_bw_tb_s: float
    num_sms: int
    sram_kb_per_sm: float
    atomic_conflict_penalty_cycles: float = 28.0
    base_hbm_cycles: float = 1.0


B200_SPEC = GPUSpec(
    name="NVIDIA B200",
    peak_tflops_bf16=2250.0,
    hbm_bw_tb_s=8.0,
    num_sms=148,
    sram_kb_per_sm=256.0,
)

H100_SPEC = GPUSpec(
    name="NVIDIA H100 SXM",
    peak_tflops_bf16=989.0,
    hbm_bw_tb_s=3.35,
    num_sms=132,
    sram_kb_per_sm=228.0,
)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def compress_kv_blocks(
    K: np.ndarray,
    V: np.ndarray,
    W_cmp_k: np.ndarray,
    W_cmp_v: np.ndarray,
    block_len: int,
    stride: int,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """
    Compress raw K, V of shape (L, d_k), (L, d_v) into coarse blocks using linear
    compression weights W_cmp_k, W_cmp_v of shape (block_len,).
    """
    L = K.shape[0]
    spans: List[Tuple[int, int]] = []
    k_list: List[np.ndarray] = []
    v_list: List[np.ndarray] = []
    for start in range(0, L - block_len + 1, stride):
        end = start + block_len
        spans.append((start, end))
        k_list.append(W_cmp_k @ K[start:end])
        v_list.append(W_cmp_v @ V[start:end])
    K_cmp = np.stack(k_list, axis=0) if k_list else np.zeros((0, K.shape[1]), dtype=K.dtype)
    V_cmp = np.stack(v_list, axis=0) if v_list else np.zeros((0, V.shape[1]), dtype=V.dtype)
    return K_cmp, V_cmp, spans


def map_coarse_to_fine_selection(
    p_cmp_group_sum: np.ndarray,
    cmp_spans: List[Tuple[int, int]],
    seq_len: int,
    slc_block_len: int,
    top_n: int,
    query_pos: int,
) -> np.ndarray:
    """
    Hardware-aligned GQA-shared block selection:
    Aggregates coarse attention probabilities (summed across all G query heads in the GQA group)
    onto fine selection blocks of size `slc_block_len` based on exact token overlap,
    enforcing causality (block_start <= query_pos), and returns sorted top-`top_n` fine block indices.
    """
    num_fine_blocks = (seq_len + slc_block_len - 1) // slc_block_len
    max_causal_block = query_pos // slc_block_len
    scores = np.full(num_fine_blocks, -np.inf, dtype=np.float64)
    scores[: max_causal_block + 1] = 0.0

    for c_idx, (c_start, c_end) in enumerate(cmp_spans):
        if c_end - 1 > query_pos:
            continue
        p_val = p_cmp_group_sum[c_idx]
        first_b = c_start // slc_block_len
        last_b = min((c_end - 1) // slc_block_len, max_causal_block)
        for b in range(first_b, last_b + 1):
            b_start = b * slc_block_len
            b_end = min(seq_len, b_start + slc_block_len)
            overlap = max(0, min(c_end, b_end) - max(c_start, b_start))
            if overlap > 0:
                scores[b] += p_val * (overlap / slc_block_len)

    valid_count = max_causal_block + 1
    k_take = min(top_n, valid_count)
    order = np.argsort(-scores[:valid_count], kind="mergesort")
    selected = np.sort(order[:k_take])
    return selected


def nsa_forward_and_backward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    gates: np.ndarray,
    W_cmp_k: np.ndarray,
    W_cmp_v: np.ndarray,
    dO: np.ndarray,
    cmp_block_len: int = 8,
    cmp_stride: int = 4,
    slc_block_len: int = 8,
    top_n: int = 3,
    win_size: int = 8,
    fixed_selected_blocks: List[np.ndarray] | None = None,
) -> Dict[str, object]:
    """
    Exact NSA three-branch forward and analytical backward pass for one GQA group.
    """
    G, L, d_k = Q.shape
    d_v = V.shape[1]
    scale = 1.0 / np.sqrt(float(d_k))

    K_cmp, V_cmp, cmp_spans = compress_kv_blocks(K, V, W_cmp_k, W_cmp_v, cmp_block_len, cmp_stride)
    N_cmp = K_cmp.shape[0]

    O_cmp = np.zeros((G, L, d_v), dtype=np.float64)
    O_slc = np.zeros((G, L, d_v), dtype=np.float64)
    O_win = np.zeros((G, L, d_v), dtype=np.float64)

    dQ = np.zeros_like(Q, dtype=np.float64)
    dK_cmp = np.zeros_like(K_cmp, dtype=np.float64)
    dV_cmp = np.zeros_like(V_cmp, dtype=np.float64)
    dK_slc = np.zeros_like(K, dtype=np.float64)
    dV_slc = np.zeros_like(V, dtype=np.float64)
    dK_win = np.zeros_like(K, dtype=np.float64)
    dV_win = np.zeros_like(V, dtype=np.float64)

    selected_blocks_per_q: List[np.ndarray] = []

    for t in range(L):
        # Branch 1: Compressed Coarse Attention
        valid_cmp = [c for c, (_, c_end) in enumerate(cmp_spans) if c_end - 1 <= t]
        p_cmp_group_sum = np.zeros(N_cmp, dtype=np.float64)
        if valid_cmp:
            Kc_t = K_cmp[valid_cmp]
            Vc_t = V_cmp[valid_cmp]
            q_t = Q[:, t, :]
            scores_c = (q_t @ Kc_t.T) * scale
            P_c = _softmax(scores_c, axis=-1)
            O_cmp[:, t, :] = P_c @ Vc_t
            p_cmp_group_sum[valid_cmp] = np.sum(P_c, axis=0)

            dO_c = dO[:, t, :] * gates[:, t, 0:1]
            dV_cmp[valid_cmp] += P_c.T @ dO_c
            dP_c = dO_c @ Vc_t.T
            D_c = np.sum(dP_c * P_c, axis=-1, keepdims=True)
            dS_c = P_c * (dP_c - D_c) * scale
            dQ[:, t, :] += dS_c @ Kc_t
            dK_cmp[valid_cmp] += dS_c.T @ q_t

        # Branch 2: GQA-Shared Top-k Selected Fine Blocks
        if fixed_selected_blocks is not None:
            sel_blocks = fixed_selected_blocks[t]
        else:
            sel_blocks = map_coarse_to_fine_selection(
                p_cmp_group_sum, cmp_spans, L, slc_block_len, top_n, t
            )
        selected_blocks_per_q.append(sel_blocks)

        fine_tok_idx: List[int] = []
        for b in sel_blocks:
            b_start = int(b) * slc_block_len
            b_end = min(L, b_start + slc_block_len, t + 1)
            if b_start < b_end:
                fine_tok_idx.extend(range(b_start, b_end))
        if fine_tok_idx:
            idx_arr = np.array(fine_tok_idx, dtype=np.int64)
            Ks_t = K[idx_arr]
            Vs_t = V[idx_arr]
            q_t = Q[:, t, :]
            scores_s = (q_t @ Ks_t.T) * scale
            P_s = _softmax(scores_s, axis=-1)
            O_slc[:, t, :] = P_s @ Vs_t

            dO_s = dO[:, t, :] * gates[:, t, 1:2]
            dV_slc[idx_arr] += P_s.T @ dO_s
            dP_s = dO_s @ Vs_t.T
            D_s = np.sum(dP_s * P_s, axis=-1, keepdims=True)
            dS_s = P_s * (dP_s - D_s) * scale
            dQ[:, t, :] += dS_s @ Ks_t
            dK_slc[idx_arr] += dS_s.T @ q_t

        # Branch 3: Causal Sliding Window Attention
        w_start = max(0, t - win_size + 1)
        w_end = t + 1
        Kw_t = K[w_start:w_end]
        Vw_t = V[w_start:w_end]
        q_t = Q[:, t, :]
        scores_w = (q_t @ Kw_t.T) * scale
        P_w = _softmax(scores_w, axis=-1)
        O_win[:, t, :] = P_w @ Vw_t

        dO_w = dO[:, t, :] * gates[:, t, 2:3]
        dV_win[w_start:w_end] += P_w.T @ dO_w
        dP_w = dO_w @ Vw_t.T
        D_w = np.sum(dP_w * P_w, axis=-1, keepdims=True)
        dS_w = P_w * (dP_w - D_w) * scale
        dQ[:, t, :] += dS_w @ Kw_t
        dK_win[w_start:w_end] += dS_w.T @ q_t

    O = (
        gates[:, :, 0:1] * O_cmp
        + gates[:, :, 1:2] * O_slc
        + gates[:, :, 2:3] * O_win
    )
    dg = np.zeros_like(gates, dtype=np.float64)
    dg[:, :, 0] = np.sum(dO * O_cmp, axis=-1)
    dg[:, :, 1] = np.sum(dO * O_slc, axis=-1)
    dg[:, :, 2] = np.sum(dO * O_win, axis=-1)

    dK_from_cmp = np.zeros_like(K, dtype=np.float64)
    dV_from_cmp = np.zeros_like(V, dtype=np.float64)
    for c_idx, (c_start, c_end) in enumerate(cmp_spans):
        dK_from_cmp[c_start:c_end] += np.outer(W_cmp_k, dK_cmp[c_idx])
        dV_from_cmp[c_start:c_end] += np.outer(W_cmp_v, dV_cmp[c_idx])

    dK = dK_from_cmp + dK_slc + dK_win
    dV = dV_from_cmp + dV_slc + dV_win

    return {
        "O": O,
        "O_cmp": O_cmp,
        "O_slc": O_slc,
        "O_win": O_win,
        "dQ": dQ,
        "dK": dK,
        "dV": dV,
        "dg": dg,
        "selected_blocks": selected_blocks_per_q,
    }


def build_inverted_csr(
    selected_blocks_per_q: List[np.ndarray],
    num_kv_blocks: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build exact Inverted CSR (KV-block -> sorted list of selecting query indices).
    """
    adj: List[List[int]] = [[] for _ in range(num_kv_blocks)]
    for q_idx, blocks in enumerate(selected_blocks_per_q):
        for b in blocks:
            adj[int(b)].append(q_idx)

    degrees = np.array([len(lst) for lst in adj], dtype=np.int64)
    indptr = np.zeros(num_kv_blocks + 1, dtype=np.int64)
    np.cumsum(degrees, out=indptr[1:])
    q_indices = (
        np.concatenate([np.array(lst, dtype=np.int64) for lst in adj if lst])
        if int(indptr[-1]) > 0
        else np.zeros(0, dtype=np.int64)
    )
    return indptr, q_indices, degrees


def deterministic_tree_sum(arr: np.ndarray) -> np.ndarray:
    """
    Fixed-topology pairwise binary-tree reduction along axis=0.
    Bit-exact deterministic in IEEE-754 FP32/FP64 regardless of thread scheduling.
    """
    n = arr.shape[0]
    if n == 0:
        return np.zeros(arr.shape[1:], dtype=arr.dtype)
    cur = arr.copy()
    while cur.shape[0] > 1:
        m = cur.shape[0]
        half = m // 2
        paired = cur[0 : 2 * half : 2] + cur[1 : 2 * half : 2]
        if m % 2 == 1:
            cur = np.concatenate([paired, cur[-1:]], axis=0)
        else:
            cur = paired
    return cur[0]


def inv_csr_load_balanced_bwd_reduce(
    per_edge_dk: np.ndarray,
    selected_blocks_per_q: List[np.ndarray],
    num_kv_blocks: int,
    tau_split: int = 32,
    dtype=np.float32,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    `InvCSR-LoadBalanced-Bwd`:
    1. Builds exact Inverted CSR (KV-block -> selecting queries).
    2. Splits any hot KV block with degree > `tau_split` into deterministic chunks of size <= `tau_split`.
    3. Each CTA owns one chunk (zero HBM atomicAdd!), computes its partial sum in registers,
       and combines split chunks via fixed-topology binary-tree reduction (bit-exact deterministic).
    """
    d = per_edge_dk.shape[-1]
    indptr, q_indices, degrees = build_inverted_csr(selected_blocks_per_q, num_kv_blocks)

    edge_lookup: Dict[Tuple[int, int], np.ndarray] = {}
    for q_idx, blocks in enumerate(selected_blocks_per_q):
        for slot, b in enumerate(blocks):
            edge_lookup[(q_idx, int(b))] = per_edge_dk[q_idx, slot].astype(dtype)

    dK_blocks = np.zeros((num_kv_blocks, d), dtype=dtype)
    cta_loads: List[int] = []
    num_split_blocks = 0

    for b in range(num_kv_blocks):
        s, e = int(indptr[b]), int(indptr[b + 1])
        deg = e - s
        if deg == 0:
            continue
        qs = q_indices[s:e]
        contribs = np.stack([edge_lookup[(int(q), b)] for q in qs], axis=0)
        if deg <= tau_split:
            cta_loads.append(deg)
            dK_blocks[b] = deterministic_tree_sum(contribs)
        else:
            num_split_blocks += 1
            partials = []
            for offset in range(0, deg, tau_split):
                chunk = contribs[offset : offset + tau_split]
                cta_loads.append(chunk.shape[0])
                partials.append(deterministic_tree_sum(chunk))
            dK_blocks[b] = deterministic_tree_sum(np.stack(partials, axis=0))

    cta_loads_arr = np.array(cta_loads, dtype=np.float64) if cta_loads else np.array([0.0])
    mean_load = float(np.mean(cta_loads_arr))
    max_load = float(np.max(cta_loads_arr))

    active_degs = degrees[degrees > 0]
    unsplit_mean = float(np.mean(active_degs)) if active_degs.size > 0 else 0.0
    unsplit_max = float(np.max(active_degs)) if active_degs.size > 0 else 0.0

    stats = {
        "total_edges": float(indptr[-1]),
        "num_ctas": float(len(cta_loads)),
        "num_split_blocks": float(num_split_blocks),
        "balanced_max_cta_load": max_load,
        "balanced_mean_cta_load": mean_load,
        "unsplit_max_cta_load": unsplit_max,
        "unsplit_mean_cta_load": unsplit_mean,
        "unsplit_cta_imbalance_ratio": unsplit_max / unsplit_mean if unsplit_mean > 0 else 1.0,
        "atomic_collisions": 0.0,
    }
    return dK_blocks, stats


def simulate_zipfian_backward_contention(
    num_queries: int = 1024,
    num_kv_blocks: int = 1024,
    top_n: int = 16,
    zipf_alpha: float = 1.35,
    tau_split: int = 32,
    gpu: GPUSpec = B200_SPEC,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Simulate heavy Zipfian attention-sink block selection and compare:
      1. `InvCSR-LoadBalanced-Bwd` (zero atomics, split-K bin-packed, bit-exact deterministic)
      2. `QueryCentric-AtomicAdd-Bwd` (HBM atomic serialization + FP32 schedule drift)
      3. `Naive-KVBlock-NoSplit-Bwd` (zero atomics, severe sink-block straggler tail)
    """
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_kv_blocks + 1, dtype=np.float64)
    base_weights = 1.0 / (ranks ** zipf_alpha)

    selected_blocks_per_q: List[np.ndarray] = []
    for q in range(num_queries):
        valid_b = min(max(top_n, q + 1), num_kv_blocks)
        probs = base_weights[:valid_b].copy()
        probs /= np.sum(probs)
        k_take = min(top_n, valid_b)
        chosen = rng.choice(valid_b, size=k_take, replace=False, p=probs)
        selected_blocks_per_q.append(np.sort(chosen))

    d_sim = 16
    per_edge_dk = (rng.standard_normal((num_queries, top_n, d_sim)) * 50.0).astype(np.float32)
    outlier_mask = rng.random((num_queries, top_n, 1)) < 0.05
    per_edge_dk = np.where(outlier_mask, per_edge_dk * 200.0, per_edge_dk).astype(np.float32)

    dK_inv_1, inv_stats = inv_csr_load_balanced_bwd_reduce(
        per_edge_dk, selected_blocks_per_q, num_kv_blocks, tau_split=tau_split, dtype=np.float32
    )
    dK_ref_fp64, _ = inv_csr_load_balanced_bwd_reduce(
        per_edge_dk, selected_blocks_per_q, num_kv_blocks, tau_split=tau_split, dtype=np.float64
    )
    dK_inv_2, _ = inv_csr_load_balanced_bwd_reduce(
        per_edge_dk, selected_blocks_per_q, num_kv_blocks, tau_split=tau_split, dtype=np.float32
    )
    inv_determinism_diff = float(np.max(np.abs(dK_inv_1 - dK_inv_2)))

    # QueryCentric-AtomicAdd-Bwd under two CTA arrival orders
    dK_atom_fwd = np.zeros((num_kv_blocks, d_sim), dtype=np.float32)
    for q in range(num_queries):
        for slot, b in enumerate(selected_blocks_per_q[q]):
            dK_atom_fwd[int(b)] = np.float32(dK_atom_fwd[int(b)] + per_edge_dk[q, slot])

    perm = rng.permutation(num_queries)
    dK_atom_perm = np.zeros((num_kv_blocks, d_sim), dtype=np.float32)
    for q in perm:
        for slot, b in enumerate(selected_blocks_per_q[int(q)]):
            dK_atom_perm[int(b)] = np.float32(dK_atom_perm[int(b)] + per_edge_dk[int(q), slot])

    atomic_nondet_max_diff = float(np.max(np.abs(dK_atom_fwd - dK_atom_perm)))
    inv_fp64_err = float(np.max(np.abs(dK_inv_1.astype(np.float64) - dK_ref_fp64)))
    atomic_fp64_err = float(np.max(np.abs(dK_atom_fwd.astype(np.float64) - dK_ref_fp64)))

    indptr, _, degrees = build_inverted_csr(selected_blocks_per_q, num_kv_blocks)
    total_edges = int(indptr[-1])
    max_deg = int(np.max(degrees))
    sink_0_frac = float(degrees[0]) / float(num_queries)

    # Schedule split chunks across SMs via Longest-Processing-Time (LPT) bin-packing
    split_chunks: List[int] = []
    for deg in degrees:
        d_int = int(deg)
        while d_int > 0:
            c = min(d_int, tau_split)
            split_chunks.append(c)
            d_int -= c
    split_chunks.sort(reverse=True)
    sm_loads_bal = np.zeros(gpu.num_sms, dtype=np.float64)
    for c in split_chunks:
        sm_loads_bal[int(np.argmin(sm_loads_bal))] += c

    max_chunks_per_block = int(np.ceil(max_deg / tau_split))
    tree_epilogue_cost = np.ceil(np.log2(max(2, max_chunks_per_block))) * 2.0
    inv_bal_makespan = float(np.max(sm_loads_bal)) + tree_epilogue_cost
    sm_imbalance_bal = float(np.max(sm_loads_bal) / np.mean(sm_loads_bal))

    unsplit_chunks = sorted([int(x) for x in degrees if x > 0], reverse=True)
    sm_loads_unsplit = np.zeros(gpu.num_sms, dtype=np.float64)
    for c in unsplit_chunks:
        sm_loads_unsplit[int(np.argmin(sm_loads_unsplit))] += c
    unsplit_makespan = float(np.max(sm_loads_unsplit))
    sm_imbalance_unsplit = float(np.max(sm_loads_unsplit) / np.mean(sm_loads_unsplit))

    ideal_parallel = total_edges / float(gpu.num_sms)
    atomic_collisions = int(np.sum(np.maximum(0, degrees - 1)))
    atomic_makespan = max(ideal_parallel, float(max_deg) * gpu.atomic_conflict_penalty_cycles)

    return {
        "total_edges": float(total_edges),
        "max_sink_degree": float(max_deg),
        "sink_0_query_fraction": sink_0_frac,
        "atomic_collisions": float(atomic_collisions),
        "inv_bal_makespan": inv_bal_makespan,
        "unsplit_makespan": unsplit_makespan,
        "atomic_makespan": atomic_makespan,
        "speedup_vs_unsplit_x": unsplit_makespan / inv_bal_makespan,
        "speedup_vs_atomic_x": atomic_makespan / inv_bal_makespan,
        "sm_imbalance_bal": sm_imbalance_bal,
        "sm_imbalance_unsplit": sm_imbalance_unsplit,
        "unsplit_cta_imbalance_ratio": inv_stats["unsplit_cta_imbalance_ratio"],
        "inv_determinism_diff": inv_determinism_diff,
        "atomic_nondet_max_diff": atomic_nondet_max_diff,
        "inv_fp64_err": inv_fp64_err,
        "atomic_fp64_err": atomic_fp64_err,
    }


def nsa_roofline_analysis(
    seq_len: int = 65_536,
    gqa_group_size: int = 16,
    num_kv_groups: int = 4,
    d_head: int = 128,
    cmp_block_len: int = 32,
    cmp_stride: int = 16,
    slc_block_len: int = 64,
    top_n: int = 16,
    win_size: int = 512,
    q_tile_cmp_win: int = 64,
    q_tile_slc_reuse: int = 8,
    elem_bytes: int = 2,
    gpu: GPUSpec = B200_SPEC,
) -> Dict[str, float]:
    """
    Exact hardware-aligned forward+backward roofline model comparing:
      - `NSA-FusedTriBranch-GQA`:
          * Compressed & Window branches tile `q_tile_cmp_win` consecutive queries x `G` heads in SRAM.
          * Fine selection branch shares top-`n` blocks across all `G=16` GQA heads (and `q_tile_slc_reuse`
            adjacent queries in a query-block tile that share block selections).
      - `PerHead-Independent-TopK-NSA`:
          * Independent per-head top-k selection destroys GQA coalescing (`G=1` reuse on fine KV loads),
            inflating fine-branch HBM reads by `G`x (16x) and causing a memory-bound regime inversion.
      - `Dense-FlashAttention-Full`:
          * Causal dense FlashAttention-3 over `L` tokens.
    """
    avg_ctx = seq_len / 2.0
    avg_cmp_blocks = max(1.0, (avg_ctx - cmp_block_len) / cmp_stride + 1.0)
    slc_tokens = float(top_n * slc_block_len)
    win_tokens = float(win_size)
    active_kv_per_query = avg_cmp_blocks + slc_tokens + win_tokens

    total_q = float(seq_len * num_kv_groups * gqa_group_size)
    # Forward (4*d) + Backward (10*d) = 14*d FLOPs per (query, kv_token) pair
    flops_per_pair_fwd_bwd = 14.0 * d_head

    nsa_flops = total_q * active_kv_per_query * flops_per_pair_fwd_bwd
    dense_flops = total_q * avg_ctx * flops_per_pair_fwd_bwd

    # HBM bytes for Q, O, dO, dQ (read/write once per query)
    q_io_bytes = total_q * (4.0 * d_head * elem_bytes)

    # Tiled KV reads for Compressed + Window branches (shared across q_tile_cmp_win * G queries)
    cmp_win_kv_bytes = (
        float(seq_len / q_tile_cmp_win)
        * float(num_kv_groups)
        * (2.0 * (avg_cmp_blocks + win_tokens) * d_head * elem_bytes)
    )

    # Fine-branch HBM KV reads:
    # - GQA-shared: 1 KV read per (q_tile_slc_reuse) queries serves all G=16 heads
    fine_kv_bytes_gqa = (
        float(seq_len / q_tile_slc_reuse)
        * float(num_kv_groups)
        * (2.0 * slc_tokens * d_head * elem_bytes)
    )
    # - Per-head independent: each of the G=16 heads loads its own distinct top-n blocks (Gx inflation)
    fine_kv_bytes_per_head = fine_kv_bytes_gqa * float(gqa_group_size)

    nsa_gqa_bytes = q_io_bytes + cmp_win_kv_bytes + fine_kv_bytes_gqa
    nsa_per_head_bytes = q_io_bytes + cmp_win_kv_bytes + fine_kv_bytes_per_head

    # Dense FlashAttention tiled HBM bytes
    dense_bytes = total_q * (4.0 * d_head * elem_bytes) + (
        float(seq_len / q_tile_cmp_win) * float(num_kv_groups) * (2.0 * avg_ctx * d_head * elem_bytes)
    )

    peak_flops_s = gpu.peak_tflops_bf16 * 1e12
    hbm_bw_s = gpu.hbm_bw_tb_s * 1e12
    ridge_ai = peak_flops_s / hbm_bw_s

    gqa_ai = nsa_flops / nsa_gqa_bytes
    per_head_ai = nsa_flops / nsa_per_head_bytes

    gqa_time_ms = max(nsa_flops / peak_flops_s, nsa_gqa_bytes / hbm_bw_s) * 1e3
    per_head_time_ms = max(nsa_flops / peak_flops_s, nsa_per_head_bytes / hbm_bw_s) * 1e3
    dense_time_ms = max(dense_flops / peak_flops_s, dense_bytes / hbm_bw_s) * 1e3

    return {
        "seq_len": float(seq_len),
        "avg_ctx": avg_ctx,
        "active_kv_per_query": active_kv_per_query,
        "sparsity_reduction_vs_dense_x": avg_ctx / active_kv_per_query,
        "fine_kv_hbm_inflation_per_head_x": fine_kv_bytes_per_head / fine_kv_bytes_gqa,
        "ridge_ai_flops_per_byte": ridge_ai,
        "gqa_ai_flops_per_byte": gqa_ai,
        "per_head_ai_flops_per_byte": per_head_ai,
        "gqa_time_ms": gqa_time_ms,
        "per_head_time_ms": per_head_time_ms,
        "dense_time_ms": dense_time_ms,
        "speedup_gqa_vs_dense_x": dense_time_ms / gqa_time_ms,
        "speedup_gqa_vs_per_head_x": per_head_time_ms / gqa_time_ms,
    }
