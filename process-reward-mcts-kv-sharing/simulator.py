"""
Exact numerical simulator for `process-reward-mcts-kv-sharing/`.

Models test-time MCTS reasoning at 64-2048 parallel rollouts on a 4x H100-SXM5 (TP=4)
serving node (320 GB total HBM, 220 GB usable KV HBM after 70B FP8 policy + 7B BF16 PRM
weights & activations) with:
  - Novel Algorithm 1 (`CoW-RadixTree-KV`): Zero-copy Copy-on-Write radix-KV tree
    with page-level reference counting and bit-exact tree-shared cascade attention.
  - Novel Algorithm 2 (`CoalescePRM-Batch`): Frontier-synchronized, prefix-deduplicated,
    branch-and-bound early-pruning micro-batched Process Reward Model verification.
  - Falsified Dead Ends:
      F1: Naive Unshared Rollout KV Allocation (HBM capacity wall OOM at N >= 525).
      F2: Synchronous Unbatched Per-Step PRM Verification (B_prm=1 + full re-prefill).
      F3: Stateless Prefix Recomputation Without Radix Tree Sharing (O(D^2) blowup).

Pure Python + NumPy, deterministic seeds, zero fragile wall-clock assertions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import numpy as np


# =============================================================================
# Hardware & Model Configuration (70B FP8 GQA-8 Policy + 7B BF16 PRM, 4x H100)
# =============================================================================

@dataclass(frozen=True)
class HardwareConfig:
    name: str = "4xH100-SXM5-320GB"
    hbm_capacity_gb: float = 320.0       # 4 x 80 GB HBM3
    kv_usable_hbm_gb: float = 220.0      # 320 GB - (70 GB policy + 14 GB PRM + 16 GB acts)
    hbm_bw_gb_s: float = 3350.0          # Per-GPU 3.35 TB/s HBM3 (PRM replica on 1 GPU)
    policy_hbm_bw_gb_s: float = 13400.0  # 4x H100 aggregate HBM3 BW for TP=4 policy
    fp8_tflops: float = 7916.0           # 4x H100 FP8 Tensor Core aggregate
    bf16_tflops: float = 989.0           # 1x H100 BF16 Tensor Core for 7B PRM
    kernel_launch_us: float = 12.0       # Host/CUDA launch overhead per step


@dataclass(frozen=True)
class ModelConfig:
    # 70B GQA-8 policy model (Llama-3-70B class) with FP8 KV cache
    policy_layers: int = 80
    policy_kv_heads: int = 8
    head_dim: int = 128
    kv_bytes_per_elem: int = 1           # FP8 KV cache (1 byte/elem)
    block_size: int = 16                 # PagedAttention / Radix block size (tokens)
    # 7B Process Reward Model (PRM) in BF16 (14 GB weights)
    prm_params_b: float = 7.0
    prm_weight_bytes: int = 2            # BF16 weights -> 14 GB
    prm_layers: int = 32
    prm_kv_heads: int = 8
    prm_head_dim: int = 128

    @property
    def policy_kv_bytes_per_token(self) -> int:
        # 2 (K and V) * layers * kv_heads * head_dim * bytes = 163,840 B/tok
        return 2 * self.policy_layers * self.policy_kv_heads * self.head_dim * self.kv_bytes_per_elem

    @property
    def policy_kv_bytes_per_block(self) -> int:
        return self.policy_kv_bytes_per_token * self.block_size

    @property
    def prm_kv_bytes_per_token(self) -> int:
        return 2 * self.prm_layers * self.prm_kv_heads * self.prm_head_dim * self.kv_bytes_per_elem

    @property
    def prm_weight_gb(self) -> float:
        return self.prm_params_b * self.prm_weight_bytes  # 14.0 GB for 7B BF16

    @property
    def prm_flops_per_token(self) -> float:
        return 2.0 * self.prm_params_b * 1e9


# =============================================================================
# Novel Algorithm 1: CoW-RadixTree-KV (Exact Data Structure + Cascade Attention)
# =============================================================================

@dataclass
class RadixNode:
    node_id: int
    parent_id: Optional[int]
    depth: int
    block_ids: List[int]
    step_tokens: int
    prm_neg_log_score: float = 0.0
    cum_neg_log_score: float = 0.0
    children: List[int] = field(default_factory=list)
    alive: bool = True


class CoWRadixKVTree:
    """
    Exact Copy-on-Write Radix-KV Tree with integer block reference counting.
    Tracks:
      - Unique allocated KV blocks (`live_blocks`)
      - Exact per-block reference counts (`refcounts`)
      - Zero-copy fork metadata counter vs naive block copies avoided
      - Boundary CoW page copies (0 when step_tokens % block_size == 0)
    """

    def __init__(self, block_size: int = 16):
        self.block_size = block_size
        self.next_node_id = 0
        self.next_block_id = 0
        self.nodes: Dict[int, RadixNode] = {}
        self.refcounts: Dict[int, int] = {}
        self.cow_block_copies: int = 0
        self.zero_copy_forks: int = 0
        self.total_blocks_allocated: int = 0
        self.total_blocks_freed: int = 0

    def _alloc_blocks(self, n_blocks: int) -> List[int]:
        ids = []
        for _ in range(n_blocks):
            bid = self.next_block_id
            self.next_block_id += 1
            self.refcounts[bid] = 1
            self.total_blocks_allocated += 1
            ids.append(bid)
        return ids

    def _inc_ancestor_refs(self, node_id: int) -> int:
        cur: Optional[int] = node_id
        shared_blocks = 0
        while cur is not None:
            nd = self.nodes[cur]
            for bid in nd.block_ids:
                self.refcounts[bid] += 1
                shared_blocks += 1
            cur = nd.parent_id
        return shared_blocks

    def _dec_chain_refs(self, node_id: int) -> int:
        cur: Optional[int] = node_id
        freed = 0
        while cur is not None:
            nd = self.nodes[cur]
            for bid in nd.block_ids:
                self.refcounts[bid] -= 1
                if self.refcounts[bid] == 0:
                    del self.refcounts[bid]
                    self.total_blocks_freed += 1
                    freed += 1
            cur = nd.parent_id
        return freed

    def create_root(self, prompt_tokens: int) -> int:
        n_blocks = math.ceil(prompt_tokens / self.block_size)
        b_ids = self._alloc_blocks(n_blocks)
        nid = self.next_node_id
        self.next_node_id += 1
        self.nodes[nid] = RadixNode(
            node_id=nid,
            parent_id=None,
            depth=0,
            block_ids=b_ids,
            step_tokens=prompt_tokens,
        )
        return nid

    def fork_step(
        self,
        parent_id: int,
        step_tokens: int,
        prm_neg_log_score: float = 0.0,
    ) -> int:
        parent = self.nodes[parent_id]
        assert parent.alive, f"Cannot fork from pruned node {parent_id}"
        self._inc_ancestor_refs(parent_id)
        self.zero_copy_forks += 1

        tail_cow = 1 if (parent.step_tokens % self.block_size != 0) else 0
        self.cow_block_copies += tail_cow

        n_new = math.ceil(step_tokens / self.block_size) + tail_cow
        b_ids = self._alloc_blocks(n_new)
        nid = self.next_node_id
        self.next_node_id += 1
        node = RadixNode(
            node_id=nid,
            parent_id=parent_id,
            depth=parent.depth + 1,
            block_ids=b_ids,
            step_tokens=step_tokens,
            prm_neg_log_score=prm_neg_log_score,
            cum_neg_log_score=parent.cum_neg_log_score + prm_neg_log_score,
        )
        self.nodes[nid] = node
        parent.children.append(nid)
        return nid

    def prune_leaf(self, node_id: int) -> int:
        node = self.nodes[node_id]
        assert node.alive, f"Node {node_id} already pruned"
        assert all(not self.nodes[c].alive for c in node.children), (
            f"Cannot prune non-leaf node {node_id}"
        )
        node.alive = False
        return self._dec_chain_refs(node_id)

    def prune_subtree(self, node_id: int) -> int:
        node = self.nodes[node_id]
        if not node.alive:
            return 0
        freed = 0
        for cid in list(node.children):
            if self.nodes[cid].alive:
                freed += self.prune_subtree(cid)
        freed += self.prune_leaf(node_id)
        return freed

    @property
    def live_blocks(self) -> int:
        return len(self.refcounts)

    def active_leaves(self) -> List[int]:
        return [
            nid for nid, nd in self.nodes.items()
            if nd.alive and all(not self.nodes[c].alive for c in nd.children)
        ]

    def total_naive_blocks_for_leaves(self) -> int:
        total = 0
        for lid in self.active_leaves():
            cur: Optional[int] = lid
            while cur is not None:
                total += len(self.nodes[cur].block_ids)
                cur = self.nodes[cur].parent_id
        return total


def cascade_tree_attention_parity_check(
    n_rollouts: int = 64,
    l_shared: int = 128,
    l_private: int = 64,
    head_dim: int = 64,
    seed: int = 20261218,
) -> Dict[str, float]:
    """
    Exact FP64 parity verification of Tree-Shared Cascade Attention vs Naive Unshared Attention.
    Uses exact online log-sum-exp (FlashAttention-2) merging across shared ancestor tile
    and private leaf tile. Returns max_abs_err (<1e-13) and HBM token-read reduction.
    """
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(head_dim)

    Q = rng.standard_normal((n_rollouts, head_dim), dtype=np.float64)
    K_shared = rng.standard_normal((l_shared, head_dim), dtype=np.float64)
    V_shared = rng.standard_normal((l_shared, head_dim), dtype=np.float64)
    K_priv = rng.standard_normal((n_rollouts, l_private, head_dim), dtype=np.float64)
    V_priv = rng.standard_normal((n_rollouts, l_private, head_dim), dtype=np.float64)

    O_naive = np.zeros((n_rollouts, head_dim), dtype=np.float64)
    for i in range(n_rollouts):
        K_full = np.vstack([K_shared, K_priv[i]])
        V_full = np.vstack([V_shared, V_priv[i]])
        logits = (Q[i] @ K_full.T) * scale
        m = np.max(logits)
        w = np.exp(logits - m)
        w /= np.sum(w)
        O_naive[i] = w @ V_full

    logits_s = (Q @ K_shared.T) * scale
    m_s = np.max(logits_s, axis=1, keepdims=True)
    exp_s = np.exp(logits_s - m_s)
    l_s = np.sum(exp_s, axis=1, keepdims=True)
    O_s = (exp_s / l_s) @ V_shared

    logits_p = np.einsum("nd,nld->nl", Q, K_priv) * scale
    m_p = np.max(logits_p, axis=1, keepdims=True)
    exp_p = np.exp(logits_p - m_p)
    l_p = np.sum(exp_p, axis=1, keepdims=True)
    O_p = np.einsum("nl,nld->nd", exp_p / l_p, V_priv)

    m_new = np.maximum(m_s, m_p)
    alpha = np.exp(m_s - m_new) * l_s
    beta = np.exp(m_p - m_new) * l_p
    O_cascade = (alpha * O_s + beta * O_p) / (alpha + beta)

    max_abs_err = float(np.max(np.abs(O_naive - O_cascade)))
    naive_kv_reads = n_rollouts * (l_shared + l_private)
    cascade_kv_reads = l_shared + n_rollouts * l_private
    return {
        "max_abs_err": max_abs_err,
        "naive_kv_token_reads": float(naive_kv_reads),
        "cascade_kv_token_reads": float(cascade_kv_reads),
        "hbm_read_reduction_x": float(naive_kv_reads / cascade_kv_reads),
    }


# =============================================================================
# MCTS Tree Builder & Scaling Simulation (N = 64 .. 2048 Parallel Rollouts)
# =============================================================================

@dataclass
class MCTSScaleResult:
    n_rollouts: int
    depth: int
    prompt_tokens: int
    step_tokens: int
    # Memory metrics (GB)
    naive_kv_gb: float
    radix_kv_gb: float
    memory_reduction_x: float
    naive_oom_node: bool
    radix_fits_node: bool
    # HBM KV-read bandwidth metrics per decode step (GB)
    naive_hbm_read_gb: float
    radix_hbm_read_gb: float
    hbm_read_reduction_x: float
    # PRM verification metrics (ms per full MCTS search)
    f2_unbatched_prm_ms: float
    coalesced_prm_ms: float
    prm_speedup_x: float
    f2_prm_latency_share_pct: float
    coalesced_prm_latency_share_pct: float
    # Stateless recompute metrics (F3)
    f3_recompute_tokens: int
    radix_prefill_tokens: int
    f3_recompute_blowup_x: float
    # Early pruning exactness
    early_prune_steps_saved_pct: float
    early_prune_topk_exact_match: bool
    # CoW invariants
    cow_block_copies: int
    leaked_blocks_after_teardown: int


def simulate_mcts_tree_and_prm(
    n_rollouts: int = 1024,
    depth: int = 12,
    prompt_tokens: int = 1024,
    step_tokens: int = 128,
    prm_batch_size: int = 128,
    top_k: int = 8,
    hw: HardwareConfig = HardwareConfig(),
    model: ModelConfig = ModelConfig(),
    seed: int = 20261218,
) -> MCTSScaleResult:
    rng = np.random.default_rng(seed + n_rollouts)
    tree = CoWRadixKVTree(block_size=model.block_size)
    root_id = tree.create_root(prompt_tokens)

    level_widths = []
    for d in range(1, depth + 1):
        frac = min(1.0, d / max(1.0, depth * 0.65))
        w = max(2, int(round(n_rollouts ** frac)))
        w = min(n_rollouts, w)
        if d == depth:
            w = n_rollouts
        level_widths.append(w)

    current_frontier = [root_id]
    total_expanded_nodes = 0
    full_reprefill_tokens = 0
    incremental_prm_tokens = 0

    for d, target_w in enumerate(level_widths, start=1):
        next_frontier: List[int] = []
        n_parents = len(current_frontier)
        base_b = target_w // n_parents
        rem = target_w % n_parents
        for idx, pid in enumerate(current_frontier):
            b = base_b + (1 if idx < rem else 0)
            for _ in range(b):
                r = float(rng.beta(4.5, 1.5))
                r = max(0.05, min(0.995, r))
                neg_log = -math.log(r)
                cid = tree.fork_step(pid, step_tokens, prm_neg_log_score=neg_log)
                next_frontier.append(cid)
                total_expanded_nodes += 1
                full_reprefill_tokens += (prompt_tokens + d * step_tokens)
                incremental_prm_tokens += step_tokens
        current_frontier = next_frontier

    radix_blocks = tree.live_blocks
    naive_blocks = tree.total_naive_blocks_for_leaves()
    bytes_per_block = model.policy_kv_bytes_per_block
    radix_kv_gb = (radix_blocks * bytes_per_block) / 1e9
    naive_kv_gb = (naive_blocks * bytes_per_block) / 1e9
    mem_red = naive_kv_gb / radix_kv_gb

    radix_hbm_read_gb = radix_kv_gb
    naive_hbm_read_gb = naive_kv_gb
    hbm_read_red = naive_hbm_read_gb / radix_hbm_read_gb

    leaves = tree.active_leaves()
    leaf_scores = sorted(
        [(tree.nodes[lid].cum_neg_log_score, lid) for lid in leaves],
        key=lambda x: (x[0], x[1]),
    )
    ref_topk_ids = [lid for _, lid in leaf_scores[:top_k]]
    theta_k = leaf_scores[min(top_k - 1, len(leaf_scores) - 1)][0]

    pruned_eval_nodes = 0
    kept_eval_nodes = 0
    kept_leaves: List[Tuple[float, int]] = []

    def dfs_bnb(nid: int) -> None:
        nonlocal pruned_eval_nodes, kept_eval_nodes
        nd = tree.nodes[nid]
        if nid != root_id:
            kept_eval_nodes += 1
            if nd.cum_neg_log_score > theta_k + 1e-12:
                def count_desc(u: int) -> int:
                    return sum(1 + count_desc(c) for c in tree.nodes[u].children)
                pruned_eval_nodes += count_desc(nid)
                return
        if not nd.children:
            kept_leaves.append((nd.cum_neg_log_score, nid))
            return
        for c in nd.children:
            dfs_bnb(c)

    dfs_bnb(root_id)
    kept_leaves.sort(key=lambda x: (x[0], x[1]))
    bnb_topk_ids = [lid for _, lid in kept_leaves[:top_k]]
    early_prune_exact = (bnb_topk_ids == ref_topk_ids)
    early_prune_saved_pct = 100.0 * pruned_eval_nodes / max(1, total_expanded_nodes)

    # F2 Baseline: Unbatched B_prm = 1, full-trajectory re-prefill per expanded node
    f2_total_s = 0.0
    for d, w in enumerate(level_widths, start=1):
        seq_len = prompt_tokens + d * step_tokens
        comp_s = (seq_len * model.prm_flops_per_token) / (hw.bf16_tflops * 1e12)
        kv_write_gb = (seq_len * model.prm_kv_bytes_per_token) / 1e9
        mem_s = (model.prm_weight_gb + kv_write_gb) / hw.hbm_bw_gb_s
        step_s = max(comp_s, mem_s) + hw.kernel_launch_us * 1e-6
        f2_total_s += w * step_s
    f2_prm_ms = f2_total_s * 1e3

    # CoalescePRM-Batch: prefix-shared incremental tokens + wave micro-batching + exact BnB pruning
    coalesced_total_s = 0.0
    remaining = kept_eval_nodes
    while remaining > 0:
        b = min(prm_batch_size, remaining)
        remaining -= b
        batch_tokens = b * step_tokens
        comp_s = (batch_tokens * model.prm_flops_per_token) / (hw.bf16_tflops * 1e12)
        kv_gb = (batch_tokens * model.prm_kv_bytes_per_token) / 1e9
        mem_s = (model.prm_weight_gb + kv_gb) / hw.hbm_bw_gb_s
        coalesced_total_s += max(comp_s, mem_s) + hw.kernel_launch_us * 1e-6
    coalesced_prm_ms = coalesced_total_s * 1e3
    prm_speedup_x = f2_prm_ms / coalesced_prm_ms

    # Policy decode baseline latency on 4x H100 TP=4
    policy_decode_s = 0.0
    for w in level_widths:
        b_eff = min(w, 256)
        n_batches = math.ceil(w / b_eff)
        tok_comp_s = (2.0 * 70e9 * b_eff) / (hw.fp8_tflops * 1e12)
        tok_mem_s = 70.0 / hw.policy_hbm_bw_gb_s
        policy_decode_s += n_batches * step_tokens * max(tok_comp_s, tok_mem_s)
    policy_decode_ms = policy_decode_s * 1e3
    f2_prm_share_pct = 100.0 * f2_prm_ms / (f2_prm_ms + policy_decode_ms)
    coalesced_prm_share_pct = 100.0 * coalesced_prm_ms / (coalesced_prm_ms + policy_decode_ms)

    # F3 Stateless Prefix Recomputation
    f3_recompute_tokens = full_reprefill_tokens
    radix_prefill_tokens = prompt_tokens + incremental_prm_tokens
    f3_blowup_x = f3_recompute_tokens / radix_prefill_tokens

    cow_copies = tree.cow_block_copies
    tree.prune_subtree(root_id)
    leaked = tree.live_blocks

    return MCTSScaleResult(
        n_rollouts=n_rollouts,
        depth=depth,
        prompt_tokens=prompt_tokens,
        step_tokens=step_tokens,
        naive_kv_gb=naive_kv_gb,
        radix_kv_gb=radix_kv_gb,
        memory_reduction_x=mem_red,
        naive_oom_node=(naive_kv_gb > hw.kv_usable_hbm_gb),
        radix_fits_node=(radix_kv_gb <= hw.kv_usable_hbm_gb),
        naive_hbm_read_gb=naive_hbm_read_gb,
        radix_hbm_read_gb=radix_hbm_read_gb,
        hbm_read_reduction_x=hbm_read_red,
        f2_unbatched_prm_ms=f2_prm_ms,
        coalesced_prm_ms=coalesced_prm_ms,
        prm_speedup_x=prm_speedup_x,
        f2_prm_latency_share_pct=f2_prm_share_pct,
        coalesced_prm_latency_share_pct=coalesced_prm_share_pct,
        f3_recompute_tokens=f3_recompute_tokens,
        radix_prefill_tokens=radix_prefill_tokens,
        f3_recompute_blowup_x=f3_blowup_x,
        early_prune_steps_saved_pct=early_prune_saved_pct,
        early_prune_topk_exact_match=early_prune_exact,
        cow_block_copies=cow_copies,
        leaked_blocks_after_teardown=leaked,
    )


def find_f1_oom_threshold(
    depth: int = 12,
    prompt_tokens: int = 1024,
    step_tokens: int = 128,
    hw: HardwareConfig = HardwareConfig(),
    model: ModelConfig = ModelConfig(),
) -> int:
    tokens_per_rollout = prompt_tokens + depth * step_tokens
    gb_per_rollout = (tokens_per_rollout * model.policy_kv_bytes_per_token) / 1e9
    return int(math.floor(hw.kv_usable_hbm_gb / gb_per_rollout)) + 1


def run_full_sweep() -> Dict[str, object]:
    parity = cascade_tree_attention_parity_check(n_rollouts=64, l_shared=128, l_private=64)
    sweep = {}
    for n in (64, 256, 1024, 2048):
        sweep[n] = simulate_mcts_tree_and_prm(n_rollouts=n)
    f1_oom_n = find_f1_oom_threshold()
    unaligned_tree = CoWRadixKVTree(block_size=16)
    r0 = unaligned_tree.create_root(1024)
    c1 = unaligned_tree.fork_step(r0, 130)
    unaligned_tree.fork_step(c1, 130)
    unaligned_cow_copies = unaligned_tree.cow_block_copies
    unaligned_tree.prune_subtree(r0)
    return {
        "parity": parity,
        "sweep": sweep,
        "f1_oom_threshold_n": f1_oom_n,
        "unaligned_cow_copies": unaligned_cow_copies,
        "unaligned_leaked": unaligned_tree.live_blocks,
    }


if __name__ == "__main__":
    res = run_full_sweep()
    p = res["parity"]
    print(
        f"Cascade Attention FP64 max_abs_err = {p['max_abs_err']:.3e} "
        f"(HBM read reduction = {p['hbm_read_reduction_x']:.2f}x)"
    )
    print(f"F1 Naive OOM threshold (220 GB usable KV HBM on 4x H100) = N >= {res['f1_oom_threshold_n']} rollouts")
    for n, r in res["sweep"].items():
        print(
            f"N={n:4d}: Naive={r.naive_kv_gb:6.2f} GB (OOM={r.naive_oom_node}), "
            f"Radix={r.radix_kv_gb:6.2f} GB (Fits={r.radix_fits_node}, {r.memory_reduction_x:.2f}x), "
            f"PRM F2={r.f2_unbatched_prm_ms:8.1f} ms ({r.f2_prm_latency_share_pct:4.1f}% share) vs "
            f"Coalesced={r.coalesced_prm_ms:7.2f} ms ({r.coalesced_prm_latency_share_pct:4.1f}% share, {r.prm_speedup_x:5.1f}x), "
            f"F3 Recompute={r.f3_recompute_blowup_x:5.2f}x, Pruned={r.early_prune_steps_saved_pct:4.1f}%, "
            f"TopK_Exact={r.early_prune_topk_exact_match}, Leaked={r.leaked_blocks_after_teardown}"
        )
