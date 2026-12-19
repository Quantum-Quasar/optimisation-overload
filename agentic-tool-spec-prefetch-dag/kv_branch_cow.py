"""Rollback-Safe Copy-on-Write Paged KV-Cache Branching for Speculative Agentic DAGs.

Implements:
- Novel Algorithm 1 (`CoW-KVBranch-Exact`): Reference-counted Copy-on-Write (CoW)
  paged KV-cache pool supporting zero-copy prefix sharing across K speculative
  branches, atomic commit on speculation hit, and leak-free exact rollback on
  speculation miss (`0.000e+00` FP64 attention error vs clean non-speculative trunk).
- Dead End 3a (`Eager-DeepCopy-KVBranch`): Deep-copying all prefix KV pages on
  every speculative branch (O(K * L_prefix) KV memory blowup).
- Dead End 3b (`InPlace-KV-NoRollback`): Appending speculative tool/RAG KV tokens
  in-place without rollback isolation (corrupts subsequent exact attention).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class KVPage:
    """Fixed-size paged KV block storing up to `page_size` tokens."""

    page_id: int
    K: np.ndarray  # shape: (page_size, d_head)
    V: np.ndarray  # shape: (page_size, d_head)
    used: int
    refcount: int


def exact_fp64_attention(
    q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
) -> np.ndarray:
    """Exact numerically stable FP64 scaled dot-product attention for query q (d_head,)."""
    d_head = q.shape[0]
    scores = (K @ q) / np.sqrt(float(d_head))
    scores = scores - np.max(scores)
    weights = np.exp(scores)
    weights = weights / np.sum(weights)
    return weights @ V


class CoWKVBranchPool:
    """Novel Algorithm 1: Copy-on-Write reference-counted paged KV-cache manager."""

    def __init__(self, page_size: int = 16, d_head: int = 64) -> None:
        self.page_size = page_size
        self.d_head = d_head
        self._next_page_id = 0
        self._next_branch_id = 1
        self.pages: Dict[int, KVPage] = {}
        # branch_id -> list of page_ids (0 is always the committed trunk)
        self.branches: Dict[int, List[int]] = {0: []}
        self.peak_allocated_pages: int = 0
        self.total_page_copies: int = 0

    def _alloc_page(self) -> int:
        pid = self._next_page_id
        self._next_page_id += 1
        self.pages[pid] = KVPage(
            page_id=pid,
            K=np.zeros((self.page_size, self.d_head), dtype=np.float64),
            V=np.zeros((self.page_size, self.d_head), dtype=np.float64),
            used=0,
            refcount=1,
        )
        if len(self.pages) > self.peak_allocated_pages:
            self.peak_allocated_pages = len(self.pages)
        return pid

    def _cow_clone_page(self, old_pid: int) -> int:
        """Clone a partially filled shared page only when mutating its tail."""
        old = self.pages[old_pid]
        new_pid = self._alloc_page()
        new_p = self.pages[new_pid]
        new_p.K[: old.used] = old.K[: old.used]
        new_p.V[: old.used] = old.V[: old.used]
        new_p.used = old.used
        old.refcount -= 1
        if old.refcount == 0:
            del self.pages[old_pid]
        self.total_page_copies += 1
        return new_pid

    def append_tokens(self, branch_id: int, K_new: np.ndarray, V_new: np.ndarray) -> None:
        """Append tokens to a branch with Copy-on-Write protection for shared tail pages."""
        n_tok = K_new.shape[0]
        page_list = self.branches[branch_id]
        idx = 0
        while idx < n_tok:
            if not page_list or self.pages[page_list[-1]].used == self.page_size:
                page_list.append(self._alloc_page())
            elif self.pages[page_list[-1]].refcount > 1:
                # Copy-on-Write: never mutate a page shared with trunk or sibling
                page_list[-1] = self._cow_clone_page(page_list[-1])

            page = self.pages[page_list[-1]]
            space = self.page_size - page.used
            take = min(space, n_tok - idx)
            page.K[page.used : page.used + take] = K_new[idx : idx + take]
            page.V[page.used : page.used + take] = V_new[idx : idx + take]
            page.used += take
            idx += take

    def fork_branch(self, parent_branch_id: int = 0) -> int:
        """Fork a speculative branch with ZERO prefix page copies (refcount++ only)."""
        bid = self._next_branch_id
        self._next_branch_id += 1
        parent_pages = self.branches[parent_branch_id]
        for pid in parent_pages:
            self.pages[pid].refcount += 1
        self.branches[bid] = list(parent_pages)
        return bid

    def rollback_branch(self, branch_id: int) -> int:
        """Atomically abort a speculative branch and free all exclusively owned delta pages.

        Returns the number of freed pages.
        """
        if branch_id == 0:
            raise ValueError("Cannot rollback committed trunk (branch 0).")
        page_list = self.branches.pop(branch_id)
        freed = 0
        for pid in page_list:
            p = self.pages[pid]
            p.refcount -= 1
            if p.refcount == 0:
                del self.pages[pid]
                freed += 1
        return freed

    def commit_branch(self, winning_branch_id: int, abort_siblings: List[int]) -> int:
        """Atomically promote winning speculative branch to trunk (0) and rollback siblings."""
        freed = 0
        for sib in abort_siblings:
            if sib in self.branches and sib != winning_branch_id:
                freed += self.rollback_branch(sib)

        # Decrement old trunk references
        old_trunk = self.branches[0]
        new_trunk = self.branches.pop(winning_branch_id)
        self.branches[0] = new_trunk
        for pid in old_trunk:
            p = self.pages[pid]
            p.refcount -= 1
            if p.refcount == 0:
                del self.pages[pid]
                freed += 1
        return freed

    def materialize_kv(self, branch_id: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """Reconstruct contiguous (K, V) tensors for exact FP64 attention verification."""
        Ks: List[np.ndarray] = []
        Vs: List[np.ndarray] = []
        for pid in self.branches[branch_id]:
            p = self.pages[pid]
            if p.used > 0:
                Ks.append(p.K[: p.used])
                Vs.append(p.V[: p.used])
        if not Ks:
            return (
                np.empty((0, self.d_head), dtype=np.float64),
                np.empty((0, self.d_head), dtype=np.float64),
            )
        return np.vstack(Ks), np.vstack(Vs)

    @property
    def live_pages(self) -> int:
        return len(self.pages)


def compare_cow_vs_deepcopy_memory(
    prefix_tokens: int = 4096,
    delta_tokens_per_branch: int = 128,
    branch_fanout: int = 4,
    page_size: int = 16,
) -> Dict[str, float]:
    """Exact page allocation comparison: CoW-KVBranch-Exact vs Dead End 3a (Eager-DeepCopy)."""
    prefix_pages = (prefix_tokens + page_size - 1) // page_size
    delta_pages = (delta_tokens_per_branch + page_size - 1) // page_size
    # CoW: trunk holds prefix_pages once; each of K branches allocates only delta_pages
    cow_extra_pages = branch_fanout * delta_pages
    cow_total_pages = prefix_pages + cow_extra_pages
    # Eager deep copy: each of K branches duplicates all prefix_pages + delta_pages
    deepcopy_extra_pages = branch_fanout * (prefix_pages + delta_pages)
    deepcopy_total_pages = prefix_pages + deepcopy_extra_pages
    return {
        "prefix_pages": float(prefix_pages),
        "delta_pages": float(delta_pages),
        "cow_extra_pages": float(cow_extra_pages),
        "deepcopy_extra_pages": float(deepcopy_extra_pages),
        "extra_memory_reduction_x": float(deepcopy_extra_pages) / float(max(cow_extra_pages, 1)),
        "total_memory_reduction_x": float(deepcopy_total_pages) / float(max(cow_total_pages, 1)),
    }


def run_kv_rollback_parity_and_corruption_test(
    prefix_tokens: int = 256,
    spec_tokens: int = 64,
    d_head: int = 64,
    page_size: int = 16,
    outlier_scale: float = 12.0,
    seed: int = 77,
) -> Dict[str, float]:
    """Verify 0.000e+00 FP64 attention parity on CoW rollback/commit vs Dead End 3b (InPlace)."""
    rng = np.random.default_rng(seed)
    K_pref = rng.standard_normal((prefix_tokens, d_head))
    V_pref = rng.standard_normal((prefix_tokens, d_head))
    if outlier_scale > 0.0:
        mask = rng.random(K_pref.shape) < 0.03
        K_pref = np.where(mask, np.sign(K_pref) * outlier_scale, K_pref)
        V_pref = np.where(mask, np.sign(V_pref) * outlier_scale, V_pref)

    q_probe = rng.standard_normal(d_head)
    ref_trunk_attn = exact_fp64_attention(q_probe, K_pref, V_pref)

    pool = CoWKVBranchPool(page_size=page_size, d_head=d_head)
    pool.append_tokens(0, K_pref, V_pref)
    pages_before = pool.live_pages

    # Fork 3 speculative branches, write different speculative tool/RAG tokens
    b1 = pool.fork_branch(0)
    b2 = pool.fork_branch(0)
    b3 = pool.fork_branch(0)
    K_s1, V_s1 = rng.standard_normal((spec_tokens, d_head)), rng.standard_normal((spec_tokens, d_head))
    K_s2, V_s2 = rng.standard_normal((spec_tokens, d_head)), rng.standard_normal((spec_tokens, d_head))
    K_s3, V_s3 = rng.standard_normal((spec_tokens, d_head)), rng.standard_normal((spec_tokens, d_head))
    pool.append_tokens(b1, K_s1, V_s1)
    pool.append_tokens(b2, K_s2, V_s2)
    pool.append_tokens(b3, K_s3, V_s3)

    # Case A: All 3 speculate wrong -> rollback all 3
    pool.rollback_branch(b1)
    pool.rollback_branch(b2)
    pool.rollback_branch(b3)
    pages_after_rollback = pool.live_pages
    K_rb, V_rb = pool.materialize_kv(0)
    rb_attn = exact_fp64_attention(q_probe, K_rb, V_rb)
    rollback_max_err = float(np.max(np.abs(rb_attn - ref_trunk_attn)))
    leaked_pages = pages_after_rollback - pages_before

    # Case B: Dead End 3b (InPlace mutation without rollback leaves stale K_s1, V_s1 in trunk)
    K_corrupt = np.vstack([K_pref, K_s1])
    V_corrupt = np.vstack([V_pref, V_s1])
    corrupt_attn = exact_fp64_attention(q_probe, K_corrupt, V_corrupt)
    inplace_corrupt_err = float(np.max(np.abs(corrupt_attn - ref_trunk_attn)))

    # Case C: Speculation hit -> commit winning branch b_win and abort sibling b_lose
    b_win = pool.fork_branch(0)
    b_lose = pool.fork_branch(0)
    pool.append_tokens(b_win, K_s2, V_s2)
    pool.append_tokens(b_lose, K_s3, V_s3)
    pool.commit_branch(b_win, [b_lose])
    K_com, V_com = pool.materialize_kv(0)
    ref_com_attn = exact_fp64_attention(q_probe, np.vstack([K_pref, K_s2]), np.vstack([V_pref, V_s2]))
    commit_max_err = float(np.max(np.abs(exact_fp64_attention(q_probe, K_com, V_com) - ref_com_attn)))
    expected_commit_pages = (prefix_tokens + spec_tokens + page_size - 1) // page_size
    commit_leaked_pages = pool.live_pages - expected_commit_pages

    return {
        "rollback_max_err": rollback_max_err,
        "commit_max_err": commit_max_err,
        "inplace_corrupt_err": inplace_corrupt_err,
        "leaked_pages_rollback": float(leaked_pages),
        "leaked_pages_commit": float(commit_leaked_pages),
        "prefix_page_copies": float(pool.total_page_copies),
    }
