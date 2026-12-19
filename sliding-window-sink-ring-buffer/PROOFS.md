# Mathematical Proofs: Circular Ring-Buffer KV Allocation for Sliding-Window + Attention-Sink Layers

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Sink-Pinned Ring Indexing Invariants
Let $S \ge 0$ be the number of attention-sink tokens and $W > 0$ be the sliding window width. For decode step $t \ge S$, the physical slot is:
$$\text{slot}(t) = S + ((t - S) \bmod W)$$
- **Bounds & Sink Disjointness (`ring_slot_in_bounds`, `ring_slot_disjoint_from_sink`):** Because $0 \le (t - S) \bmod W < W$, we have $S \le \text{slot}(t) < S + W$. Thus no steady-state write ever overwrites pinned sink slots $[0, S)$ or escapes $[0, S + W)$.
- **Active-Window Injectivity (`ring_slot_injective_within_window`):** For any two tokens $S \le t_1 < t_2 < t_1 + W$, $0 < (t_2 - S) - (t_1 - S) < W$, so $(t_1 - S) \not\equiv (t_2 - S) \pmod W$. Hence all $W$ active window tokens occupy pairwise distinct physical slots.

## 2. Exact Two-Segment Contiguous Online-Softmax Equivalence
Because RoPE is a relative-position orthogonal transformation ($\langle R_t q, R_j k \rangle = \langle R_{t-j} q, k \rangle$), storing absolute-rotated keys $R_j k_j$ in physical ring slots requires **zero re-rotation** when other slots are overwritten.
Furthermore, softmax attention is permutation-invariant over the key-value multiset. Partitioning the ring at the oldest-slot pointer `head = (ring_pos + 1) & (W - 1)` into three contiguous slices $[0, S)$, $[S + \text{head}, S + W)$, and $[S, S + \text{head})$ covers all $S + W$ active tokens with zero overlap (`two_segment_partition_sum`) and merges via exact online softmax:
$$m = \max(m_1, m_2), \quad \ell = e^{m_1 - m}\ell_1 + e^{m_2 - m}\ell_2, \quad O = \frac{e^{m_1 - m}\ell_1 O_1 + e^{m_2 - m}\ell_2 O_2}{\ell}.$$

## 3. Complexity & Traffic Separation vs. Dead Ends
- **Zero-Copy Ring vs. Shift-Copy (`ring_zero_copy_bytes`, `shift_copy_strictly_worse`, `shift_total_tokens_copied`):** `SplitRing-SinkWindow-KV` and `PowerOfTwo-Bitmask-RingFlash` incur $0$ copy bytes per step, whereas contiguous `memmove` shifts $W - 1$ tokens per step ($2(W-1)B_{\text{tok}}$ HBM bytes/step, $O(T \cdot W)$ total).
- **Bounded $O(W)$ Footprint vs. Unbounded Masked KV (`unbounded_memory_exceeds_ring`, `concrete_128k_footprint_ratio`):** Footprint is fixed at $(S+W) B_{\text{tok}}$ independent of $T$, giving $>15\times$ memory reduction at $T = 131{,}072, W = 8192, S = 8$.
