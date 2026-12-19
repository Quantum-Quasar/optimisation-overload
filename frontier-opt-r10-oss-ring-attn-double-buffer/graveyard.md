# Graveyard: `[NOT PROMISING]` Regimes & Failure Modes

This graveyard documents the concrete memory, load-balance, and numerical failure modes eliminated by Striped Double-Buffered Ring Attention.

---

## 1. `[NOT PROMISING]` Naive AllGather-KV Sequence Parallelism (`O(S)` Memory OOM)
- **Mechanism:** Every rank holds $Q_r \in \mathbb{R}^{(S/P) \times d}$, executes `AllGather(K, V)` to materialize the full $K, V \in \mathbb{R}^{S \times d}$ locally, and runs standard FlashAttention.
- **Why it breaks (`breaks_at`):** Peak per-rank KV memory scales as $\mathcal{O}(S \cdot d)$ — completely defeating sequence parallelism's memory goal as context length $S \to 1\text{M}+$ tokens (OOMs as soon as `2 * S * d * n_layers` exceeds single-GPU HBM). Furthermore, the `AllGather` collective sits on the critical path before attention compute can start.
- **Measured comparison (Lean 4 Theorem 11: `kv_shard < P * kv_shard`):** Ring Attention stores only `2 * (S/P) * d` KV floats per rank (`4x` smaller at $P=4$, `8x` smaller at $P=8$) while overlapping KV movement with compute.

## 2. `[NOT PROMISING]` Contiguous Causal Ring Attention (~2x Straggler Imbalance)
- **Mechanism:** Assigns contiguous sequence slices `[r*B .. (r+1)*B)` to rank `r` and skips strictly upper-triangular causal blocks (`kv_id > r`).
- **Why it breaks (`breaks_at`):** Rank `0` executes only `1` active causal block (triangular diagonal) and sits idle for `P - 1` ring steps, while rank `P - 1` must execute all `P` blocks. Because ring steps synchronize on the slowest rank, total compute time scales with `max_rank = P` instead of `avg_rank = (P + 1)/2` — wasting nearly **50% of cluster FLOPs** (formalized in Lean 4 Theorem 12: `2 * P^2 = 2 * sumOneTo P + P * (P - 1)`).
- **Measured failure:**
  - $P = 4, S = 1024$: `1.749x` load imbalance; `3.50` wall-clock units vs Striped Ring's `2.01` (**`1.74x` slower**).
  - $P = 8, S = 1024$: `1.874x` load imbalance; `7.50` wall-clock units vs Striped Ring's `4.03` (**`1.86x` slower**).

## 3. `[NOT PROMISING]` Naive Un-Stabilized `exp(QK^T / sqrt(d))` Ring Accumulation
- **Mechanism:** Accumulates raw `sum_blk exp(scores_blk)` and `sum_blk exp(scores_blk) @ V_blk` across ring steps without tracking a per-row running maximum $m_i$ (Log-Sum-Exp stabilization).
- **Why it breaks (`breaks_at`):** Under realistic or unscaled attention logits reaching $+50$ to $+100$ (or FP16/BF16 where `exp(11.1) > 65504` overflows immediately, and FP32 where `exp(88.7) = +inf`), raw `exp(scores)` overflows to `Inf` and produces `Inf / Inf = NaN` in the normalized output.
- **Fix:** Maintaining per-row `(m_acc, l_acc, o_acc)` with exact associative rescaling `alpha = exp(m_old - m_new)` (Lean 4 Theorems 4–8) guarantees `< 1e-11` FP64 accuracy with zero `NaN`/`Inf` even when logits span `±50`.

## 4. `[NOT PROMISING]` Serialized `Send/Recv` + Local Compute (No Double Buffering)
- **Mechanism:** Allocates a single KV receive buffer per rank, forcing each ring step to finish local FlashAttention before issuing blocking `Send/Recv` for the next KV shard.
- **Why it breaks (`breaks_at`):** Exposes 100% of ring communication latency: `T_total = P * (T_comp + T_comm)` instead of `P * max(T_comp, T_comm)` (Lean 4 Theorems 9–10). In the compute-bound regime (`T_comp = 1.0, T_comm = 0.45`), serialized execution is **`1.89x–1.90x` slower** than double-buffered async ring overlap.
