# Mathematical Proofs & Hardware Derivations: `dynamic-token-merging-vit-video/`

All 10 core structural, exactness, and hardware-alignment theorems are also machine-checked in pure Lean 4.36.0 core (`proofs.lean`, `Init` only, 0 `sorry`, 0 custom axioms).

---

## 1. Exact Log-Size Proportional Attention Mass Preservation

Let $\{1, \dots, N\}$ be partitioned into $M$ disjoint token clusters $C_1, \dots, C_M$ with cluster sizes $s_m = |C_m| \ge 1$ ($\sum_{m=1}^M s_m = N$, Lean Theorem 1) and centroids $\bar{k}_m = \frac{1}{s_m}\sum_{j \in C_m} k_j$, $\bar{v}_m = \frac{1}{s_m}\sum_{j \in C_m} v_j$.

**Theorem 1 (Exact Duplicate Equivalence; Lean Theorem 2):**
Whenever tokens inside each cluster $C_m$ are identical ($k_j = \bar{k}_m$, $v_j = \bar{v}_m$ for all $j \in C_m$), adding $\log s_m$ to the scaled dot-product attention logit yields **bit-exact mathematical identity** to full unmerged attention:
$$\tilde{\alpha}_m(q) = \frac{\exp\bigl(q^\top \bar{k}_m / \sqrt{d} + \log s_m\bigr)}{\sum_{r=1}^M \exp\bigl(q^\top \bar{k}_r / \sqrt{d} + \log s_r\bigr)} = \frac{s_m \exp(q^\top \bar{k}_m / \sqrt{d})}{\sum_{r=1}^M s_r \exp(q^\top \bar{k}_r / \sqrt{d})} = \sum_{j \in C_m} \alpha_j^{\text{full}}(q),$$
and therefore $\sum_{m=1}^M \tilde{\alpha}_m(q) \bar{v}_m = \sum_{j=1}^N \alpha_j^{\text{full}}(q) v_j$.
- **Empirically verified:** `7.772e-16` max output error and `1.601e-16` max TVD (`< 1e-13`) at `3.37x` compression (`512 -> 152` tokens).
- **Counterexample for Unweighted ToMe (`Unweighted-ToMe-NoLogSize`):** Omitting $\log s_m$ replaces $s_m w_m$ with $w_m$, strictly under-weighting cluster $C_m$ by $(s_m - 1) w_m$ (Lean Theorem 2). At $s_m = 16$ static frames, this inflates TVD from `1.601e-16` to `0.5930` and output relative L2 to `0.9116`.

**Proposition 2 ($\epsilon$-Cluster Lipschitz Stability):**
If $\|k_j - \bar{k}_m\|_2 \le \epsilon$ for all $j \in C_m$, then each logit perturbation is bounded by $|\delta_j| \le \|q\|_2 \epsilon / \sqrt{d}$, so the total variation distance between full attention (aggregated over clusters) and $\log s_m$-biased merged attention satisfies:
$$\operatorname{TVD}\bigl(\tilde{\alpha}(q), \alpha^{\text{full}}_{\text{agg}}(q)\bigr) \le \frac{\|q\|_2 \epsilon}{\sqrt{d}}.$$

---

## 2. Tile-Quantized Ragged Packing & Warp Occupancy (Lean Theorems 3, 4, 7, 9)

For Tensor Core FlashAttention tile size $T = 64$ and GPU warp size $W = 32$:
1. **Zero Partial-Tile Tail Waste (Theorem 3 & 4):** Quantizing each clip's surviving token count $N'_b$ to an exact multiple of $T = 64$ guarantees $N'_b \bmod 64 = 0$ and $N'_b \bmod 32 = 0$, eliminating partial-tile tail warps (`100.0%` active warp lane occupancy).
2. **Zero Padding Waste via `cu_seqlens` (Theorems 6 & 7):** Packing variable-length clips contiguously into a flat ragged buffer `[sum_b N'_b, d]` indexed by `cu_seqlens[0..B]` incurs **0 pad tokens**. By contrast, dense zero-padding to $N_{\max} = \max_b N'_b$ inflates any clip with $N'_b \le N_{\max} / r$ by $\ge r^2$ quadratic FLOPs (Theorem 6). On a heterogeneous 8-clip 32K batch (`keep_ratios` `0.18..0.88`), dense padding wastes `73.1%` of Tensor Core FLOPs (`3.71x` slower).
3. **Coalesced HBM Access vs Scattered Gather/Scatter (Theorem 9):** Contiguous ragged packing issues `1` coalesced 128 B cache-line transaction per warp, whereas unaligned indirect gather/scatter issues `2.80x` cache-line transactions and drops effective warp efficiency to `47.9%` (`2.31x` slower than `WarpAligned-MassPreserving-ToMe`).

---

## 3. Motion-Gated Spatiotemporal Partitioning (Lean Theorems 5, 8, 10)

Partitioning an $F \times P$ video into foreground patches ($\Delta_{f,p} = \|k_{f,p} - k_{f-1,p}\|_2 \ge \tau_{\text{motion}}$, kept 100% intact) and static background patches ($\Delta_{f,p} < \tau_{\text{motion}}$, merged into temporal tubes of length up to $F$, then split minimally to snap $M \bmod 64 = 0$ without ever dropping a foreground token):
- Conserves total represented token mass $\sum_m s_m = F \cdot P$ (Theorem 8).
- Compresses static background by up to $F\times$ (Theorem 10) and quadratic attention FLOPs by $(N / M)^2$ (Theorem 5).
- On a 32-frame, 64-patch video (`2,048 -> 448` tokens, `T = 64` aligned), achieves `100.0%` foreground recall, `4.57x` token / `20.90x` attention FLOP reduction, and `2.35e-7` foreground attention relative L2 error vs `1.0284` for uniform temporal pooling (`4.38M x` lower error).
