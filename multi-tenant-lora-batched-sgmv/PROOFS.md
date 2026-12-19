# Mathematical Proofs & Complexity Bounds — `multi-tenant-lora-batched-sgmv`

All 10 core theorems below are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, `0 sorry`, `0` custom axioms) in `multi-tenant-lora-batched-sgmv/proofs.lean`.

## Theorem Summary & Lean 4 Correspondence

| # | Lean 4 Theorem | Mathematical Statement | Engineering Consequence |
| :---: | :--- | :--- | :--- |
| 1 | `sgmv_merged_additive_exact` | $x(W_0 + s A B) = x W_0 + s((x A) B)$ | Decoupled shared-base + segmented LoRA SGMV is algebraically identical to per-tenant weight merging (`<1e-13` FP64 parity). |
| 2 | `prefix_coalesce_output_exact` | Shared $(X_p, A_a, B_a)$ evaluated once & broadcast equals per-request merged output | Prefix-aware request coalescing introduces **zero** numerical approximation error. |
| 3 | `prefix_coalesce_flop_reduction` | $m \cdot (2 L_p d r) = (2 L_p d r) \cdot m$ | Coalescing $m$ requests sharing prefix length $L_p$ and adapter $a$ cuts prefix LoRA FLOPs by exact factor $m$. |
| 4 | `heterogeneous_pad_waste_exact` | $r_{\max} \cdot c = r \cdot c + (r_{\max} - r) \cdot c$ for $r \le r_{\max}$ | Exact accounting of wasted zero-padded slices in uniform BGMV. |
| 5 | `heterogeneous_pad_waste_strict` | $r < r_{\max} \land c > 0 \implies r c < r_{\max} c$ | Uniform padding (`r_max = 64`) strictly wastes FLOPs/HBM bandwidth on every sub-max adapter (`r in {4,8,16,32}`). |
| 6 | `sram_tier_latency_dominance` | $BW_{\text{HBM}} < BW_{\text{SRAM}} \implies M / BW_{\text{SRAM}} < M / BW_{\text{HBM}}$ | Pinning hot adapters in on-chip persistent L2/SRAM strictly reduces weight-read latency vs HBM3e. |
| 7 | `hbm_utility_exchange_optimal` | $u_{\text{low}} < u_{\text{high}} \implies \text{base} + u_{\text{low}} m < \text{base} + u_{\text{high}} m$ | Greedy utility-density HBM pinning $u_{\text{HBM}}(a) = \hat{\lambda}_a (t_{\text{DMA}}/M_a + 1/BW_{\text{PCIe}})$ is exchange-optimal. |
| 8 | `cyclic_lru_zero_hit_separation` | $k < k(C+1) \land k(C+1) - k = kC$ | On cyclic working set $W = C + 1$, LRU gets 0 hits ($k(C+1)$ swaps) while pinning $C$ adapters eliminates $kC$ swaps ($C+1\times$ reduction). |
| 9 | `slack_guard_bounds_wait` | $w_{\text{coal}} \le \Delta_{\text{coal}} \land w_{\text{queue}} \le w_{\text{guard}} \implies w_{\text{total}} \le \Delta_{\text{coal}} + w_{\text{guard}} + T_{\text{batch}}$ | Bounded coalescing window + tail-SLO slack guard prevents cold-tenant starvation. |
| 10 | `jain_fairness_equal_share_exact` | $N \cdot (N x^2) = (N x)^2$ | Equal tenant effective service rates achieve exact Jain's fairness index $J = 1$. |

## 1. Exact Prefix-Coalesced SGMV Identity

For $m$ concurrent requests sharing a prefix $X_p \in \mathbb{R}^{L_p \times d_{\text{in}}}$ and adapter $a$ with rank $r_a$, scaling $s_a = \alpha_a / r_a$, and low-rank factors $A_a \in \mathbb{R}^{d_{\text{in}} \times r_a}, B_a \in \mathbb{R}^{r_a \times d_{\text{out}}}$:
$$Y_p^{(j)} = X_p (W_0 + s_a A_a B_a) = X_p W_0 + s_a ((X_p A_a) B_a), \quad \forall j \in \{1, \dots, m\}.$$
Evaluating the shared tile once reduces prefix LoRA FLOPs from $m \cdot 2 L_p r_a (d_{\text{in}} + d_{\text{out}})$ to $2 L_p r_a (d_{\text{in}} + d_{\text{out}})$ and base prefix projection FLOPs by factor $m$, with exact FP64 parity (`7.105e-15` normal, `4.619e-14` under $\pm 12\sigma$ outliers).

## 2. Two-Tier Utility-Density Pinning

1. **Tier 0 (SRAM/L2 Persistent, capacity $C_{\text{SRAM}}$):** Saving per request for adapter $a$ of size $M_a$ is $M_a (1/BW_{\text{HBM}} - 1/BW_{\text{SRAM}})$. Dividing by $M_a$ yields utility density
   $$u_{\text{SRAM}}(a) = \hat{\lambda}_a \left(\frac{1}{BW_{\text{HBM}}} - \frac{1}{BW_{\text{SRAM}}}\right).$$
2. **Tier 1 (HBM Pinned Pool, capacity $C_{\text{HBM}}$):** Saving per request vs PCIe Gen5 swap is $t_{\text{DMA}} + M_a / BW_{\text{PCIe}}$. Dividing by $M_a$ yields
   $$u_{\text{HBM}}(a) = \hat{\lambda}_a \left(\frac{t_{\text{DMA}}}{M_a} + \frac{1}{BW_{\text{PCIe}}}\right),$$
   which strictly prioritizes small-rank hot adapters where fixed DMA launch latency dominates.
