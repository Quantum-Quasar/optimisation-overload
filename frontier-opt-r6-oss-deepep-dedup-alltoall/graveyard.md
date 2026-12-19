# Graveyard — Rejected & Failed MoE All-to-All Dispatch/Combine Designs

Each entry below documents a concrete naive design evaluated against **DeepEP Two-Level Node-Deduplicated RDMA+NVLink Dispatch & Combine** on an 8-node × 8-GPU (64-GPU) Hopper cluster (`E = 256`, `k = 8`, `H = 7168`, BF16, `B_ib = 50 GB/s`, `B_nvlink = 450 GB/s`).

---

## 1. `[NOT PROMISING]` Naive Flat GPU-to-GPU All-to-All (No Node-Level Deduplication)

- **Design:** Send each token directly over inter-node InfiniBand/RDMA to every remote GPU holding one of its top-`k` experts, and return every remote expert's output directly over IB to the source rank.
- **Why it fails:** Whenever multiple top-`k` experts land on different GPUs inside the *same* remote node, flat All-to-All transmits redundant copies of the exact same token over the slow `50 GB/s` IB rail while leaving the `450 GB/s` intra-node NVLink fabric (`9×` faster) completely idle.
- **Quantitative `breaks_at` threshold:** Breaks whenever `E_shared_node >= 2` (formally proved in `proofs.lean`: `strict_ib_savings_on_shared_node`). Under DeepSeek-V3 `M = 4` node-limited routing (`k = 8`), flat All-to-All sends **`6.423`** IB messages/token vs DeepEP's **`3.180`** (**`2.02×`** wasted IB bandwidth; `954.9 µs` vs `586.1 µs`). Under `M = 2` routing, flat wastes **`3.38×`** IB bandwidth (`5.884` vs `1.739` sends/token; `875.8 µs` vs `365.9 µs`).

---

## 2. `[NOT PROMISING]` Unconditional All-Node Broadcast (Metadata-Free Scale-Out)

- **Design:** Eliminate DeepEP's `notify` warp metadata exchange (`hybrid_dispatch.cuh`) by unconditionally broadcasting every token once to all `N - 1` remote nodes over IB, letting each remote node discard unneeded tokens locally.
- **Why it fails:** While it avoids the `notify` barrier and caps sends at `N - 1`, it sends tokens to nodes that hold **zero** selected experts for that token. As cluster scale-out `N` grows or node-limited routing `M < N` is enabled, IB traffic explodes linearly with `N - 1` instead of `min(k, M)`.
- **Quantitative `breaks_at` threshold:** Breaks whenever `d_avg < N - 1` (which occurs immediately at `N = 8, k = 8` even under uniform routing: `7.0` vs `4.629` = **`1.51×`** inflation). Under `M = 4`, broadcast inflates IB traffic by **`2.20×`** (`7.000` vs `3.180` sends/tok). Under `M = 2`, broadcast inflates IB traffic by **`4.03×`** (`7.000` vs `1.739` sends/tok) — actually **worse than naive flat All-to-All** (`5.884` sends/tok)!

---

## 3. `[NOT PROMISING]` Dispatch-Only Node Deduplication (No Intra-Node Combine Pre-Reduction)

- **Design:** Deduplicate tokens over IB during forward `dispatch` (1 copy per remote node + NVLink fan-out), but omit intra-node NVLink pre-reduction during `combine` (`hybrid_combine.cuh`), instead returning every individual remote expert's weighted output directly over IB to the source rank.
- **Why it fails:** MoE communication is symmetric across `dispatch` and `combine` (and in BF16/FP8-dispatch + BF16-combine, combine actually carries *equal or 2× more* bytes per message than dispatch!). Leaving combine flat caps total bidirectional IB traffic reduction at `2 * R / (R + 1) < 2.0×` regardless of how high dispatch deduplication `R` is.
- **Quantitative `breaks_at` threshold:** Breaks as soon as dispatch dedup exceeds `1.5×`. On `M = 4`, omitting combine pre-reduction slashes total IB reduction from **`2.02×`** down to **`1.34×`**. On `M = 2`, it destroys more than half of the savings — collapsing total IB reduction from **`3.38×`** down to **`1.54×`**.

---

## 4. `[NOT PROMISING]` Hierarchical Two-Level Forwarding on PCIe-Only (No-NVLink) Nodes

- **Design:** Deploy DeepEP's two-level RDMA-then-intra-node forwarding unconditionally on commodity clusters where GPUs inside a node communicate over PCIe Gen4/Gen5 (`~32 GB/s` effective P2P) rather than NVLink (`450–900 GB/s`), paired with `400 Gbps` (`50 GB/s`) NDR IB NICs.
- **Why it fails:** As proved in `proofs.lean` (`nvlink_ib_latency_dominance`), two-level forwarding strictly beats flat RDMA if and only if `B_intra / B_ib > k / (k - d)`. When `B_intra = 32 GB/s < B_ib = 50 GB/s`, the intra-node fan-out hop is *slower* than the inter-node IB rail it tries to offload, turning deduplication into a severe latency regression.
- **Quantitative `breaks_at` threshold:** Breaks whenever `B_nvlink / B_ib <= k / (k - d)` (for `M = 4`, `k = 8, d ≈ 3.18`, requires `B_intra / B_ib > 1.66`, i.e., `B_intra > 83 GB/s`). On a PCIe-only node (`B_intra = 32 GB/s`, `B_ib = 50 GB/s`, ratio `0.64×`), two-level forwarding degrades `M = 4` latency from **`954.9 µs`** to **`1956.0 µs`** (**`0.49×`** slowdown — over `2×` slower than flat direct RDMA!).
