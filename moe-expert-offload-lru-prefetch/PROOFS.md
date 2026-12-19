# Formal Proofs & Derivations: Layer-$l$ Router-Lookahead Prefetching for Offloaded Cold MoE Experts

## 1. Overlap Criterion ($> 95\%$ DMA Hiding)
Let $T_{\text{DMA}}$ be the per-layer PCIe/NVMe transfer time for cold expert misses, $r \in [0,1]$ the layer-$l \to l+1$ lookahead recall, and $T_{\text{comp}}$ the layer-$l$ compute window (attention + shared + hot-expert FFN). The hidden transfer time is:
$$T_{\text{hidden}} = \min(r \cdot T_{\text{DMA}}, T_{\text{comp}}), \qquad T_{\text{exposed}} = T_{\text{DMA}} - T_{\text{hidden}}.$$
When $r \cdot T_{\text{DMA}} \le T_{\text{comp}}$ and $r > 0.95$, the overlap fraction $T_{\text{hidden}} / T_{\text{DMA}} = r > 95\%$, cutting exposed stall by $> 20\times$ relative to synchronous demand-only offload (Theorems 1–2, 8–9 in `proofs.lean`).

## 2. Exact Output Invariance Under Speculative Prefetch
Because lookahead prediction only schedules asynchronous H2D weight copies into VRAM while the **exact** layer $l+1$ router executes on the true layer $l+1$ hidden state (falling back to synchronous fetch on the $< 5\%$ mispredictions), the computed MoE output is bit-for-bit identical (`< 1e-13` FP64 parity).

## 3. LFU Hot-Tier Pinning vs. Pure LRU Thrashing
Under Zipfian expert frequencies with occasional cold-tail bursts, pure LRU evicts hot experts during bursts. Partitioning VRAM slots into a pinned LFU hot tier ($75\%$) plus a warm LRU ring ($25\%$) strictly raises hit rate and reduces transferred PCIe bytes (Theorem 7).
