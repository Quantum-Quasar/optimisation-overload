# Ledger: Million-Token Prefill Chunked Context Parallelism (CP)
- **Directory:** `million-token-prefill-chunk-cp/`
- **Audit Section(s):** `Section 4.1`, `Section 4.2.4`
- **Verification Contract:** `python3 million-token-prefill-chunk-cp/verify.py` (`PASS`)
- **Last Updated:** Wave 23 / 7-Loop Extension 6 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`PrefixAware-ZigZag-ChunkCP`** (Dynamic Uncached-Suffix $2\cdot CP$ Zig-Zag) | `[PROMISING]` | Exact `1.000000x` causal balance across $0\%\text{–}80\%$ prefix hits; **2.69x** TTFT speedup over Static Global Zig-Zag at $L=1\text{M}, CP=8, \rho=80\%$ (`41.17s` vs `110.80s`, `70.0%` vs `26.0%` MFU); **1.875x–1.984x** over Contiguous at $\rho=0\%$. | Yes (`1.055e-15` FP64, `5.662e-07` FP32) | Compute-optimal intra-node ($CP \le 8$, NVLink 5.0); multi-node 1D IB Ring still requires $C \ge 126\text{K}$ at $CP=32$ to hide 400G IB comm. |
| **`Hier2D-PrefixZigZag-ChunkCP`** (2D NVLink-Ulysses $\times$ IB-PrefixAware-ZigZag + Adaptive Pass-KV/Pass-Q) | `[PROMISING]` | Exact `1.000000x` balance, `1x` KV HBM (`21.5 GB/GPU` at $L=4\text{M}, CP=64$ vs Ulysses `171.8 GB` OOM), `8x` lower IB overlap chunk threshold (`126K -> 15.75K`), **3.82x** faster than 1D Ring at $L=2\text{M}, CP=32, C=32\text{K}$ (`69.9%` vs `18.3%` MFU), **6.02x** faster than static 2D Pass-KV at $C=2\text{K}, \rho=50\%$ (`69.6%` vs `11.6%` MFU), **236.3x** faster than 1D Ring at $C=512$. | Yes (`1.055e-15` FP64, `5.662e-07` FP32) | Requires $U \le H_{\text{KV}}$ ($U=8$ for GQA-8) and $C$ divisible by $2R$; Pass-Q Stationary-KV activates automatically when $P_m / C_m > 8.125$. |
| **`Contiguous-ChunkCP`** (Contiguous Rank Splitting) | `[NOT PROMISING]` | Exact `(2 - 1/CP)x` straggler imbalance (`1.875x` at $CP=8$ to `1.984x` at $CP=64$), idling up to `49.6%` of GPU cycles (`214.46s` vs `114.38s` at $L=1\text{M}, CP=8, \rho=0\%$). | Yes (`1.055e-15` FP64) | Causal attention triangle concentrates work on rank $CP - 1$. |
| **`Static-Global-ZigZag`** (Prefix-Blind Global Zig-Zag) | `[NOT PROMISING]` | Asymptotic imbalance $1 / (1 - \rho^2)$: `1.292x–1.323x` at $\rho=50\%$, `2.214x–2.268x` at $\rho=75\%$ (50% ranks idle), `2.691x–2.767x` at $\rho=80\%$ (60% ranks idle); **zero TTFT speedup** past $\rho=50\%$ on compute-bound $CP=8$ (`110.80s` stuck, `26.0%` MFU). | Yes (`1.055e-15` FP64) | Skipping cached prefix blocks breaks global $r \leftrightarrow (2p - 1 - r)$ pairing symmetry. |
| **`Tiny-Chunk-CP32`** ($C \le 512$ over 1D $CP=32$ IB Ring) | `[NOT PROMISING]` | At $L=1\text{M}, \rho=50\%, CP=32, C=512$: `5,137.3s` TTFT (`0.3%` MFU), `98.4%` exposed IB comm, `20.32s` pure $\alpha$-latency (`40.63s` at $C=256$, `0.1%` MFU). | Yes (`1.055e-15` FP64) | $q_{\text{loc}} = 16 \ll q^*_{\text{IB}} = 3,937.5$ re-streams full KV cache $1,024\times$ over IB and explodes $\alpha$-latency. |
| **`Pure-Ulysses-GQA8`** ($CP > H_{\text{KV}} = 8$) | `[NOT PROMISING]` | Forces $\lceil CP / 8 \rceil\times$ KV replication ($2\times/4\times/8\times$ at $CP=16/32/64$), pinning 4M-token KV HBM at `171.8 GB/GPU` (**OOM** on B200-192GB across all $CP \in \{16, 32, 64\}$). | Yes (head-exact) | Head divisibility ceiling $CP \le H_{\text{KV}}$ breaks multi-node GQA-8 scaling. |

## Reusable Verified Primitives (For Other Problems)
- **`PrefixAware-ZigZag-ChunkCP` Exact Balance Identity (`proofs.lean:zigzag_exact_causal_balance`)**: Pairing micro-blocks $r$ and $2p - 1 - r$ of size $b = C_m / (2p)$ within any uncached chunk starting at arbitrary prefix offset $P_m$ yields exact rank-invariant doubled work $4 b P_m + 4 p b^2 + 2 b$ (`1.000000x` balance for all $\rho \in [0, 1)$).
- **Static Global Zig-Zag Prefix Imbalance Law (`proofs.lean:static_zigzag_prefix_imbalance_50pct`, `static_zigzag_prefix_imbalance_75pct`)**: Exact closed-form bound showing prefix-blind Zig-Zag degrades as $I(\rho) \to \frac{1}{1 - \rho^2}$ with $(2\rho - 1)p$ completely idle ranks for $\rho > 0.5$.
- **Adaptive Pass-KV / Pass-Q Stationary-KV Crossover (`exact_chunk_cp_attn.py`, `proofs.lean:tiny_chunk_alpha_latency_and_adaptive_pass_q`)**: Switching inter-node ring direction from Pass-KV to Stationary-KV Pass-Q whenever $P_m / C_m > b_{QO} / b_{\text{KV}}$ (`8.125` for GQA-8 BF16) preserves exact online-softmax parity (`1.055e-15` FP64) while cutting inter-node IB traffic by up to $24.6\times$ at high prefix-hit rates and small chunks.
- **2D Hierarchical $U$-Fold Overlap Reduction (`proofs.lean:hierarchical_2d_chunk_threshold_reduction`)**: Combining intra-node NVLink Ulysses ($U \le H_{\text{KV}}$) with inter-node IB Ring cuts the minimum chunk size $C^*$ to hide IB comm by an exact factor of $U$ while preserving exact $1\times$ KV HBM footprint (`hierarchical_2d_zero_kv_replication`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** `Contiguous-ChunkCP` — splitting causal prefill tokens contiguously across $CP$ ranks.
  - **`breaks_at`:** Any $CP \ge 2$ with large uncached chunks ($\rho = 0\%$); imbalance hits exact $2 - 1/CP$ (`1.875x` at $CP=8$, `1.984x` at $CP=64$), idling up to `49.6%` of GPU cycles.
  - **`salvage`:** Online-softmax ring reduction kernel (`_online_softmax_update`) is bit-exact and reused directly inside `PrefixAware-ZigZag-ChunkCP`.
  - **`closeness`:** Only approaches balance when $P_m \gg C_m$ (deep late chunks where the rectangular prefix term $b P_m$ dwarfs the intra-chunk causal triangle $r b^2$).
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Static-Global-ZigZag` — partitioning full $[0, L)$ into $2\cdot CP$ static Zig-Zag blocks and skipping cached prefix $[0, \rho L)$ without re-sharding.
  - **`breaks_at`:** Prefix cache hit rate $\rho \ge 50\%$ (`1.292x–1.323x` imbalance at $\rho=50\%$, `2.214x–2.268x` with 50% idle ranks at $\rho=75\%$, `2.691x–2.767x` with 60% idle ranks at $\rho=80\%$), giving zero TTFT gain past $\rho = 50\%$ when compute-bound.
  - **`salvage`:** Exact `1.000x` balance still holds strictly at $\rho = 0\%$ (cold cache); the $r \leftrightarrow (2p - 1 - r)$ pairing idea is salvaged by applying it dynamically per uncached chunk in `PrefixAware-ZigZag-ChunkCP`.
  - **`closeness`:** Only viable for cold-cache ($\rho \approx 0\%$) training or single-turn prefill without KV prefix reuse.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Tiny-Chunk-CP32` — running tiny prefill chunks ($C \le 512$) over 1D multi-node Pass-KV Ring ($CP = 32$, 400G IB).
  - **`breaks_at`:** $C \le 512$ at $CP = 32$ ($q_{\text{loc}} \le 16 \ll q^*_{\text{IB}} = 3,937.5$ tokens/rank), causing `98.4%` exposed IB comm, `20.32s–40.63s` pure $\alpha$-latency, and `0.1%–0.3%` MFU (`5,137s–10,272s` TTFT at $L=1\text{M}, \rho=50\%$).
  - **`salvage`:** Exact overlap condition $q_{\text{loc}} \ge q^*_{\text{BW}} + q^*_{\text{lat}}$ guides minimum chunk sizing; switching to 2D Hierarchical Adaptive Pass-Q (`Hier2D-PrefixZigZag-ChunkCP`) recovers `69.1%` MFU even at $C = 512$.
  - **`closeness`:** Requires either $C \ge 126\text{K}$ for 1D 400G IB Ring or switching to Stationary-KV Pass-Q + 2D NVLink-Ulysses.
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Pure-Ulysses-GQA8` — 1D head-parallel Ulysses All-to-All across $CP > H_{\text{KV}} = 8$ GPUs.
  - **`breaks_at`:** $CP > H_{\text{KV}} = 8$ forces $\lceil CP / 8 \rceil\times$ KV replication ($2\times/4\times/8\times$ at $CP=16/32/64$), pinning per-GPU KV HBM at $L=4\text{M}$ to `171.8 GB > 152 GB` available on B200-192GB (**OOM** regardless of adding more GPUs).
  - **`salvage`:** Intra-node Ulysses at $U = 8 \le H_{\text{KV}}$ over NVLink 5.0 has zero KV replication and `< 0.3%` overhead, forming the inner axis of `Hier2D-PrefixZigZag-ChunkCP`.
  - **`closeness`:** Works cleanly for $CP \le H_{\text{KV}}$ (single-node 8× B200) or MHA models with $H_{\text{KV}} \ge CP$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Hier2D-PrefixZigZag-ChunkCP` to DeepSeek-V3/MLA compressed KV latents ($b_{\text{KV}} = 1,152\text{ B/tok}$) where the Pass-Q crossover shifts to $P_m / C_m > 28.9$.
- [ ] Compose `Hier2D-PrefixZigZag-ChunkCP` with disaggregated Prefill-Decode routing (`disaggregated-pd-routing/`) to co-optimize chunk size $C_m$ against decode ITL SLOs under mixed 1M–4M + short-prompt traffic.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.1 / 4.2.4:** `[Empirical Note — Promising]` `PrefixAware-ZigZag-ChunkCP` and `Hier2D-PrefixZigZag-ChunkCP` (2D NVLink-Ulysses $\times$ IB-PrefixAware-ZigZag Ring with Adaptive Pass-KV/Pass-Q switching) restore exact `1.000x` causal load balance across 0%–80% prefix cache hits, cut IB overlap chunk thresholds by `8x`, avoid Ulysses's 4M-token GQA-8 HBM OOM (`21.5 GB` vs `171.8 GB`), and deliver `2.69x–6.02x` TTFT speedups (`69.6%–70.0%` MFU) on 8×–64× B200 (`million-token-prefill-chunk-cp/`, 9 Lean 4 theorems verified).
- **Section 4.1 / 4.2.4:** `[Empirical Note — Not Promising / Falsified]` Static Global Zig-Zag breaks under 50%–80% prefix caching ($I(\rho) \to 1/(1-\rho^2)$, up to `2.77x` imbalance and 60% idle GPUs), Contiguous splitting hits `(2 - 1/CP)x` imbalance, tiny chunks $C \le 512$ over 1D $CP=32$ IB Ring collapse to `0.3%` MFU (`20.3s` $\alpha$-latency), and Pure Ulysses OOMs B200-192GB at 4M tokens for $CP > H_{\text{KV}} = 8$ (`million-token-prefill-chunk-cp/`).
