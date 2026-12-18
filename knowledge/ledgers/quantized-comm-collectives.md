# Ledger: FP8/INT4 Quantized Collectives (`HR-EF-AllReduce`, `Asym-Q-A2A`, SHARP/NVSHMEM)
- **Directory:** `quantized-comm-collectives/`
- **Audit Section(s):** `Sec 4.6, 5.2`
- **Verification Contract:** `python3 quantized-comm-collectives/verify.py` (`PASS`)
- **Last Updated:** Loop 7 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`HR-EF-AllReduce` (Hadamard-Rotated Residual-EF Hierarchical 2D INT4/FP8)** | `[PROMISING]` | $O(1)$ (1 round) inter-node quantization; **11.94×–12.69×** lower MSE than unrotated Direct-INT4 and **266×–2080×** lower MSE than Hop-Ring-INT4 on $\pm 12\sigma$ outliers (`30.01–38.82 dB` SNR); **3.77×** IB traffic reduction (`4.0×` raw); **1.50×–1.61×** faster than Hier-2D-BF16 and **7.71×–8.59×** faster than Ring-BF16 at `256 MB`; EF conservation `1.07e-14` | Exact WHT (`<1e-13`) & EF conservation (`<1e-12`); lossy per-step wire quant | Dominates in bandwidth-bound multi-node regime ($M > M^* \approx 3.4\text{–}4.5\text{ MB}$); slower below $M^*$ |
| **`Asym-Q-A2A` (Adaptive Precision INT4/FP8-Had Dispatch + BF16 or FP8-E5M2+1%Outlier Combine)** | `[PROMISING]` | `INT4-Had + FP8-E5M2+1%BF16` cuts MoE A2A traffic **2.54×** (**2.02×** faster at $P=64, 32\text{ MB}$: `608.4 µs` vs. `1230.4 µs`) with **+7.05 dB** BulkSNR over `INT4-Sym` (`15.77` vs. `8.71 dB`); `INT4-Had + BF16` beats `Reversed-Asym` by **+6.61 dB** BulkSNR at identical `1.58×` bit budget; `FP8-E4M3-Had + BF16` reaches `31.40 dB` (+4.41 dB over `FP8-E4M3-Tensor-Sym`) | Lossy (quantified by SNR & BulkSNR vs. FP64 MoE reference) | Exploits post-RMSNorm Dispatch vs. unnormalized $\pm 12\sigma$ post-FFN Combine sensitivity asymmetry |
| **SHARP In-Network Reduction + NVSHMEM Zero-Copy (BF16 / FP8)** | `[PROMISING]` | Exact `1×` inter-node wire volume vs. Ring's $2(N-1)/N$ (`1.50×–1.94×` IB reduction at $P=32\text{–}256$); `SHARP+NVSHMEM-BF16` is **3.21×** faster than Hier-2D-BF16 at `64 KB, P=256` (`15.43 µs` vs. `49.57 µs`); `SHARP+NVSHMEM-FP8` hits `1466.3 µs` at `256 MB, P=256` (**1.63×** vs. Hier-2D-BF16) | Exact BF16 parity (for SHARP-BF16); lossy for SHARP-FP8 | Requires SHARP-capable IB switches; eliminates latency-bound tiny-message wall of software quant |
| **Naive Hop-by-Hop Re-Quantized Ring AllReduce (INT4)** | `[NOT PROMISING]` | $P-1$ sequential quantization rounds (`31–255` rounds) amplify variance $\ge 31\times$ and collapse SNR to **`5.64–6.00 dB`** at $P \ge 32$ (`266×–2080×` worse MSE than `HR-EF-AllReduce`) | Lossy (catastrophic drift) | Strictly dominated by $O(1)$-round hierarchical reduction for all $P \ge 32$ |
| **Quantized Collectives on Latency-Bound Tiny Messages ($M \le 256\text{ KB}$)** | `[NOT PROMISING]` | Net slowdown of **`0.73×–0.84×`** vs. uncompressed `Hier-2D-BF16` at `64 KB` (`34.83–58.85 µs` vs. `25.50–49.57 µs`) because `12 µs` quant/FWHT kernel overhead exceeds IB wire-time savings below $M^* = 3.42\text{–}4.47\text{ MB}$ | N/A (latency wall) | Use uncompressed `SHARP+NVSHMEM-BF16` or `Hier-2D-BF16` for all $M < M^*$ |
| **Symmetric INT4 / Per-Tensor FP8-E4M3 MoE All-to-All Combine** | `[NOT PROMISING]` | `INT4-Sym` collapses MoE BulkSNR to **`8.71 dB`** (overall `11.60 dB`); `Reversed-Asym (BF16+INT4)` collapses BulkSNR to **`9.58 dB`** as $\pm 12\sigma$ post-FFN channels crush bulk quantization resolution | Lossy (bulk-channel collapse) | Unnormalized post-SwiGLU Combine outputs enter the residual stream directly without LayerNorm |
| **Quantized INT4 AllReduce Without Error Feedback on Small/Biased Gradients** | `[NOT PROMISING]` | **Complete convergence stall:** retains **97.1%** of initial loss (`0.03115` vs. `0.03208`, **44.7×** worse than `HR-EF-INT4`'s `0.000698`) as sub-LSB bulk gradients round to exact zero | Lossy (biased truncation) | Fails whenever $|\nabla_{\text{bulk}}| < \frac{1}{2} \cdot \text{amax}/7$ under outlier-inflated scales |

## Reusable Verified Primitives (For Other Problems)
- **`HREFAllReduceState` & `block_fwht_rotate`/`block_fwht_inverse`**: Orthonormal ($<10^{-13}$ FP64) block Walsh-Hadamard ($B=32/64$) pre-rotation + exact telescoping per-node residual error feedback (`ef_sum_conservation_T` in `proofs.lean`, `1.07e-14` empirical parity) achieving $O(1)$ quantization rounds over IB (`quantized-comm-collectives/collectives.py`, `quantizers.py`).
- **`quantize_outlier_split` (`Asym-Q-A2A` Combine Primitive)**: Dynamic top-1% outlier-channel BF16 bypass + FP8-E5M2 bulk quantization cutting Combine bits nearly in half while preserving bulk-channel SNR (`quantized-comm-collectives/quantizers.py`).
- **`theoretical_crossover_bytes` ($M^*$ Gate)**: Closed-form crossover formula $M^* = \Delta\alpha_q / (b_{\text{base}} - b_{\text{quant}})$ (Lean 4 `latency_crossover_slowdown_iff`) to dispatch small messages ($M < M^*$) to uncompressed SHARP/BF16 and large messages ($M > M^*$) to `HR-EF-AllReduce` (`quantized-comm-collectives/topology.py`).
- **Lean 4.36.0 Core Proof Suite (`proofs.lean`)**: 5 zero-`sorry`, zero-axiom machine-checked theorems (`ef_sum_conservation_T`, `ring_hop_error_dominates_single_quant`, `ring_vs_sharp_volume_ratio`, `latency_crossover_slowdown_iff`, `asym_a2a_strict_pareto_dominance`) reusable by distributed-training and MoE routing labs.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Naive Hop-by-Hop Re-Quantized Ring AllReduce (dequantize, add, re-quantize to INT4 at every ring hop).
  - **`breaks_at`:** $P \ge 32$ ranks (`31–255` sequential quantization rounds), where accumulated error variance is proven $\ge 31\times$ single-quantization variance (`ring_hop_error_at_least_31x`) and empirical SNR collapses to `5.64–6.00 dB` on $\pm 12\sigma$ outliers (`266×–2080×` worse MSE than `HR-EF-AllReduce`).
  - **`salvage`:** Groupwise INT4 packing/unpacking kernels remain reusable when paired with $O(1)$-round direct-sum / hierarchical intra-node FP32 reduction.
  - **`closeness`:** Only tolerable for tiny ring sizes ($P \le 4$) on well-conditioned Gaussian tensors without outliers.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Applying Hadamard + INT4/FP8 quantized collectives uniformly across all message sizes including latency-bound small tensors.
  - **`breaks_at`:** $M < M^* = \Delta\alpha_q / (b_{\text{base}} - b_{\text{quant}}) \in [3.42, 4.47]\text{ MB}$ on Hierarchical 2D NVLink+IB (strictly slower for all $M \le 256\text{ KB}$, giving `0.73×–0.84×` net slowdown at `64 KB` as `12 µs` kernel overhead exceeds wire savings).
  - **`salvage`:** The exact crossover threshold $M^*$ serves as a runtime dispatch guard; kernel-fused NVSHMEM + SHARP-BF16 handles $M < M^*$ at `3.21×` speedup over `Hier-2D-BF16`.
  - **`closeness`:** Revived for smaller messages ($M \approx 256\text{ KB}$) only if quant/FWHT is fused into the preceding GEMM epilogue (`delta_alpha_q -> ~1 us`) or on low-bandwidth WAN links ($B \le 10\text{ Gbps}$).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Symmetric INT4 or per-tensor FP8-E4M3 quantization on both Dispatch and Combine phases of MoE All-to-All.
  - **`breaks_at`:** Unnormalized post-SwiGLU MoE Combine outputs with $\ge 1\%$ channels at $\pm 12\sigma$ outliers, collapsing BulkSNR to `8.71 dB` (`INT4-Sym`) and `9.58 dB` (`Reversed-Asym`) as outlier absmax scales crush bulk channels entering the residual stream.
  - **`salvage`:** Hadamard-INT4 remains highly effective on the **Dispatch** phase (post-RMSNorm bounded inputs); dynamic 1% outlier-channel BF16 separation (`Asym-Q-A2A-Outlier`) rescues Combine at `2.54×` total comm reduction.
  - **`closeness`:** Only viable if an additional post-FFN RMSNorm is inserted before Combine (changing model architecture) or outlier channels are suppressed below $3\sigma$.

- **`kind`:** `counterexample`
  - **`strategy`:** Quantized INT4 AllReduce without residual error feedback (`No-EF-INT4`) on late-training / small gradients with outlier channels.
  - **`breaks_at`:** Whenever bulk gradient magnitude falls below the outlier-inflated INT4 half-LSB ($|\nabla_{\text{bulk}}| < \frac{1}{2} \cdot \text{amax}/7 \approx 0.86$ under $\pm 12\sigma$ spikes), causing deterministic truncation to zero and retaining `97.1%` of initial loss (`0.03115` vs. `0.03208`).
  - **`salvage`:** Adding per-node residual error feedback (`HREFAllReduceState`) guarantees exact telescoping conservation (`1.07e-14`) and recovers full FP64 convergence (`0.000698` vs. `0.000695`).
  - **`closeness`:** Only avoids stall with stochastic rounding (which still suffers $\sim 12\times$ higher variance without Hadamard rotation) or when gradient signal exceeds $2\times$ LSB.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse block-64 FWHT + INT4 quantization directly into a single Triton/CUTLASS backward-GEMM epilogue to push $M^*$ from `3.4 MB` down below `512 KB`.
- [ ] Compose `HR-EF-AllReduce` with `SHARP-FP8` hardware switch reduction for combined `~4×–7.5×` effective inter-node bandwidth amplification at $P \ge 256$.
- [ ] Extend `Asym-Q-A2A-Outlier` with online EMA outlier-channel index caching so channel masks amortize across micro-batches without per-step `argpartition`.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.6:** `[Empirical Note — Promising]` `HR-EF-AllReduce` (intra-node NVLink FP32 + single-round block-64 WHT INT4 + per-node residual EF) achieves `O(1)` quantization rounds, `11.94×–12.69×` lower MSE than unrotated INT4 (`266×–2080×` vs. hop-by-hop Ring) on $\pm 12\sigma$ outliers, `3.77×` IB reduction, and exact EF conservation (`1.07e-14`, Lean 4 machine-checked) for $M > M^* \approx 3.4\text{–}4.5\text{ MB}$ (`quantized-comm-collectives/`).
- **Section 4.6:** `[Empirical Note — Not Promising / Falsified]` Naive hop-by-hop re-quantized Ring collapses SNR to `5.64–6.00 dB` at $P \ge 32$; quantized collectives suffer `0.73×–0.84×` net slowdown on tiny messages ($M \le 256\text{ KB} < M^*$, where `SHARP+NVSHMEM-BF16` wins `3.21×`); and No-EF INT4 stalls completely (`97.1%` initial loss retained) on sub-LSB gradients (`quantized-comm-collectives/`).
- **Section 5.2:** `[Empirical Note — Promising]` `Asym-Q-A2A` (`INT4-Had Dispatch + FP8-E5M2+1%BF16 Combine`) cuts MoE All-to-All traffic `2.54×` (`2.02×` faster at $P=64, 32\text{ MB}$) while beating symmetric INT4 by `+7.05 dB` BulkSNR (`15.77` vs. `8.71 dB`), mathematically proved Pareto-optimal in Lean 4 (`asym_a2a_strict_pareto_dominance`) whenever Combine sensitivity exceeds Dispatch sensitivity (`quantized-comm-collectives/`).
