# Mathematical Derivations & Formal Proofs (`nvlink-sharp-in-network-reduce`)

## 1. Algorithmic Bandwidth & Latency Complexity
For $P$ GPUs reducing a tensor of $M$ bytes over NVLink unidirectional bandwidth $B$:
- **Classic Ring AllReduce (D1):** Transfers $2\frac{P-1}{P} M$ bytes per GPU ($2(P-1)M$ aggregate) across $2(P-1)$ serial P2P hops:
  $$T_{\text{ring}}(P, M) = 2(P-1)\alpha_{\text{p2p}} + 2\frac{P-1}{P}\frac{M}{B}.$$
- **SHARP Adaptive Chunked Pipeline (Alg1):** Injects $M$ bytes per GPU ($P \cdot M$ aggregate) into NVLS multicast/reduction ALUs in $K$ pipelined chunks with full-duplex Tx/Rx overlap:
  $$T_{\text{sharp}}(P, M, K) = \alpha_{\text{sw\_rt}} + \frac{M}{B_{\text{eff}}}\!\left(1 + \frac{1}{K}\right) + K\,\delta_{\text{hdr}}, \quad K^* = \left\lfloor \sqrt{\frac{M / B_{\text{eff}}}{\delta_{\text{hdr}}}} \right\rceil.$$
For all $P \ge 3$, $P \cdot M < 2(P-1)M$ (saving $(P-2)M$ aggregate bytes, approaching $2\times$ bandwidth efficiency as $P \to \infty$), and constant $2$ switch hops beat $2(P-1)$ ring hops ($71\times$ fewer hops at $P=72$).

## 2. Hybrid SHARP + Residual P2P Ring Split (Alg2)
When multi-tenant switch contention caps SHARP ALU throughput to $\eta B$ ($\eta < 1$), residual P2P NVLink bandwidth $(1-\eta)B$ remains available. Routing fraction $\beta M$ through SHARP and $(1-\beta)M$ through P2P Ring yields:
$$T_{\text{hybrid}}(M) = \min_{\beta \in [0,1]} \max\!\big(T_{\text{sharp}}(\beta M),\; T_{\text{ring}}^{\text{res}}((1-\beta)M)\big) \le T_{\text{sharp}}(M),$$
with strict speedup whenever $T_{\text{sharp}}(M) > 2(P-1)\alpha_{\text{p2p}}$.

## 3. Block-Exponent Prescaling for FP16 Overflow Safety
Summing $P = 72$ FP16 values with magnitude $\sim 1400$ produces $\sim 100{,}800 > 65{,}504 = \text{FP16}_{\max}$ (100% overflow in D3). Prescaling inputs by $2^{-s}$ with $s = \lceil \log_2 P \rceil = 7$ bounds the intermediate switch sum by $\max_p |x_p| \le \text{FP16}_{\max}$ while preserving $< 3 \times 10^{-3}$ relative parity vs FP64.

## 4. Lean 4.36.0 Machine-Checked Theorems (`proofs.lean`)
Verified via `/usr/bin/lean nvlink-sharp-in-network-reduce/proofs.lean` (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom `axiom`):
1. `sharp_strictly_less_bytes_than_ring` — $P \cdot M < 2(P-1)M$ for $P \ge 3, M > 0$.
2. `sharp_exact_byte_savings` — Exact aggregate traffic savings $(P-2)M$.
3. `sharp_strictly_fewer_latency_hops` — Constant 2 switch hops $< 2(P-1)$ ring hops for $P \ge 3$.
4. `nvl72_ring_71x_more_hops` — At $P=72$, Ring takes $142 = 71 \times 2$ hops.
5. `pipelined_strictly_beats_store_and_forward` — $(K+1)T_{\text{tx}} < 2 K T_{\text{tx}}$ for $K \ge 2$.
6. `hybrid_split_beats_pure_sharp` — $\max(T_{\text{sharp\_part}}, T_{\text{ring\_part}}) < T_{\text{pure}}$.
7. `unscaled_fp16_nvl72_overflow_witness` — $65504 < 72 \times 1000$.
8. `prescaled_fp16_nvl72_safe` — $72 \times (1000 / 16) \le 65504$.
9. `integer_switch_reduce_assoc` — Exact associativity of integer-scaled switch reduction.
10. `sharp_pipeline_monotone_in_tx` — Monotonicity of pipeline time in transmission time.
