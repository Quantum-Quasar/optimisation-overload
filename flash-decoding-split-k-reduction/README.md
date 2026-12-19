# `flash-decoding-split-k-reduction`

**Wave 74 — FlashDecoding Split-K Partition Count & Log-Sum-Exp Reduction Overhead Optimization**

## Problem Statement
During autoregressive LLM decode with small batch sizes ($B \in \{1, 2, 4\}$) and GQA ($H_{kv} = 8$), standard FlashAttention (`P = 1`) launches only $B \cdot H_{kv}$ CTAs (`6.1%` SM utilization on H100's 132 SMs at $B=1$). FlashDecoding splits the KV sequence into $P$ partitions and reduces partial outputs via Stage-2 log-sum-exp (LSE). However, naive max-granularity splitting ($P = L / B_c = 512..2048$) inflates Stage-2 scratchpad HBM traffic by `31x–228x` and slows decode by `1.7x–3.2x`, while unstabilized $\exp(m_p)$ reduction overflows to `NaN` in FP32.

## Novel Algorithms
1. **`Wave-Quantized-SplitK-Selector` (Alg 1):** Searches wave-aligned partition counts $P = \lfloor k \cdot S / (B \cdot H_{kv}) \rfloor$ to eliminate tail-wave bubbles across $S$ SMs while minimizing total two-stage latency $T_1(P) + T_2(P)$.
2. **`Tree-LSE-Fused-Epilogue-Reduction` (Alg 2):** Pairs wave-quantized $P^*$ with an $O(\log_2 P)$ pairwise tree online log-sum-exp reduction and fused epilogue launch, maintaining exact `< 1e-13` FP64 parity and `0` FP32 NaNs even at extreme logits (`+120`).

## Headline Verified Results
- **Exact FP64 Parity & Stability:** `0.00e+00` max abs error (`< 1e-13` gate) under high-dynamic-range logits; on FP32 `+120` logits, D3 produces `64/64` `NaN`s while Alg 2 has `0` `NaN`s.
- **H100 B=1 Hkv=8 32K:** Alg 2 (`P=16`, `97.0%` SM util, `47.3 us`, `0.53 MB`) is `14.1x` faster than D1 (`664.7 us`, `6.1%` util) and `2.64x` faster than D2 (`124.7 us`, `32x` larger scratchpad).
- **H100 B=1 Hkv=8 128K:** Alg 2 (`P=33`, `100.0%` SM util, `169.7 us`, `1.10 MB`) is `15.6x` faster than D1 (`2647.9 us`) and `2.79x` faster than D2 (`473.6 us`, `62x` larger scratchpad).
- **B200 B=2 Hkv=8 128K (148 SMs):** Alg 2 (`P=9`, `97.3%` SM util, `143.8 us`, `0.60 MB`) is `8.7x` faster than D1 (`1245.2 us`) and `3.16x` faster than D2 (`454.7 us`, `228x` larger scratchpad).
- **Lean 4.36.0 Proofs:** `10` theorems verified (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## Reproduction
```bash
/usr/bin/lean flash-decoding-split-k-reduction/proofs.lean
python3 flash-decoding-split-k-reduction/verify.py
pytest -q flash-decoding-split-k-reduction/
```
