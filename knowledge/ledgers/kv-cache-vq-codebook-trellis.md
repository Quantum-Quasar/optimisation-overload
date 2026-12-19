# Ledger: Vector-Quantized & Trellis-Coded Sub-2-Bit KV Cache
- **Directory:** `kv-cache-vq-codebook-trellis/`
- **Audit Section(s):** Wave 35 — Sub-2-Bit VQ/Trellis KV Cache & Fused Codebook-Lookup FlashAttention
- **Verification Contract:** `python3 kv-cache-vq-codebook-trellis/verify.py` (`PASS`) + `/usr/bin/lean kv-cache-vq-codebook-trellis/proofs.lean` (`PASS`, 10 theorems, 0 `sorry`) + `pytest -q kv-cache-vq-codebook-trellis/` (`PASS`)
- **Last Updated:** Wave 35 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Fused-PQ-LUT-FlashDecode`** (1.50-Bit PQ + Query-LUT + Value Histogram) | `[PROMISING]` | **1.50 b/elem** (**10.67x** vs FP16); `16.0 KB` SMEM codebook; **512x** fewer QK muls at $L=32\text{K}$; **4.96x** lower Key MSE (`0.1204` vs `0.5973`) & **2.33x** lower Attn RelErr vs Scalar INT2. | `4.22e-15` exact FP64 algebraic parity with explicit dequantization; 10 Lean 4 theorems. | Optimal for long-context decode ($L \ge 4\text{K}$) where codebook calibration is amortized. |
| **`Trellis-TCQ-Residual-KV`** (4-State Viterbi TCQ at 1.50 b/elem) | `[PROMISING]` | **1.50 b/elem** (`0.02 KB` register alphabet, zero calibration); **2.26x** lower Key MSE (`0.2643` vs `0.5973`), **1.75x** lower Attn RelErr, **75.0%** Needle Top-1 (vs 62.5% INT2). | Exact Viterbi DP + Lean 4 Bellman optimality theorem. | Optimal for calibration-free streaming decode; incurs $O(4d)$ Viterbi encoding during prefill. |
| **`Scalar-INT2-NoVQ-KV`** (Dead End D1: Memoryless 2.00-Bit Scalar Quant) | `[NOT PROMISING]` | Uses **33% more memory** (`2.00` vs `1.50` b/elem) yet suffers **4.96x** worse Key MSE (`0.5973`) and **2.33x** worse Attn RelErr (`1.1250`). | Exact uniform 2-bit scalar quantization. | Breaks under persistent KV channel outliers ($5\times$ amplitude) that collapse uniform bin resolution. |
| **`Unfused-LargeCodebook-VQ`** (Dead End D2: Full-Head $K_c=4096$ VQ) | `[NOT PROMISING]` | Codebook takes **1024.0 KB/head** (**4.49x** over `228 KB` GPU SMEM), causing HBM spills and **512x** more QK multiplications than Fused-PQ-LUT. | Exact SRAM byte accounting + Lean 4 Theorem 5. | Breaks at the 228 KB GPU SMEM wall; must factor into subspaces ($g=4, K_c=64$) to fit on-chip. |

## Reusable Verified Primitives (For Other Problems)
- **`Fused Query-Codebook SRAM LUT + Value Histogram Decode` (`fused_pq_lut_flash_decode`)**: Exact (`4.22e-15` FP64 parity) zero-QK-multiply attention decode kernel (`kv-cache-vq-codebook-trellis/simulator.py`, `value_histogram_exact_distributive` in `proofs.lean`).
- **`4-State Ungerboeck Viterbi TCQ Encoder` (`tcq_encode_decode_vector`)**: Calibration-free 1.50-bit/elem trellis quantizer with 8-level expanded alphabet beating 2.00-bit scalar quantization.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** `Scalar-INT2-NoVQ-KV` — apply memoryless per-token 2-bit uniform scalar quantization to KV caches.
  - **`breaks_at`:** Persistent $5\times$ KV channel outliers stretch the uniform min-max range across all 64 channels, driving Key MSE to `0.5973` (**4.96x worse** than 1.50-bit PQ) and Attention RelErr to `1.1250` (**2.33x worse**) despite spending 33% more HBM bits.
  - **`salvage`:** Per-channel (rather than per-token) scaling or rotating with Hadamard before scalar quantization can partially mitigate outliers, though it still lacks VQ/TCQ shaping gain.
  - **`closeness`:** Only competitive on strictly isotropic, outlier-free Gaussian vectors with zero cross-channel correlation.

- **`kind`:** `hardware_wall`
  - **`strategy`:** `Unfused-LargeCodebook-VQ` — use a single full-head ($d=128$) codebook with $K_c=4096$ centroids and dequantize keys in HBM before FlashAttention.
  - **`breaks_at`:** Codebook footprint is $4096 \times 128 \times 2\text{ B} = 1024\text{ KB}$ per head, exceeding H100/B200 `228 KB` SMEM by **4.49x** and forcing HBM spills plus all $4.19\text{M}$ QK multiplications at $L=32\text{K}$.
  - **`salvage`:** Factorizing the codebook into $d/g = 32$ independent 4-dim subspaces with $K_c=64$ shrinks the codebook $64\times$ to `16.0 KB` (`Fused-PQ-LUT-FlashDecode`).
  - **`closeness`:** Only feasible on specialized SRAM-rich wafer-scale chips with $>2\text{ MB}$ local SRAM per attention head.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Fused-PQ-LUT-FlashDecode` with online streaming codebook updates (EMA k-means) for out-of-distribution long contexts ($L > 128\text{K}$).
- [ ] Combine 4-state TCQ with Hadamard pre-rotation for zero-calibration 1.25-bit KV compression.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 35 / Sub-2-Bit VQ & Trellis KV Cache:** `[Empirical Note — Promising]` `Fused-PQ-LUT-FlashDecode` and `Trellis-TCQ-Residual-KV` (`kv-cache-vq-codebook-trellis/`) compress KV cache to **1.50 bits/elem** (`10.67x` vs FP16), cutting Key MSE by **4.96x / 2.26x** and Attention RelErr by **2.33x / 1.75x** vs 2.00-bit Scalar INT2, with `4.22e-15` fused LUT parity, `16 KB` SMEM fit, and `512x` fewer QK multiplications at $L=32\text{K}$ (10 Lean 4.36.0 theorems).
- **Wave 35 / Sub-2-Bit VQ & Trellis KV Cache:** `[Empirical Note — Not Promising / Falsified]` Memoryless Scalar INT2 spends 33% more HBM yet fails under persistent KV outliers (`0.5973` MSE), and unfused $K_c=4096$ full-head VQ spills `1024 KB > 228 KB` SMEM.
