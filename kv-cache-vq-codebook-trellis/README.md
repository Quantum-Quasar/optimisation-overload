# Vector-Quantized & Trellis-Coded Sub-2-Bit KV Cache (`kv-cache-vq-codebook-trellis`)

## Problem Statement
Long-context LLM decoding ($L = 32\text{K}$+) is HBM-bandwidth-bound by reading KV cache. Scalar INT2 ($2.00$ bits/elem) degrades severely under persistent KV channel outliers, while naive large-codebook VQ ($K_c = 4096$) spills out of GPU shared memory ($228\text{ KB}$).

## Algorithms Tested
- **Novel Algorithm 1 (`Fused-PQ-LUT-FlashDecode`):** Sub-2-bit Product Quantization (`1.50 bits/elem`, $g=4, K_c=64$, `16 KB` SMEM codebook) with precomputed query-codebook SRAM LUT (0 per-token QK multiplications) and histogram-aggregated Value decode.
- **Novel Algorithm 2 (`Trellis-TCQ-Residual-KV`):** 4-state Ungerboeck Viterbi Trellis-Coded Quantization (`1.50 bits/elem`: 1 bit/elem trellis + 0.5 bit/elem per-16-elem scale) with 8-level expanded alphabet.
- **Dead End D1 (`Scalar-INT2-NoVQ-KV`):** Memoryless per-token uniform 2-bit scalar quantization (`2.00 bits/elem`).
- **Dead End D2 (`Unfused-LargeCodebook-VQ`):** Full-head $K_c = 4096$ codebook (`1024 KB > 228 KB` SMEM) with explicit HBM dequantization.

## Headline Results ($L=512, d=64$, 16-query outlier workload; Roofline at $L=32\text{K}, d=128$)
| Method | Bits/Elem | Key MSE | Attn RelErr | Needle Top-1 | Codebook KB | Fits 228 KB SMEM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fused-PQ-LUT-FlashDecode` | **1.50** | **0.1204** | **0.4834** | 68.8% | **16.0 KB** | Yes |
| `Trellis-TCQ-Residual-KV` | **1.50** | **0.2643** | **0.6443** | **75.0%** | **0.02 KB** | Yes |
| `Scalar-INT2-NoVQ-KV` (D1) | 2.00 | 0.5973 | 1.1250 | 62.5% | 0.0 KB | Yes |
| `Unfused-LargeCodebook-VQ` (D2) | 1.50 | — | — | — | 1024.0 KB | **No (Spills HBM)** |

- **Exact FP64 Parity:** `Fused-PQ-LUT-FlashDecode` matches explicit dequantized attention to **`4.22e-15`** while cutting QK multiplications by **`512x`** at $L=32\text{K}$ and HBM traffic by **`10.67x`** vs FP16.
- Both 1.50-bit methods beat 2.00-bit Scalar INT2 (`4.96x` and `2.26x` lower Key MSE; `2.33x` and `1.75x` lower Attention RelErr).

## Reproduction
```bash
/usr/bin/lean kv-cache-vq-codebook-trellis/proofs.lean
python3 kv-cache-vq-codebook-trellis/verify.py
pytest -q kv-cache-vq-codebook-trellis/
```
