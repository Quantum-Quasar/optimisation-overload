# Multi-Head Latent Attention (MLA) Matrix Absorption (`frontier-opt-r2-oss-flashmla-absorb-gemm`)

Exact algebraic extraction, FP64 parity verification, H800 roofline analysis, and pure Lean 4 formalization of **MLA Matrix Absorption** from [`deepseek-ai/FlashMLA`](https://github.com/deepseek-ai/FlashMLA) (`docs/20250422-new-kernel-deep-dive.md` & `flash_mla/flash_mla_interface.py`).

## Technical Overview

In Multi-Head Latent Attention (DeepSeek-V3/R1/V4 & FlashMLA), each token's KV state is compressed into a single shared latent vector $c_{\text{KV}} \in \mathbb{R}^{d_c}$ (`d_c = 512`) plus a shared decoupled RoPE key $k_r \in \mathbb{R}^{d_r}$ (`d_r = 64`), shared across all $H = 128$ query heads (`h_k = 1`). Instead of decompressing $K = c_{\text{KV}} W_{UK}^\top$ and $V = c_{\text{KV}} W_{UV}^\top$ at decode time, **Matrix Absorption** exploits bilinear associativity:
$$Q_h (c_{\text{KV}} W_{UK,h}^\top)^\top = (Q_h W_{UK,h})\, c_{\text{KV}}^\top, \qquad (A_h (c_{\text{KV}} W_{UV,h}^\top)) W_{O,h} = (A_h c_{\text{KV}})\,(W_{UV,h}^\top W_{O,h})$$
eliminating **100% of K/V decompression GEMMs** (`O(S)` → `O(1)` projection cost), cutting KV HBM traffic by **98.24% (`56.9x`)**, and lifting decode arithmetic intensity from **`1.2` to `242.0 FLOPs/byte`** (turning H800 decode compute-bound).

## Lean 4 Theorem Inventory (`proofs.lean`)

Verified with pure Lean 4 `Init` only (0 external libraries, 0 `sorry`, 0 custom axioms):

1. `sumRange_swap` — Finite-sum Fubini transposition over `Int`.
2. `mla_key_absorption_exact` — Exact bilinear Key Absorption identity: $Q \cdot (C W_{UK}^\top)^\top = (Q W_{UK}) \cdot C^\top$.
3. `mla_value_output_absorption_exact` — Exact Value-Output Absorption identity: $(A (C W_{UV})) W_O = (A C)(W_{UV} W_O)$.
4. `kv_cache_compression_strict` — Strict KV HBM compression whenever $d_c < 2 H d_h$.
5. `kv_cache_over_93pct_reduction` — Formal $\ge 93.75\%$ (`15/16`) KV HBM reduction whenever $16 d_c \le 2 H d_h$.
6. `absorbed_mla_decode_flop_dominance` — Absorbed MLA strictly beats Decompressed MLA in decode FLOPs whenever $S > d_h \ge 2$.
7. `absorbed_mla_eliminates_kv_decompression` — Exact $(S - 1) \cdot 4 H d_c d_h$ projection FLOP savings.
8. `prefill_decompressed_dominates_absorbed` — At full prefill ($S_q = S$) with $d_h < d_c$, Decompressed MLA strictly beats Absorbed MLA.
9. `absorbed_mla_arithmetic_intensity_boost` — Decode AI scales as $2 H S_q$, crossing the GPU ridge point once $2 H S_q \ge \text{ridge}$.

## Verified Benchmark Metrics (`sim.py`, `H=128, d_h=128, d_c=512, d_r=64`, H800 SXM5)

### Exact FP64 Numerical Parity
- **Max Attention Score Error:** `3.553e-15` (`< 1e-12`)
- **Max Output Error (NoPE):** `1.510e-14` (`< 1e-12`)
- **Max Output Error (+Decoupled RoPE):** `6.395e-14` (`< 1e-12`)
- **Decode FLOP Crossover:** $S^* = 1.01$ tokens (`s_q = 1`), $S^* = 4.10$ tokens (`MTP s_q = 4`)

### Decode Sweep (`s_q = 1`, BF16)

| Seq Len `S` | MHA KV → MLA KV | KV Reduction | Decomp → Absorb FLOPs | AI (MHA → Absorb) | Absorb Lat (vs MHA / vs Decomp) |
|---:|---|---:|---|---:|---:|
| 64 | 4.0 MB → 0.07 MB | -98.24% (56.9x) | 2.2G → 0.05G (41.9x) | 1.2 → 696.9 F/B | 10.0 us (0.12x / 1.0x) |
| 512 | 32.0 MB → 0.56 MB | -98.24% (56.9x) | 17.2G → 0.18G (97.8x) | 1.2 → 298.7 F/B | 10.2 us (0.98x / 2.0x) |
| 4,096 | 256.0 MB → 4.50 MB | -98.24% (56.9x) | 137.8G → 1.17G (117.3x) | 1.2 → 248.9 F/B | 11.4 us (7.01x / 13.9x) |
| 16,384 | 1024.0 MB → 18.00 MB | -98.24% (56.9x) | 551.1G → 4.60G (119.9x) | 1.2 → 243.6 F/B | 15.7 us (20.48x / 40.7x) |
| 65,536 | 4096.0 MB → 72.00 MB | -98.24% (56.9x) | 2204.4G → 18.29G (120.5x) | 1.2 → 242.2 F/B | 32.6 us (39.38x / 78.3x) |
| **131,072** | **8192.0 MB → 144.00 MB** | **-98.24% (56.9x)** | **4408.8G → 36.54G (120.7x)** | **1.2 → 242.0 F/B** | **55.1 us (46.55x / 92.5x)** |

### Prefill Inversion (`S = 4096, S_q = 4096`)
- **Decompressed MLA:** `1.51 TFLOPs` vs **Absorbed MLA:** `4.81 TFLOPs` (**3.18x more expensive** in absorbed mode).

## Reproduction Commands

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
