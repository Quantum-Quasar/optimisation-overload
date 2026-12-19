# Processing-in-Memory (`HBM-PIM` / `AiM`) GEMV Offload vs GPU Tensor Cores (`pim-hbm-gemv-offload`, Wave 21)

## Problem Statement
Low-batch LLM decode (`Y = X W^T`, $M = K = 8192$) is strictly external-HBM-pin bandwidth bound on H100 (`3.35 TB/s`, ridge point `295` tokens) and B200 (`8.0 TB/s`, ridge point `281` tokens). Bank-level Processing-in-Memory (`HBM-PIM` / `AiM`) places MAC units adjacent to DRAM banks, unlocking **`4×–8×` higher internal bank bandwidth** (`6×` nominal: `20.1 TB/s` on H100-HBM3, `48.0 TB/s` on B200-HBM3e), **but** DRAM-process MACs have far lower peak compute (`53.6–96.0 TFLOPS`) and tight HBM stack thermal budgets (`20 W/stack`).

This lab derives and verifies the exact batch-size crossover:
$$B^*_{\text{PIM}} = \frac{b_w \cdot P_{\text{PIM}}}{2 \cdot \text{BW}_{\text{ext}}}$$
quantifies bank-striping vs cross-bank reduction traffic, validates FP64 GEMV parity (`<1e-13`), and evaluates `HybPIM-BatchRouter` across H100 and B200 in both FP16 ($b_w = 2$ B) and INT4 W4A16 ($b_w = 0.5$ B).

---

## Methods Compared
1. **Pure GPU HBM3/HBM3e Tensor Cores:** Standard H100-SXM5 (`3.35 TB/s`, `989 TFLOPS`) and B200-SXM (`8.0 TB/s`, `2250 TFLOPS`).
2. **Naive All-Batch PIM Offload:** Routes all decode batches and prefill to bank-striped PIM regardless of $B^*_{\text{PIM}}$.
3. **Naive Un-Striped (K-Split) PIM Layout:** Column-partitions $K$ across $R = 16$ banks, forcing full $(B \times M)$ FP32 partial-sum transfers over external HBM pins.
4. **Novel `HybPIM-BatchRouter`:** Row-partitioned (output-stationary) bank-striped FP16/INT4 PIM offload strictly for memory-bound decode $B \le B^*_{\text{PIM}}$ within the HBM stack thermal power envelope, with zero-copy fallback to GPU Tensor Cores for prefill ($L \ge 128$), $B > B^*_{\text{PIM}}$, or thermal headroom violations.

---

## Headline Quantitative Results ($8192 \times 8192$ Llama-3-70B Linear Projection)

### Exact Analytical vs Empirical Crossover $B^*_{\text{PIM}}$
| Accelerator + PIM | Precision ($b_w$) | Analytical $B^*_{\text{PIM}}$ | Empirical $B^*_{\text{PIM}}$ | $B=1$ Router Speedup | $L=128$ Naive PIM Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **H100-SXM5 + HBM3-PIM (`6×` BW)** | FP16 (`2.0 B`) | `16.0` | **`16`** | **`5.33×`** (`42.07 -> 7.89 µs`) | **`0.13×`** (`7.46×` slower) |
| **H100-SXM5 + HBM3-PIM (`6×` BW)** | INT4 (`0.5 B`) | `4.0` | **`4`** | **`3.24×`** (`12.03 -> 3.71 µs`) | **`0.06×`** (`16.67×` slower) |
| **B200-SXM + HBM3e-PIM (`6×` BW)** | FP16 (`2.0 B`) | `12.0` | **`12`** | **`4.69×`** (`18.78 -> 4.00 µs`) | **`0.11×`** (`9.36×` slower) |
| **B200-SXM + HBM3e-PIM (`6×` BW)** | INT4 (`0.5 B`) | `3.0` | **`3`** | **`2.79×`** | **`0.05×`** (`20.0×` slower) |

### H100-SXM5 FP16 Batch Sweep (`8192 × 8192`)
| Batch $B$ | Pure GPU (µs) | Striped PIM (µs) | Un-Striped PIM (µs) | `HybPIM-BatchRouter` (µs) | Striped Speedup | Un-Striped Speedup | Router Speedup | PIM Power (W) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `42.07` | `7.89` | `13.71` | **`7.89`** | `5.33×` | `3.07×` | **`5.33×`** | `56.6` |
| `4` | `42.10` | `11.26` | `20.38` | **`11.26`** | `3.74×` | `2.07×` | **`3.74×`** | `80.9` |
| `8` | `42.14` | `21.31` | `39.55` | **`21.31`** | `1.98×` | `1.07×` | **`1.98×`** | `80.9` |
| `12` | `42.18` | `31.37` | `58.73` | **`31.37`** | `1.34×` | **`0.72×`** | **`1.34×`** | `80.9` |
| `16` ($B^*$) | `42.22` | `41.42` | `77.90` | **`41.42`** | `1.02×` | **`0.54×`** | **`1.02×`** | `80.9` |
| `32` | `42.38` | `81.64` | `154.61` | **`42.38`** | **`0.52×`** | `0.27×` | **`1.00×`** | `80.9` |
| `128` (Prefill) | `43.32` | `322.97` | `614.82` | **`43.32`** | **`0.13×`** | `0.07×` | **`1.00×`** | `80.9` |
| `512` (Prefill) | `71.48` | `1288.29` | `2455.68` | **`71.48`** | **`0.06×`** | `0.03×` | **`1.00×`** | `80.9` |

- **Exact GEMV FP64 Parity (`gemv_parity.py`):** `0.00e+00` FP16 bank-striped relative L2 error and `5.06e-16` INT4 (W4A16, G=32) bank-striped relative L2 error vs dense `X @ W.T`.
- **Un-Striped Traffic Wall:** K-split across $R=16$ banks inflates external HBM pin traffic **`11.33×`** (`139,264` vs `12,288` bytes at $B=8, M=256, K=512$).
- **Thermal Power Gating:** Under `50%` stack thermal headroom (`71.0 W` cap on H100), `HybPIM-BatchRouter` keeps $B=1$ (`56.6 W`) on PIM (`5.33×`) and falls back zero-copy to GPU Tensor Cores at $B \ge 4$ (`80.9 W > 71.0 W`).

---

## Machine-Checked Lean 4 Proofs (`proofs.lean`)
`proofs.lean` formalizes **8 pure Lean 4.37.1 `Init` theorems** (`0` `sorry`, `0` `import Mathlib`, `0` custom `axiom`s):
1. `pim_bw_speedup_ceiling`: Idealized memory-bound speedup equals `alpha = bw_int / bw_ext`.
2. `pim_speedup_with_overhead_le_alpha`: Non-negative broadcast/readback overhead preserves the `alpha` ceiling.
3. `batch_crossover_exact_inequality`: `2 * B * bwExt ≤ bwWeight * pPim ↔ B ≤ (bwWeight * pPim) / (2 * bwExt)`.
4. `pim_regression_past_crossover`: Strict regression past $B^*_{\text{PIM}}$.
5. `unstriped_reduction_traffic_blowup`: `outBytes < R * outBytes` for $R \ge 2$.
6. `hybrid_router_dominance`: `min tPim tGpu ≤ tPim ∧ min tPim tGpu ≤ tGpu`.
7. `hybrid_router_strict_regime_split`: Strict win in decode (`tPim < tGpu`) and exact match in prefill (`tGpu ≤ tPim`).
8. `thermal_power_envelope_feasibility`: `pDram + k * pCh ≤ pCap ↔ k ≤ (pCap - pDram) / pCh`.

---

## Exact Reproduction Commands
```bash
$HOME/.elan/bin/lean pim-hbm-gemv-offload/proofs.lean
python3 pim-hbm-gemv-offload/verify.py
python3 -m pytest pim-hbm-gemv-offload/
```
