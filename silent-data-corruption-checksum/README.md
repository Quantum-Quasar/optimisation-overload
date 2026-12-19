# `silent-data-corruption-checksum`

**Lightweight Algorithm-Based Fault Tolerance (ABFT) Checksums for FP8/BF16 GEMM and Attention** on 10K–100K GPU clusters to detect Silent Data Corruption (SDC) at `<0.5%` FLOP overhead vs Dual Modular Redundancy (`100%` overhead).

## Problem Statement

At 10K–100K GPU scale (`1.5e-5` SDC/GPU-hour $\implies 3.6$–$36$ Tensor Core SDCs per day), unprotected training silently corrupts weights and triggers multi-hour cluster-wide checkpoint rollbacks, while full Dual Modular Redundancy (DMR) permanently burns `50%` of the cluster (`100%` FLOP tax). Naive unweighted all-ones ABFT ($e = [1, \dots, 1]$) is blind to opposite-sign paired corruptions (`+delta, -delta`), and static tight thresholds (`tau = 1e-2`) trigger `100%` false positives on clean FP8 E4M3 and BF16 GEMMs.

## Novel Method: `RandWeight-ABFT-Guard`

`RandWeight-ABFT-Guard` (`guards.py`) combines:
1. **Rademacher / Prime-Modulated Randomized Checksum Vectors ($r = 3$) in FP32:** Evaluates $W C$ vs $(W A) B$ in FP32 with bounded distinct weights $W_{ri} \in \{\pm 1, \pm 1.25, \pm 1.375, \pm 1.625, \pm 1.75\}$ (`0.220%` FLOP overhead at $4096^3$ GEMM, avoiding both opposite-sign cancellation and low-precision overflow).
2. **Coherence-Aware Adaptive Higham Rounding Tolerance $\tau_{\text{err}}$:** Scales per-column tolerance by exact round-to-nearest RMS quantization error $u_{\text{prec}} / \sqrt{12}$, operand norms, and row coherence (handling both zero-mean GEMMs and non-negative softmax Attention $O = P V$) with $6.5\sigma$ safety factor (`0.0%` clean FPR).
3. **Inline NaN/Inf Sentinel + Single-Step Recompute:** Catches NaN/Inf and numerical spikes at the GEMM/Attention boundary before corrupting optimizer state.

## Headline Quantitative Results (Deterministic `seed = 42`)

- **Exact FP64 ABFT Identity:** $\|W(AB) - (WA)B\|_\infty = 1.705 \times 10^{-13}$ (`< 1e-11`).
- **FLOP Overhead at $4096^3$ GEMM:** `0.220%` (`r = 3`) vs DMR `100.0%` (**455x lower overhead**).

### 1. FP8 E4M3 & BF16 GEMM + BF16 Attention SDC Detection

| Kernel / Precision | Guard | Bit-Flip TPR | Paired-Cancel TPR | NaN/Inf TPR | Tile-Burst TPR | Clean FPR | Overhead ($4096^3$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 E4M3 GEMM | `unprotected` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000% |
| FP8 E4M3 GEMM | `dmr` | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 100.000% |
| FP8 E4M3 GEMM | `naive_unweighted` | 100.0% | **0.0%** | 100.0% | 100.0% | 0.0% | 0.073% |
| FP8 E4M3 GEMM | `static_tight_abft` | 100.0% | 100.0% | 100.0% | 100.0% | **100.0%** | 0.220% |
| **FP8 E4M3 GEMM** | **`randweight_abft`** | **100.0%** | **99.0%** | **100.0%** | **100.0%** | **0.0%** | **0.220%** |
| **BF16 GEMM** | **`randweight_abft`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **0.220%** |
| **BF16 Attention** | **`randweight_abft`** | **100.0%** | **100.0%** | — | — | **0.0%** | **<0.5%** |

### 2. 10K–100K GPU Cluster Goodput (30-Day Frontier Run, `1.5e-5` SDC/GPU-hr)

| Cluster | Guard | Undetected SDCs | Wasted GPU-Days | Effective Goodput |
| :--- | :--- | ---: | ---: | ---: |
| 10K GPUs | `unprotected` | 108.0 / 108 | 180,000.0 | 40.00% |
| 10K GPUs | `dmr` | 0.0 / 108 | 150,012.5 | 50.00% |
| **10K GPUs** | **`randweight_abft`** | **0.05 / 108** | **773.3** | **99.74%** |
| 100K GPUs | `unprotected` | 1080.0 / 1080 | 3,000,000.0 | 0.00% |
| 100K GPUs | `dmr` | 0.0 / 1080 | 1,501,250.0 | 49.96% |
| **100K GPUs** | **`randweight_abft`** | **0.54 / 1080** | **18,064.5** | **99.40%** |

## Machine-Checked Lean 4 Proofs (`proofs.lean`)

8 pure Lean 4 `Init` theorems (`0 sorry`, `0 import Mathlib`, `0` custom axioms):
1. `abft_vector_bilinearity`: `w * dotInt xs ys = dotInt (xs.map (w * ·)) ys`
2. `abft_gemm_associativity_2x2`: exact `w^T (A B) = (w^T A) B` algebraic identity
3. `single_entry_corruption_detectable`: `w != 0, delta != 0 -> w * (c + delta) - w * c != 0`
4. `unweighted_cancellation_blind_spot`: `e = [1, 1]` yields exact `0` residual on `(+delta, -delta)`
5. `distinct_weight_breaks_cancellation`: `w1 != w2, delta != 0 -> residual != 0`
6. `abft_sub_one_percent_overhead`: `M >= 256, N >= 256 -> 100 * (M + N) < M * N`
7. `abft_strictly_beats_dmr_flops`: `r * (M + N) < M * N -> abft_flops < dmr_flops`
8. `multi_vector_fn_decay`: `d >= 2 -> d^r < d^(r+1) /\ 2^r <= d^r`

## Reproduction

```bash
$HOME/.elan/bin/lean silent-data-corruption-checksum/proofs.lean
python3 silent-data-corruption-checksum/verify.py
python3 -m pytest silent-data-corruption-checksum/
```
