# `bitnet-158-training-dynamics` (`HystBit-158`)

From-scratch 1.58-bit ternary (`{-1, 0, +1}`, BitNet b1.58) Straight-Through Estimator (STE) training dynamics vs. dense BF16 AdamW: analyzing ternary weight-flip rates, latent FP32 master-weight dead-zone trapping, required `2×–4×` learning-rate amplification, late-stage STE flip thrashing, and exact memory/energy scaling crossovers.

## Problem Statement

Training ternary (`{-1, 0, +1}`) neural networks from scratch via Straight-Through Estimators (STE) replaces dense BF16 matrix multiplications with multiplication-free add/sub/skip operations (`8.08×` lower 7nm MAC energy at 35% zero sparsity) and lossless base-3 packing (`5` trits/byte = `1.60` bits/weight = `10.0×` weight memory compression vs. BF16). However, naive STE training breaks down along three distinct failure axes:
1. **Standard BF16 Learning Rate (`LR <= 1.0×`):** Fails to push latent FP32 master weights across the $\pm 0.5\gamma$ quantization thresholds, freezing ternary signs (`73.7%–85.1%` weights never flip).
2. **Missing AbsMean Scaling / Pre-RMSNorm:** Raw unit-threshold quantization collapses Kaiming-initialized weights into the zero dead zone (`99.3%` zeros, `val = 1.4086`).
3. **Late-Stage STE Flip Thrashing:** Boosting LR `3.5×` without late cosine decay or hysteresis keeps `0.73%` of weights flipping per step in the final 25% of training, creating a quantization-jitter loss floor.

## Novel Method: `HystBit-158`

`HystBit-158` (`quantization.py:hysteresis_absmean_quantize_ternary`, `training.py:train_model`) combines:
1. **Pre-RMSNorm + AbsMean Ternary Quantization** ($\gamma = \text{mean}(|W|) + \epsilon$).
2. **Adaptive LR Amplification** (`3.5×` peak LR vs. BF16) for healthy early/mid ternary sign exploration.
3. **Cosine-Ramped Late Hysteresis Dead-Zone Damping:** Introduces a symmetric hysteresis band $\delta(t) \in [0, 0.14]$ around $\pm 0.5\gamma$ in the second half of training so weights near decision boundaries ignore minibatch gradient noise — damping late flip rates **`52.4×`** (`0.01%` vs. `0.73%`/step) while preserving early exploration.
4. **Exact Multiplication-Free Add-Only Kernel & Base-3 Packing:** Verified to `2.13e-14` FP64 max error, `0` INT32 mismatches, and `0` base-3 pack/unpack mismatches (`10.0×` exact compression).

## Headline Quantitative Results

### 1. Core 5-Way STE Training Dynamics (`d_hidden = 128`, 280 steps, `bf16_lr = 1.0e-3`)

| Pathway | Final Val Loss | Early Flip Rate | Late Flip Rate | Trapped (Never Flipped) | Zero Sparsity | Weight Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_adamw` (`1.0×` LR) | `0.1623` | `0.00%` | `0.00%` | `0.0%` | `0.0%` | `44.0 KB` |
| `bitnet_low_lr` (`1.0×` LR) | `0.1486` | `0.28%` | `0.12%` | `73.7%` | `31.5%` | `4.4 KB` |
| `bitnet_no_absmean_no_norm` | `1.4086` | `0.00%` | `0.04%` | `99.2%` | `99.3%` | `4.4 KB` |
| `bitnet_boosted_no_hyst` (`3.5×` LR) | `0.1392` | `0.63%` | `0.73%` | `53.2%` | `32.1%` | `4.4 KB` |
| **`hystbit_158`** (`3.5×` LR + hysteresis) | **`0.1174`** | `0.63%` | **`0.01%`** (`52.4×` lower) | `61.1%` | `31.7%` | **`4.4 KB` (`10.0×` smaller)** |

### 2. Capacity Cliff & Iso-Memory Crossover
- **Tiny-Model Capacity Cliff:** At `d = 16` (`1,024` params), `HystBit-158` (`0.4174`) lags tuned `BF16` (`0.2830`) by `+0.1343` (`+47.5%`). In the Chinchilla/BitNet scaling law (`D = 100B`), sub-1B models (`0.125B–0.70B`) lag BF16 by `+0.0439` to `+0.2878` nats at matched parameter count, crossing iso-param parity at **`N = 3.0B`** (`-0.0002` nats).
- **Iso-Memory Dominance:** Empirically, `HystBit-158` at `d = 128` (`4.4 KB`, `val = 0.1217`) beats `BF16` at `d = 32` (`5.0 KB`, `val = 0.2261`) by **`46.2%`** lower loss. In the scaling law (`0.5–8.0 GB` weight budgets), BitNet beats BF16 across every budget (`-0.1036` to `-0.2165` nats).

### 3. Exact Formal Proofs (`proofs.lean`)
8 pure Lean 4 `Init` theorems (`0` `sorry`, `0` `import Mathlib`, `0` custom axioms) proving `3^5 = 243 <= 2^8 < 3^6`, exact `10×` compression vs. BF16, exact equivalence of multiplication-free `dotAddOnly` and `dotMul`, zero-skipping invariance, strict 7nm energy-per-MAC reduction (`>5×` dense, `>8×` at `35%` sparsity), and hysteresis stability margin.

## Reproduction Commands

```bash
# 1. Machine-check pure Lean 4 proofs
$HOME/.elan/bin/lean bitnet-158-training-dynamics/proofs.lean

# 2. Run full deterministic verification suite (<20s CPU)
python3 bitnet-158-training-dynamics/verify.py

# 3. Run unit & parity test suite
python3 -m pytest bitnet-158-training-dynamics/
```
