# `linear-attention-chunkwise-state-decay`: Numerically Stable Chunkwise GLA (`LogChunk-GLA`)

Formal and empirical study of **log-space cumulative decay stabilization** for Chunkwise Gated Linear Attention (GLA / Mamba-2 SSD), proving exact algebraic equivalence across recurrent, parallel, and chunkwise forms, eliminating FP16/BF16 underflow/overflow, and characterizing the chunk-size hardware-parallelism vs numerical-drift crossover ($C \in [16, 512]$).

## Algorithm (`LogChunk-GLA`)

Within each chunk $b$ of length $C$, `LogChunk-GLA` accumulates strictly non-positive chunk-local log-decays $g_{b, i} = \sum_{u=0}^{i} \gamma_{b, u} \le 0$ in FP32 and computes all intra-chunk and inter-chunk decay weights exclusively via **non-positive log-differences**:
- Intra-chunk causal decay: $D_{i, j} = \exp(\min(g_{b, i} - g_{b, j},\, 0)) \in (0, 1]$ for $j \le i$ (zero division, zero positive exponents).
- Inter-chunk state update: $H_{b+1} = \operatorname{diag}(\exp(g_{b, C-1})) H_b + \sum_{j=0}^{C-1} (k_{b, j} \odot \exp(g_{b, C-1} - g_{b, j})) v_{b, j}^\top$.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

**11 machine-checked theorems** in pure Lean 4 core (`Init` only — zero `Mathlib`, zero `sorry`, zero custom axioms):
1. `chunk_recurrent_composition`: `recurState (xs ++ ys) s0 = recurState ys (recurState xs s0)`
2. `recurState_affine_decomposition`: `recurState xs s0 = prodDecay xs * s0 + recurState xs 0`
3. `chunkwise_recurrent_equivalence`: Fundamental GLA/Mamba-2 SSD chunkwise-recurrent equivalence `recurState (xs ++ ys) s0 = prodDecay ys * recurState xs s0 + recurState ys 0`
4. `prodDecay_append`: Multiplicativity of cumulative decay products across chunk boundaries
5. `logCumsum_append`: Additivity of cumulative log-decay magnitudes
6. `logCumsum_monotone`: Monotonicity `logCumsum xs <= logCumsum (xs ++ ys)`
7. `log_diff_exact_nonneg`: Exact non-negativity of intra-chunk log-decay difference (guaranteeing zero overflow)
8. `decay_product_bounded_unit`: Scaled $k$-step decay product stays $\le S^k$ (bounded by unity)
9. `chunkwise_flop_identity`: Exact cleared-denominator FLOP decomposition $O(L C d + L d^2 / C)$
10. `optimal_chunk_size_amgm_bound`: AM-GM global optimality of $C^* = \sqrt{d}$ minimizing $L C d + L d^2 / C$
11. `chunkwise_beats_quadratic_attention`: Exact regime ($C^2 + d < L C$) where chunkwise GLA strictly beats $O(L^2 d)$ parallel attention

## Verified Quantitative Metrics

### 1. Exact FP64 Equivalence (`sim.py`, $L=256, d=32$)
- Parallel vs Recurrent max abs error: **`2.082e-15`**
- `LogChunk-GLA` vs Recurrent max abs error: **`2.776e-16`** ($C=16$), **`6.800e-16`** ($C=64$), **`1.082e-15`** ($C=128$) (final state error $\le 2.887 \times 10^{-15}$)

### 2. FP16 & BF16 Stability Under Steep Decay ($\gamma_t \in [-0.80, -0.20]$, $L=512$)

| Regime | `LogChunk-GLA` | `Naive-CumProd-Div` | `Naive-Exp-Factor` | `Midpoint-Anchor` |
| :--- | :---: | :---: | :---: | :---: |
| **FP16, C=64** | **`0.0%` NaN (`5.02e-4` rel)** | `93.9%` NaN/Inf | `70.5%` NaN/Inf | `39.8%` NaN/Inf |
| **FP16, C=256** | **`0.0%` NaN (`4.90e-4` rel)** | `93.9%` NaN/Inf | `92.6%` NaN/Inf | `84.8%` NaN/Inf |
| **BF16, C=256** | **`0.0%` NaN (`3.82e-3` rel)** | `65.0%` NaN/Inf | `33.4%` NaN/Inf | `0.0%` NaN (`4.78e-3` rel) |
| **BF16, C=512** | **`0.0%` NaN (`3.81e-3` rel)** | `65.0%` NaN/Inf | `66.6%` NaN/Inf | `34.0%` NaN/Inf |

### 3. Chunk-Size Hardware Roofline ($L=32{,}768, H=32, d=128$)

| Chunk Size $C$ | FLOPs/tok | HBM B/tok | SRAM (KiB) | H100 Latency | B200 Latency | `LogChunk` FP16 Err | `LogChunk` BF16 Err |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `16` | `75,776` | `9,472` | `80.5` | `8.61 ms` | `5.56 ms` | `5.52e-4` | `4.46e-3` |
| `32` | `82,944` | `5,376` | `98.0` | `4.54 ms` | `2.88 ms` | `5.40e-4` | `4.39e-3` |
| `64` | `98,816` | `3,328` | `136.0` | `2.51 ms` | `1.54 ms` | `5.30e-4` | `4.22e-3` |
| **`128` (H100 $C^*$)** | `131,328` | **`2,816`** | `224.0` | **`1.68 ms`** (`5.13×` vs C=16) | `0.95 ms` | `5.06e-4` | `4.07e-3` |
| **`256` (B200 $C^*$)** | `196,736` | `3,840` | `448.0` | `1.73 ms` | **`0.85 ms`** (`6.54×` vs C=16) | `4.93e-4` | `4.00e-3` |
| `512` | `327,744` | `5,120` | `1,088.0` | `2.05 ms` | `0.92 ms` | `4.86e-4` | `3.96e-3` |

## Reproduction Commands

```bash
cd linear-attention-chunkwise-state-decay
python3 verify.py
python3 -m pytest -q
/home/spark/.elan/bin/lean proofs.lean
```
