# Falsification Graveyard: Rejected Naive Designs for Chunkwise GLA State Decay

Every rejected design below was empirically tested in `sim.py` under steep decay ($\gamma_t \in [-0.80, -0.20]$) and H100/B200 roofline scaling ($L=32{,}768, H=32, d=128$).

## 1. Naive Cumulative-Product Division (`P_i / P_j` in FP16/BF16)
- **`kind`:** `known_barrier`
- **`strategy`:** Compute cumulative decay products $P_i = \prod_{u \le i} \alpha_u$ in native FP16 or BF16 and form intra-chunk decay weights via ratio $D_{i,j} = P_i / P_j$.
- **`breaks_at`:** In **FP16**, $P_i$ flushes to `0.0` once $\sum_{u \le i} \gamma_u < -16.6$ (subnormal floor $2^{-24} \approx 5.96 \times 10^{-8}$), corrupting **`93.9%`** of output elements (`15,392 / 16,384`) with `0/0 = NaN` and `x/0 = Inf` at `C = 64` and `C = 256`. In **BF16**, $P_i$ underflows below $2^{-126} \approx 1.18 \times 10^{-38}$ ($\sum \gamma < -87.3$), corrupting **`65.0%`** of outputs (`10,656 / 16,384`) at `C = 256` and `C = 512`.
- **`salvage`:** Never divide cumulative decay products; compute exact log-space differences $\exp(g_i - g_j) \in (0, 1]$ in `LogChunk-GLA` (`0.0%` NaN/Inf, `5.02e-4` FP16 / `3.81e-3` BF16 relative $L_2$ error).
- **`closeness`:** Only finite when total chunk log-decay stays above $-9.7$ (FP16) or $-87.3$ (BF16), which fails for standard forgetting gates at $C \ge 32$.

## 2. Naive Inverse-Exponential Factorization (`q * exp(g_i)` and `k * exp(-g_j)`)
- **`kind`:** `known_barrier`
- **`strategy`:** Factorize intra-chunk decay into a single GEMM $(Q \odot e^{g})(K \odot e^{-g})^\top$ so standard Flash/GEMM kernels can run without materializing $D_{i,j}$.
- **`breaks_at`:** Because $g_j \le 0$, $-g_j \ge 0$ grows linearly with chunk position $j$. In **FP16** ($\max = 65{,}504$, $\ln(\max) \approx 11.09$), $\exp(-g_j)$ overflows to `Inf` by step $j \approx 22$, producing `0 * Inf = NaN` on **`70.5%`** of outputs at `C = 64` and **`92.6%`** at `C = 256`. In **BF16** ($\ln(\max) \approx 88.7$), it corrupts **`33.4%`** of outputs at `C = 256` and **`66.6%`** at `C = 512`.
- **`salvage`:** Chunk-local cumulative log-sum $g_{b, i}$ is still the right state representation; replacing `exp(+g_i) * exp(-g_j)` with causal log-difference `exp(min(g_i - g_j, 0))` eliminates all positive exponents permanently.
- **`closeness`:** Safe only for tiny chunks ($C \le 16$) or near-unit gates ($\gamma_t \ge -0.05$).

## 3. Midpoint-Anchored Exponential Factorization (`exp(g_i - g_mid) * exp(g_mid - g_j)`)
- **`kind`:** `regime_inversion`
- **`strategy`:** Subtract chunk-midpoint log-decay $g_{\text{mid}} = g_{b, C/2}$ from both factors to halve the maximum exponent magnitude from $|g_{C-1}|$ to $|g_{C/2}|$, preserving single-GEMM factorization.
- **`breaks_at`:** Survives **BF16** at `C = 256` (`0.0%` NaN, `rel_l2 = 4.78e-3`), **but** still overflows positive exponents ($g_i - g_{\text{mid}} > 0$ for $i < C/2$ and $g_{\text{mid}} - g_j > 0$ for $j > C/2$): corrupts **`39.8%`** of outputs in **FP16** at `C = 64`, **`84.8%`** in **FP16** at `C = 256`, and **`34.0%`** in **BF16** at `C = 512`.
- **`salvage`:** Useful only as a BF16-exclusive micro-optimization when $C \le 128$ and $\gamma_t \ge -0.5$ is guaranteed by a gate clamp; unsafe in FP16 or unconstrained forgetting gates.
- **`closeness`:** Requires explicit gate clamping $\gamma_t \ge -2 \ln(\text{max\_val}) / C$ or sub-chunk tiling ($C_{\text{sub}} \le 16$ in FP16).

## 4. Extreme Chunk Sizes (`C = 16` Tiny Chunks & `C = 512` Oversized Chunks)
- **`kind`:** `hardware_wall`
- **`strategy`:** Either shrink chunk size to `C = 16` to avoid exponent overflow in naive factorization, or inflate chunk size to `C = 512` to minimize sequential inter-chunk state barriers.
- **`breaks_at`:** On H100-SXM5 ($L=32{,}768, H=32, d=128$):
  - **`C = 16`** incurs `9,472 B/tok` HBM state I/O (`3.36×` higher than `C = 128`), `24%` Tensor Core utilization, and `2,048` sequential state launches, taking **`8.61 ms`** (**`5.13×`** slower than `C* = 128` at `1.68 ms`).
  - **`C = 512`** bloats intra-chunk quadratic FLOPs to `327,744 FLOPs/tok` (`2.50×` higher than `C = 128`) and overflows H100 `228 KiB` SMEM (`1,088.0 KiB` working set $\implies$ HBM spill), slowing H100 to **`2.05 ms`** (`1.22×` slower than `C* = 128`) and B200 to **`0.92 ms`** (vs `0.85 ms` at `C* = 256`).
- **`salvage`:** `LogChunk-GLA` decouples numerical stability from chunk size, allowing hardware-optimal $C^* = 128$ (H100) and $C^* = 256$ (B200) with zero NaN/Inf.
- **`closeness`:** `C = 512` only becomes competitive if future GPUs provide $>1.2\text{ MiB}$ SMEM per SM and $d \ge 512$ (shifting $C^* \propto \sqrt{d}$ upward).
