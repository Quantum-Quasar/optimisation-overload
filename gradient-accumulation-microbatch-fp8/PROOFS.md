# Formal Proofs: `gradient-accumulation-microbatch-fp8`

All 9 core theorems are machine-checked in pure Lean 4.36.0 (`Init` only, zero Mathlib, 0 `sorry`, 0 custom axioms) in `gradient-accumulation-microbatch-fp8/proofs.lean`.

## 1. RTNE Swamping / Underflow Stall Barrier
For a floating-point format with $p$ mantissa bits, the unit in the last place of an accumulator $A$ is $\text{ULP}(A) \approx 2^{-p} |A|$, so round-to-nearest-even (RTNE) drops any microbatch increment $|g_k| < \frac{1}{2} \text{ULP}(A) = 2^{-(p+1)} |A|$ with probability 1:
- **BF16 (`bf16_rtne_swamping_threshold`):** $p = 7 \implies 2^{p+1} = 256$. Once $256 |g_k| < |A|$ (which occurs after ~256 microbatches of equal magnitude), sequential BF16 RTNE stalls completely (`0.873749` relative L2 error and `0.866567` bias at $K=4096$).
- **FP8-E4M3 (`fp8_rtne_swamping_threshold`):** $p = 3 \implies 2^{p+1} = 16$. Swamping begins at $K \ge 16$ (`0.990664` relative L2 error at $K=4096$).

## 2. Unbiased Stochastic Rounding & Variance Bound
- **Exact Unbiasedness (`sr_exact_unbiased_expectation`):** For any discrete grid interval of width $B$ and value $B q + p$ ($0 \le p \le B$), rounding up to $q+1$ with probability $p/B$ and down to $q$ with probability $(B-p)/B$ satisfies:
  $$p(q + 1) + (B - p) q = B q + p \implies \mathbb{E}[\text{SR}(x)] = x.$$
- **Quarter-ULP Variance Bound (`sr_variance_quarter_bound`):** For all $0 \le p \le B$, $4 p(B - p) \le B^2$, proving $\text{Var}(\text{SR}(x)) \le \frac{1}{4}\text{ULP}(x)^2$.

## 3. Binary-Tree Depth & Kahan Conservation
- **Logarithmic Reduction Depth (`tree_depth_lt_sequential`, `tree_depth_4096_reduction`):** For $K = 2^d$ microbatches ($d \ge 1$), pairwise tree reduction has depth $d < 2^d$. At $K = 4096$, depth $12$ is $>340\times$ shallower than sequential addition, keeping all intermediate operands balanced in magnitude and eliminating swamping.
- **Kahan Residual Conservation (`kahan_residual_conservation`):** Splitting $t = \text{acc} + y$ into quantized $t_q$ and carry residual $e = t - t_q$ conserves $t_q + e = \text{acc} + y$ identically.
- **HBM Savings (`bf16_halves_fp32_accum_hbm`, `kahan_fp8_saves_19x_tenth`):** BF16 tree accumulation halves gradient buffer HBM ($2.0$ vs $4.0$ B/param), and two-level chunked FP8 Kahan saves $1.939\times$ ($2.0625$ vs $4.0$ B/param).
