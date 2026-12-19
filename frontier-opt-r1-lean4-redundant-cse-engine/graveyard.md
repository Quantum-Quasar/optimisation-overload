# Graveyard: Rejected & Unsafe Algebraic Rewrite Designs

This file documents four naive rewrite strategies that were tested, quantified, and rejected because they either violate numerical safety under finite-precision arithmetic or regress compute cost outside their valid operating regime.

## 1. `[NOT PROMISING]` Unguarded FP32 Distributivity Factoring (`a*b + a*c -> a*(b+c)`)
- **Idea:** Apply `factorDist` blindly across all FP32/BF16 tensor subgraphs without checking operand conditioning or precision floor.
- **Exact Failure Mode:** Over `Int` / `Real` (Lean Theorem 1) and well-conditioned FP64 (`< 1e-13`), `a*b + a*c = a*(b+c)` is exact. Under IEEE-754 FP32 catastrophic cancellation (`a = 10000003.0`, `b = 1.0000001`, `c = -1.0`), `float32(float32(a*b) + float32(a*c))` vs `float32(a * float32(b + c))` diverges by **`0.1921`** absolute error (`fp32_dist_cancellation_diff = 0.1921`).
- **Breaks At:** Catastrophic cancellation when `|b + c| << |b|` and `|a| > 1e6` in FP32 (`mantissa = 23 bits`).
- **Mitigation:** Gate `factorDist` in FP32/BF16 kernels behind FP32-accumulator / FP64-accumulation or condition-number bounds; only emit unguarded factoring in exact integer/index arithmetic or FP64/high-precision accumulators.

## 2. `[NOT PROMISING]` Unconditional Strassen 2×2 Rewrite on Small Matrix Blocks
- **Idea:** Apply Strassen's 7-multiply algebraic identity (`Theorem 14`) unconditionally to every 2×2 block partition regardless of block dimension `d`.
- **Exact Failure Mode:** Strassen replaces `1` block matmul (`2 d^3` FLOPs) with `14` extra block additions (`18` vs `4`, costing `14 d^2` FLOPs). At `d = 4`, total FLOPs **increase** from `1,088` to `1,184` (`strassen_d4_opt_over_base_flops = 1.0882x`, an **`8.82%` regression**).
- **Breaks At:** `d <= 7` (`2 d^3 <= 14 d^2`, exact crossover at `d = 7`; practical cache/bandwidth crossover is `d >= 64`–`128`).
- **Mitigation:** Enforce a cost-model guard `d >= 64` before firing the Strassen rewrite (at `d = 128`, FLOPs drop `11.79%` with `9.15e-14` FP64 max error).

## 3. `[NOT PROMISING]` Left-Associated Chain MatMul `(A * B) * C` on Low-Rank / Head Projections
- **Idea:** Evaluate chained linear projections strictly left-to-right in declaration order without associative re-parenthesization (`(A * B) * C` instead of `A * (B * C)`).
- **Exact Failure Mode:** For `(m=4096, k=4096, p=4096, n=128)` (typical attention-head or LoRA bottleneck projection), left-association executes `70.87G` MACs vs `4.29G` MACs for right-association — a **`16.50x` compute blowup** (`chain_matmul_left_over_right_x = 16.5000`, formally proven `> 16x` in Lean Theorem 12).
- **Breaks At:** Any chain where `n << p` (specifically `m*k*p + m*p*n > k*p*n + m*k*n`).
- **Mitigation:** Run exact DP / symbolic dimension-cost check before lowering chained matmuls.

## 4. `[NOT PROMISING]` Uncached Prefix-Recomputing Streaming Softmax
- **Idea:** Maintain numerical stability in blockwise streaming softmax by recomputing `exp(x_prefix - m_new)` over all prior blocks whenever the running row maximum `m_new` increases, instead of factoring `alpha = exp(m_old - m_new)` and sharing `p_blk` via CSE.
- **Exact Failure Mode:** Recomputing prefix exponentials scales as `O(T^2 / B)` instead of `O(T)`, inflating FLOPs from `676,864` to `2,949,120` on `64 x 1024` (`block = 128`) — **`4.36x` excess compute** (`77.05%` wasted FLOPs).
- **Breaks At:** Any sequence length with `num_blocks >= 2`.
- **Mitigation:** Apply `factorDist(exp(m_old - m_new)) + csePass(p_blk)` to fuse numerator and denominator rescaling into a single `O(T)` pass (`max_abs_err_fp64 = 2.00e-15`).
