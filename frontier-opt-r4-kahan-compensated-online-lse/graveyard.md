# Graveyard: Failed & Rejected Ultra-Long-Context Reduction Designs

All quantitative thresholds below are deterministically verified by `sim.py` in strict IEEE-754 `float32` (`128K–1M` context lengths, H100 SXM `3.35 TB/s` HBM3).

---

## 1. Uncompensated Single-Pass FP32 Online Softmax & Dot Products
- **Strategy**: Standard FlashAttention scalar FP32 running accumulator (`d = d * alpha + w_sum`) and naive FP32 dot product (`acc += a_i * b_i`) with no error compensation.
- **Breaks at**: Context lengths `N >= 256K` on online LSE / attention output and ill-conditioned `128K–1M` dot products ($\kappa \approx 10^4$). Verified in `sim.py`:
  - `1M` online LSE attention output: relative error `6.64e-07` vs `9.72e-10` with `TwoSum` (**`682.8×` worse**; `1,196.7×` worse at `256K`).
  - `1M` ill-conditioned dot product: relative error **`1.988e-03`** (~0.2% error!) vs **`8.061e-09`** with `Dot2` (**`246,600.2×` worse**).
- **Salvage**: Maintain a single register-resident FP32 compensation scalar `(s, c)` updated via Ogita-Rump-Oishi `TwoSum` (and `TwoProd` for `Dot2`).

## 2. Unprotected `FastTwoSum` / Classic Kahan Without Magnitude Guard (`|a| >= |b|`)
- **Strategy**: Save 3 FLOPs per element by replacing `TwoSum` (6 FLOPs) with `FastTwoSum` (`s = a + b; e = b - (s - a)`, 3 FLOPs) without checking `|a| >= |b|`.
- **Breaks at**: Any late attention-sink or gradient spike where `|x_new| >> |s_running|` (e.g., `1e9 / -1e9` spike after accumulating `0.3` across `128K` tokens). When `|b| >> |a|`, `fl(s - a)` rounds to `b`, so `e = b - b = 0` and the entire running sum `a` is silently erased! Verified in `sim.py` (`g2`): `FastTwoSum` collapses to **`69.31%` relative error (`6.931e-01`)** vs `TwoSum` **`5.793e-06`** (**`119,641.8×` better**).
- **Salvage**: Always use branchless order-invariant `TwoSum` (Lean Theorem 2 `twoSum_order_invariant`). Because long-context reductions are HBM-bandwidth-bound (`0.0050 ms` ALU vs `0.0401 ms` HBM3), the 3 extra register FLOPs are completely free (`0.0%` wall-clock stall).

## 3. Multi-Pass FP32 Re-Normalization (2-Pass / 3-Pass Softmax)
- **Strategy**: Read the `1M` logit vector from HBM twice (Pass 1: global max; Pass 2: sum-exp) or three times (Pass 3: weighted value sum) to avoid online rescaling drift.
- **Breaks at**: HBM3 memory bandwidth (`N >= 128K`, `32` heads -> `134.22 MB/pass`). Multi-pass reads inflate wall-clock latency by **`2.00×`** (`0.0801 ms` vs `0.0401 ms`) for 2-pass and **`3.00×`** (`0.1202 ms`) for 3-pass — while STILL suffering FP32 summation rounding stagnation during Pass 2!
- **Salvage**: Single-pass `TwoSum`-compensated online LSE eliminates the extra HBM reads completely (`O(N)` vs `O(2N)/O(3N)`, Lean Theorems 10 & 11) while achieving FP64-grade accuracy.

## 4. Compiling `TwoSum` Under `-ffast-math` / Unsafe FP Associative Reassociation
- **Strategy**: Enable `-ffast-math` / `--use_fast_math` on CUDA/C++ kernels containing `TwoSum`.
- **Breaks at**: Compile time (`0%` compensation retained). Under associative FP reassociation, the compiler algebraically simplifies `b_virt = (a + b) - a -> b`, `a_virt = (a + b) - b -> a`, and `e = (a - a) + (b - b) -> 0`, silently deleting the entire Error-Free Transformation and reverting accuracy to uncompensated Naive FP32 (`246,600×` worse on 1M ill-conditioned dot products).
- **Salvage**: Mark `TwoSum` operations with strict IEEE-754 intrinsics (`__fadd_rn`, `__fsub_rn`, `__fmaf_rn` in CUDA / `-fno-associative-math` in C++).
