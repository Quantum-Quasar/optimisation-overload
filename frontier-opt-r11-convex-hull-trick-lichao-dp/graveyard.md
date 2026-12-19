# Graveyard: Rejected & Failed Designs

Quantitative record of naive or brittle DP envelope designs that stall, lose precision, or return wrong answers.

## 1. Naive $O(N^2)$ Linear-Envelope DP (`[NOT PROMISING]`)
- **Idea:** For each token/chunk boundary $i = 1 \dots N$, scan all previous states $j < i$ to compute $\min_j (m_j x_i + b_j) + c_i$.
- **Failure Mode:** Executes $N(N-1)/2$ line evaluations (`12,497,500` at $N = 5,000$), taking **`580.41 ms`** in Python vs **`2.69 ms`** for Monotone Deque CHT (**`216.1×` slower**, **`702×` more evaluations**) and **`22.02 ms`** for Li-Chao (**`26.4×` slower**). At long sequence lengths ($N = 32,768$), $O(N^2)$ stalls completely (`~537M` evaluations).

## 2. Floating-Point Division Intersection Test `(b3 - b1)/(m1 - m3) <= (b2 - b1)/(m1 - m2)` (`[NOT PROMISING]`)
- **Idea:** Compute explicit floating-point intersection coordinates `x13 = (b3 - b1) / (m1 - m3)` and `x12 = (b2 - b1) / (m1 - m2)` inside `_is_bad`.
- **Failure Mode:** Fails in two ways: (a) crashes with `ZeroDivisionError` on parallel lines ($m_1 = m_2$) unless guarded separately; (b) for large 64-bit integer DP states (`dp[j] ~ 10^12`, common in squared token-length costs), FP64 has only 53 bits of mantissa (`~9×10^15`), causing rounding errors in `x13 <= x12` that erroneously pop optimal hull lines or retain dominated lines. Exact division-free integer cross-multiplication `(b3 - b1) * (m1 - m2) <= (b2 - b1) * (m1 - m3)` (and Li-Chao midpoint evaluation) eliminates all division and rounding bugs (`diff == 0`).

## 3. Applying Monotone Deque CHT to Arbitrary Unordered Slopes (`[NOT PROMISING]`)
- **Idea:** Use the $O(N)$ deque CHT when slopes $m_j$ are not monotone (e.g., arbitrary piecewise-linear activation-checkpointing costs or non-uniform latency curves).
- **Failure Mode:** Violates the hull-order invariant $m_1 > m_2 > m_3$ required by `_is_bad` and front-popping. On `1,500` arbitrary-slope lines × `1,500` queries, `MonotoneDequeCHT` returns **wrong answers on `1,500 / 1,500` queries (`100%` failure rate)**, whereas `LiChaoSegmentTree` achieves **`diff == 0` (100% bit-exact)** with `112.3×` fewer evaluations than naive $O(NQ)$.
