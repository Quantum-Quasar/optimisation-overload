# Graveyard: Rejected Naive Parallel Decoding Designs (`frontier-opt-r3-jacobi-lookahead-fixedpoint`)

All 4 entries below are falsified with exact quantitative `breaks_at` thresholds on `T = 160` token generation (`sim.py`, `seed=42`).

## 1. Ungated Parallel Speculation (`Ungated-Parallel-Graveyard(W=8)`)
- **`kind`:** `counterexample`
- **`strategy`:** Accept all `W = 8` parallel Jacobi predictions per forward pass without causal prefix verification (`cur_guess[i] == preds[i]`) to claim an `8.00×` step reduction (`20` passes).
- **`breaks_at`:** Violates Lean 4 Theorem 5 & 7 (non-fixed-point outputs diverge immediately from `seqGreedy`). Exact greedy match collapses to **`7/160` (`4.4%`)** on `code_json`, **`5/160` (`3.1%`)** on `prose`, and **`4/160` (`2.5%`)** on `high_entropy`.
- **`salvage`:** Parallel batch evaluation of `W` positions in one forward pass is sound ONLY when paired with strict prefix verification.
- **`closeness`:** Never valid for exact greedy decoding; only usable if an explicit non-exact diffusion/non-autoregressive objective is trained.

## 2. Unpooled Pure Jacobi Iteration (`Jacobi-FixedPoint(W=8)`)
- **`kind`:** `known_barrier`
- **`strategy`:** Run pure Jacobi fixed-point updates over a sliding window `W = 8` without harvesting/reusing an N-gram trajectory pool.
- **`breaks_at`:** Without an N-gram pool to align candidate continuations to the current frontier token `prefix[-1]`, cold guesses rarely collide with the exact greedy trajectory — collapsing speedup to **`1.00×`** (`160` passes for `160` tokens) while spending `7.8×` token evaluations (`1,252` vs `160`).
- **`salvage`:** The Jacobi trajectory itself generates high-value local N-grams; harvesting them into a keyed pool (`Lookahead-NGram`) immediately jumps speedup to **`3.33×`** (`48` passes) on `code_json` and **`2.62×`** (`61` passes) on `prose` with `160/160` exactness.
- **`closeness`:** Pure Jacobi improves over `1.00×` only when initialized from an exact suffix match in the prompt or a separate draft model.

## 3. Lookahead Decoding on High-Entropy / i.i.d. Random Targets (`high_entropy`)
- **`kind`:** `regime_inversion`
- **`strategy`:** Apply `Lookahead-NGram(N=5, W=7, G=4)` to an incompressible high-entropy token stream with zero recurring N-grams.
- **`breaks_at`:** N-gram pool hit rate drops near `0%`, yielding **`159` passes (`1.006` tok/pass, `1.01×`)** while burning `19.2×` token evaluations per pass (`3,053` vs `160`). Remains `160/160` bit-exact and `≤ 160` passes (confirming Theorem 10), but compute overhead exceeds the `0.6%` step reduction.
- **`salvage`:** Adaptive pool-hit gating can throttle `W` and `G` down to `0` whenever rolling accepted-token rate falls below `1.15` tok/pass.
- **`closeness`:** Effective on structured outputs (code, JSON, math, RAG copy, prose) with recurring local N-grams (`>= 2.6×–3.3×`).

## 4. Oversized Jacobi Window Exceeding GPU Bandwidth Ridge (`Jacobi-FixedPoint(W=64)`)
- **`kind`:** `hardware_wall`
- **`strategy`:** Expand parallel Jacobi window to `W = 64` tokens to try to capture longer fixed-point spans.
- **`breaks_at`:** Average parallel evaluation width hits **`51.4` tokens/pass** (`8,224` total token evals), pushing past typical single-request FP16/BF16 GPU memory-bandwidth ridge points (`~16–32` tokens on H100/B200) and turning memory-bound decode into compute-bound latency per step (Lean 4 Theorem 11: `B_verify > ridge`), while delivering only `1.00×` step reduction without N-gram pooling.
- **`salvage`:** Keeping total Lookahead + Verify width `1 + W + G*(N-1) ≈ 20` (`N=5, W=7, G=4` → `AvgW = 19.8`) stays inside the memory-bandwidth ridge so parallel verification FLOPs are effectively latency-free.
- **`closeness`:** Large `W >= 64` is viable only on underutilized compute-rich accelerators at batch size 1 with high N-gram match lengths.
