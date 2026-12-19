# Falsification Graveyard — Rejected Naive Designs

All dead ends below were quantitatively verified in `sim.py` (`seed=42`).

## 1. `[NOT PROMISING]` Vose's Alias Table for Single-Draw (`M = 1`) Dynamic Logit Steps
- **Design**: Rebuild Vose's Alias table from scratch at every autoregressive decode step when only `M = 1` token is sampled from a `V = 131,072` vocabulary.
- **Failure Mode**: Vose construction requires `O(V)` queue pushes/pops and scattered writes (`prob[s], alias[s]`), which is far heavier per element than a vectorized prefix-sum or single-pass Gumbel-Max when amortized over `M = 1` draw.
- **Measured Impact (`V = 131,072, M = 1`)**: Vose build+1 = **`56.4–111.2 ms`** vs Inverse-CDF build+1 = **`0.56–0.67 ms`** (**`84×–197×` slower** at `M = 1`!).
- **`breaks_at`**: `M < ~500` draws per static distribution; Vose Alias wins dramatically (`7.7×–9.6×` faster) when amortized over multi-draw sampling (speculative drafting, Best-of-N, Monte Carlo rollouts, static n-gram/unigram tables).

## 2. `[NOT PROMISING]` Naive Alias Builder Without Draining Remaining `small` Queue
- **Design**: Only drain `large` after the `while small and large` pairing loop (assuming exact arithmetic ensures `small` always empties first), with standard zero-initialized `alias` buffers (`calloc`).
- **Failure Mode**: Under floating-point sum drift (`sum(p) = 1 - 1e-4` or `1 - 1e-15`), `large` can empty before `small`, leaving undrained buckets with `prob[s] = 0.0` and `alias[s] = 0`, silently redirecting their entire probability mass to token `0`.
- **Measured Impact (`V = 100`, `sum(p) = 1 - 1e-4`)**: Token `0` probability error spikes to **`0.990001`** (`99%` of total distribution corrupted!).
- **`breaks_at`**: Any floating-point normalization deficit `sum(p) < 1.0`.

## 3. `[NOT PROMISING]` Full `O(V log V)` Sort (`argsort`) for Small-`k` LLM Top-K / Gumbel-Top-K
- **Design**: Sort the entire `V = 262,144` logit vector to extract the top `k = 50` tokens.
- **Failure Mode**: Performs `V log2 V = 4.72M` comparisons instead of `2 V + k log2 k = 524K` (`8.99×` redundant work sorting `262,094` discarded tail tokens).
- **Measured Impact (`V = 262,144, k = 50`)**: **`5.907 ms`** vs **`0.961 ms`** for `O(V)` Quickselect (`argpartition`) — **`6.15×` slower** for the exact same bit-identical top-`50` output!
- **`breaks_at`**: All `k << V` (especially LLM decoding where `k ∈ [1, 100]` and `V ∈ [32K, 256K]`).

## 4. `[NOT PROMISING]` Unguarded Gumbel-Max `-log(-log(U))` on `[0, 1]` Boundary Uniforms
- **Design**: Compute Gumbel noise `-log(-log(U))` directly from raw uniform floats without clamping away from `0.0` and `1.0`.
- **Failure Mode**: `U = 0.0` produces `-log(inf) = -inf` and `U = 1.0` produces `-log(0.0) = +inf` (or `NaN` in downstream subtractions), corrupting `argmax` and `argpartition`.
- **Measured Impact**: `2 / 3` boundary points (`U ∈ {0.0, 0.5, 1.0}`) produce non-finite outputs.
- **`breaks_at`**: Any `U = 0.0` or `U = 1.0` (occurs routinely in FP32 RNG streams `~1 in 2^{24}`).
