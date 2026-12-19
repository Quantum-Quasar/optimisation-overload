# Graveyard — Rejected Dynamic Weighted Sampling Designs & Quantitative Failure Modes

All three failure modes below are deterministically reproduced by `sim.probe_graveyard_failures()` and verified in `verify.py` and `test_fenwick_sample.py`.

## G1. `[NOT PROMISING]` Naive `O(V)` Full-CDF Rebuild Per Repetition-Penalty / FSM-Ban Step
- **Failure Mechanism:** Recomputing `np.cumsum(weights)` across the full vocabulary on every token step after applying repetition penalties or grammar/FSM bans costs $O(Q \cdot V)$ work even when only 1–few token weights mutated.
- **Measured Breakage (`V = 65,536`, `Q = 2,000` interleaved updates & samples):**
  - Naive `O(V)` CDF rebuild: **131,074,000 ops**, **323.9 ms** (**2,528.0× op bloat**, **43.1× slower** than Fenwick).
  - At `V = 131,072` (Llama-3 vocab): **262,146,000 ops**, **832.9 ms** vs **54,973 ops**, **8.43 ms** (**4,768.6× op bloat**, **98.8× slower**).
- **Formal Counterpart:** `fenwick_beats_naive_cdf_V65536` and `fenwick_beats_naive_general` in `proofs.lean`.

## G2. `[NOT PROMISING]` Naive `O(log^2 V)` Binary Search Calling `prefix_sum(mid)` Inside the Loop
- **Failure Mechanism:** Running standard binary search over `[1, V]` and invoking `fenwick.prefix_sum(mid)` at every midpoint performs $\log_2 V$ separate `O(log V)` tree walks per sample ($O(\log^2 V)$ total probes) instead of walking down the Fenwick dyadic power-of-2 tree in a single `O(log V)` binary-lifting pass.
- **Measured Breakage (`V = 65,536`, `500` inverse-CDF samples):**
  - Binary lifting (`O(log V)`): **8,500 tree probes** (exact 17 probes/sample).
  - Binary search calling `prefix_sum(mid)` (`O(log^2 V)`): **38,235 tree probes** — **4.50× wasted tree probes** (and up to **16×** worst-case) for bit-for-bit identical results.
- **Formal Counterpart:** `binary_lifting_invariant`, `binary_lifting_lower_bound_sound`, and `binary_lifting_beats_log2sq_16x` in `proofs.lean`.

## G3. `[NOT PROMISING]` Floating-Point (`float64`) In-Place Fenwick Subtraction Drift
- **Failure Mechanism:** Because a Fenwick tree mutates ancestor nodes via `tree[i] += (new_w - old_w)`, adding a large logit weight (`1e15`) and later removing/banning it (`-1e15`) permanently wipes out low-order IEEE-754 mantissa bits of sibling weights stored in the same ancestor bucket. After banning all tokens to `0.0`, the tree still reports a non-zero phantom total weight.
- **Measured Breakage (`V = 256`, 50 spike/ban cycles at `1e15` followed by full ban to `0.0`):**
  - `FloatFenwickSampler`: phantom residual weight **`0.005000`** (when true sum is `0.0`!).
  - `FenwickFixedPointSampler` (exact integer scaling `1 << 30`): residual weight **`0`** (exact zero drift).
