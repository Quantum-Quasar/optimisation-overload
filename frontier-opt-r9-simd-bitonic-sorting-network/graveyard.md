# Graveyard: Rejected & Naive MoE Top-K Sorting Designs

All failure modes below are quantitatively reproduced by `sim.py` and asserted in `test_bitonic_network.py` / `verify.py`.

---

## 1. `[NOT PROMISING]` Branching Quicksort on SIMT GPU Warps
- **Idea:** Run standard Lomuto/Hoare quicksort per token across a 32-lane GPU warp to select Top-K MoE experts.
- **Exact Failure Mode (`breaks_at`):**
  Every token has distinct router logits, so partition comparisons (`a[j] <= pivot`) and recursion stack depths immediately diverge across the 32 lockstep lanes:
  - At $N = 16$: **`93.8%`** divergent branches, **`39.4%`** SIMT efficiency (`186` serialized warp cycles vs `10` Bitonic stages).
  - At $N = 64$: **`96.0%`** divergent branches, **`43.5%`** SIMT efficiency (`1,031` serialized warp cycles vs `21` Bitonic / `11` Top-2 stages).
  - At $N = 128$: **`95.0%`** divergent branches, **`44.3%`** SIMT efficiency (`2,381` serialized warp cycles vs `28` Bitonic / `13` Top-2 stages — **`183x`** more warp steps!).
- **Fix:** Replace data-dependent branching with an oblivious Batcher Bitonic network (`min`/`max`/predicated `cmov`), achieving **`0.0%` warp divergence** and **`100.0%` SIMT lane efficiency**.

---

## 2. `[NOT PROMISING]` Naive $O(N^2)$ Odd-Even / Bubble Sorting Network
- **Idea:** Eliminate warp divergence by using the simplest oblivious network (alternating even/odd adjacent swaps for $N - 1$ stages).
- **Exact Failure Mode (`breaks_at`):**
  Although branchless, parallel stage depth scales linearly as $N - 1$ and comparators scale quadratically as $N(N-1)/2$:
  - At $N = 64$: `63` parallel stages (`3.0x` deeper than Bitonic's `21`, `5.7x` deeper than Bitonic Top-2's `11`) and `2,016` comparators (`16.1x` more than Bitonic Top-2's `125`).
  - At $N = 128$: `127` parallel stages (`4.5x` deeper than Bitonic's `28`, `9.8x` deeper than Bitonic Top-2's `13`) and `8,128` comparators (`32.1x` more than Bitonic Top-2's `253`).
- **Fix:** Use Batcher Bitonic ($O(\log^2 N)$ depth) or Bitonic Top-K Merger ($m(m+1)/2 + (k-m)(m+1)$ depth).

---

## 3. `[NOT PROMISING]` Zero-Padding Non-Power-of-2 Expert Counts (`pad_val = 0.0`)
- **Idea:** When an MoE layer has a non-power-of-2 expert count (e.g., $N = 10$ or $N = 12$ experts), pad the logit vector to $N' = 16$ with `0.0` before running the bitonic network.
- **Exact Failure Mode (`breaks_at`):**
  Pre-softmax router logits are routinely negative (e.g., mean `-2.0`). Any zero-padded dummy wire (`0.0`) beats every negative real expert logit, causing the Top-2 router to **silently route tokens to phantom experts `10..15`** (`zero_pad_corrupted = True` on 64/64 test tokens in `sim.py`).
- **Fix:** Always pad descending Top-K networks with `-inf` (and ascending sorts with `+inf`), guaranteeing dummy wires sink unconditionally to the discarded bottom half (`neg_inf_pad_exact = True`).
