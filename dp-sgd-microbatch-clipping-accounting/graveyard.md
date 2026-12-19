# Falsification Graveyard: Rejected DP-SGD Clipping & Accounting Designs

Every rejected design below was empirically tested in `sim.py` and verified in `verify.py` / `test_ghostclip.py`. Do not revive these approaches without fixing their exact `breaks_at` failure mode.

---

## 1. Naive Per-Example Weight-Gradient Materialization (`O(B * d_out * d_in)` Memory)
- **`kind`:** `hardware_wall`
- **`strategy`:** Materialize the full `(B, d_out, d_in)` tensor of per-example weight gradients via `einsum("bi,bj->bij", g, x)`, compute per-example L2 norms directly, clip, and sum.
- **`breaks_at`:** Memory scales linearly with batch size `B` (Lean 4 Theorem 8): for a single `4096 x 4096` Transformer MLP layer at `B = 256` (FP32), materializing per-example gradients consumes **`16.0 GiB`** for ONE layer alone (instantly OOMing an 80 GB GPU across a 32-layer model), whereas Ghost Clipping requires **`0.0625 GiB`** (**`256.0x` reduction**) with identical numerical output (`1.11e-16` max abs diff).
- **`salvage`:** Serves as the bit-exact mathematical reference oracle for unit testing Ghost Clipping.
- **`closeness`:** Viable only for tiny models (`P < 1M`) or tiny batch sizes (`B <= 4`).

## 2. Naive Microbatch-1 Sequential DP-SGD (`Microbatch-1`)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Avoid `O(B)` memory by looping sequentially over `B` individual examples (`batch_size = 1`), computing and clipping each example's weight gradient one at a time.
- **`breaks_at`:** Reads layer weights `B` separate times per optimizer step (`B * P` vs `1 * P`, Lean 4 Theorem 9) and replaces batched Tensor-Core GEMMs with memory-bound rank-1 outer products / GEMVs, running **`13.16x` slower** on CPU in `sim.py` (and `10x–40x` slower on GPUs) than Ghost Clipping at identical `1.11e-16` numerical output.
- **`salvage`:** Achieves `O(1)` per-example weight-gradient memory without modifying autograd hooks.
- **`closeness`:** Strictly dominated by Ghost Clipping on every linear/attention layer with `B >= 2`.

## 3. Naive Per-Step $(\epsilon_1, \delta_1)$ Conversion + Basic / Advanced Composition
- **`kind`:** `known_barrier`
- **`strategy`:** Convert each individual subsampled Gaussian DP-SGD step to $(\epsilon_1, \delta_1)$-DP and compose across `T` steps using Basic (`T * eps_1`) or Advanced Composition instead of composing in Rényi DP (RDP) first.
- **`breaks_at`:** At `q = 256 / 50000, sigma = 1.1, delta = 1e-5`, converting per-step loses subsampling amplification and incurs `log(1/delta_1)` overhead on every step: Basic Composition reports **`eps = 152.85`** at `T = 100` (`142.7x` looser than RDP `1.071`), **`1737.87`** at `T = 1000` (`1345.2x` looser than RDP `1.292`), and **`9420.89`** at `T = 5000` (**`4291.8x` looser** than RDP `2.195`).
- **`salvage`:** Basic/Advanced composition remain valid upper bounds for arbitrary non-Gaussian mechanisms without closed-form Rényi moments.
- **`closeness`:** Always compose additively in RDP (Lean 4 Theorem 6) and convert to $(\epsilon, \delta)$-DP once at the end.

## 4. Batch-Level Gradient Clipping (`batch_clip_invalid_dp`) & Over-Aggressive Clipping (`C = 0.01`)
- **`kind`:** `counterexample`
- **`strategy`:** (a) Clip only the *batch-averaged* gradient instead of per-example gradients to avoid per-example norm computation; or (b) set clip threshold overly small (`C = 0.01`) to shrink injected noise `sigma * C`.
- **`breaks_at`:**
  - **(a) Batch-level clipping:** Breaks $(\epsilon, \delta)$-DP completely (`eps = inf`): a single outlier example can dominate the batch direction before clipping, yielding unbounded per-example sensitivity (Lean 4 Theorem 10).
  - **(b) Over-aggressive clipping (`C = 0.01`):** Severe directional bias + step-size shrinkage collapses validation accuracy from **`87.30%`** (`C = 1.0`) to **`49.80%`** (random guessing) at the **exact same privacy budget** (`eps = 0.775`).
- **`salvage`:** Per-example clipping at `C ~ 1.0` preserves `87.30%` accuracy (`-2.15 pts` vs non-private `89.45%`) at strong `eps = 0.775` (`delta = 1e-5`).
- **`closeness`:** Tune `C` near the median per-example gradient norm (`0.5–2.0`) and never substitute batch clipping for per-example clipping.
