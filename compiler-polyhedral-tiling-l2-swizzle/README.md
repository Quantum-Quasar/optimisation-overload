# `compiler-polyhedral-tiling-l2-swizzle` (`L2Swizzle-TileOpt`)

Optimizing persistent CTA swizzle group-width `G*` and 2D polyhedral tile dimensions `(BM, BN, BK)` for H100 SXM5 (`50 MiB` L2, `132` SMs) to maximize L2 cache hit rate and minimize HBM3 DRAM traffic in large BF16 GEMMs, pairing pure Lean 4 `Init` formal proofs with a deterministic 50 MiB LRU L2 cache-trace simulator.

## Lean 4 Theorem Inventory (`proofs.lean` — 10 Pure `Init` Theorems, `0 Mathlib`, `0 sorry`, `0 axioms`)
1. `square_tile_perimeter_minimizer`: AM-GM in `Nat`: `4 * (bm * bn) <= (bm + bn) * (bm + bn)`, proving square tiles minimize operand perimeter per unit area.
2. `strict_perimeter_penalty_nonsquare`: For `bm ≠ bn`, `4 * (bm * bn) < (bm + bn) * (bm + bn)` (strict bandwidth penalty for rectangular tiles).
3. `arithmetic_intensity_lower_bound`: For BF16 tile `(bm, bn, bk)` with `bm >= s, bn >= s`, proves `s * Bytes <= 2 * FLOPs` (`AI >= s / 2` FLOPs/byte).
4. `l2_working_set_reuse_bound`: 2D CTA group reuse bound `G * bm + C * bn <= G * C * (bm + bn)`.
5. `h100_l2_50mib_capacity_threshold`: Concrete H100 50 MiB L2 capacity threshold (`G=8` fits at `50,331,648 <= 52,428,800` B; `G=16` overflows at `100,663,296` B).
6. `swizzled_dram_traffic_le_row_major`: Swizzled DRAM traffic `gm * sA + q * gn * sB <= gm * sA + (q * g) * gn * sB` for all `g >= 1`.
7. `swizzled_dram_traffic_strict_lt_row_major`: Strict DRAM dominance (`<`) whenever `g >= 2, q > 0, gn > 0, sB > 0`.
8. `swizzle_exact_g_fold_b_reduction`: Exact `G`-fold B-matrix DRAM re-fetch reduction `(q * g) * gn * sB = g * (q * gn * sB)`.
9. `oversized_swizzle_thrashing_penalty`: Strict DRAM regression when oversized `G` evicts A-strips across `gn >= 2` columns.
10. `polyhedral_mac_conservation`: Exact MAC count conservation `(gm * gn * gk) * (bm * bn * bk) = (gm * bm) * (gn * bn) * (gk * bk)`.

## Verified 50 MiB H100 L2 Trace Metrics (`sim.py`, `132` SMs, BF16)

| GEMM Shape | `row_major` (L2 Hit / DRAM) | `col_major` (L2 Hit / DRAM) | `naive_oversized_g` (L2 Hit / DRAM) | **`l2swizzle_tileopt`** (`G*`, L2 Hit / DRAM / vs RM) |
| :--- | :--- | :--- | :--- | :--- |
| `square_8192` (`8192³`) | `82.06%` / `2,332.0 MB` | `81.80%` / `2,364.0 MB` | `88.90%` / `1,492.0 MB` (`G=37`) | **`G*=14`**, **`90.56%`** / **`1,287.6 MB`** (**`1.81×`** less DRAM) |
| `tall_prefill_16384x4096` | `89.13%` / `1,464.0 MB` | `65.90%` / `4,318.0 MB` | `85.60%` / `1,898.0 MB` (`G=24`) | **`G*=8`**, **`90.19%`** / **`1,333.4 MB`** (**`1.10×`** vs RM, `3.24×` vs CM) |
| `wide_vocab_4096x16384` | `65.90%` / `4,318.0 MB` | `89.13%` / `1,464.0 MB` | `89.13%` / `1,464.0 MB` (`G=32`) | **`G*=14`**, **`90.01%`** / **`1,356.0 MB`** (**`3.18×`** less DRAM) |
| `massive_12288` (`12288²×8192`) | `74.81%` / `7,252.0 MB` | `74.57%` / `7,320.0 MB` | `88.61%` / `3,436.0 MB` (`G=37`) | **`G*=14`**, **`90.99%`** / **`2,780.0 MB`** (**`2.61×`** less DRAM) |

- **Equal-area tile shape diagnostic (`16,384` elems, `8192³`):** Square `128×128` achieves **`64.00` FLOPs/B** and **`935.25 MB`** DRAM vs. skinny `32×512` at **`30.12` FLOPs/B** (`2.125×` worse perimeter) and **`1,786.88 MB`** DRAM (`1.91×` worse).

## Reproduction Commands
```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/compiler-polyhedral-tiling-l2-swizzle
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
