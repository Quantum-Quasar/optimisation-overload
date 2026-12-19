# Graveyard: Rejected & Failed Ternary LUT GEMM Designs

Every rejected design below was analyzed against `microsoft/BitNet`'s **TL1 (`g=2`) / TL2 (`g=3`)** sign-symmetry LUT kernels in `sim.py` and `proofs.lean`.

---

## 1. `[NOT PROMISING]` Unsigned Full `3^g` Lookup Table (No Sign Symmetry)
- **Design**: Storing all `3^g` signed ternary sums directly (`9` entries for `g=2`, `27` entries for `g=3`) without factoring out the leading sign bit.
- **Failure Mode (`breaks_at`)**: For `g = 3`, `27 > 16` **immediately spills** out of a single 16-byte AVX2 `pshufb` / ARM NEON `tbl` SIMD register, doubling LUT build additions and breaking single-instruction hardware LUT gather! Sign symmetry (`-w · x = -(w · x)`, Theorems 2–3) halves `27 -> 13 + 0 = 14 <= 16`.

---

## 2. `[NOT PROMISING]` Group Size `g = 4` (`TL4`) on 16-Byte SIMD Registers
- **Design**: Grouping 4 ternary weights into `(3^4 - 1)/2 = 40` non-zero sign-factored LUT entries (`41` total with `0`).
- **Failure Mode (`breaks_at`)**: Even after sign-symmetry halving, `41 > 16` spills out of a single 16-byte SIMD `pshufb`/`tbl` register (requiring 3x multi-register muxing per lookup) AND worsens bit-packing density vs TL2 (`7/4 = 1.750` bits/w = `9.14x` vs FP16, worse than TL2's `5/3 = 1.667` bits/w = `9.60x`!).
- **Verified Quantitative Evidence**: `LUT = 40 + 0 = 41 > 16` (`16B-SIMD = SPILL`), `HBM = 9.14x` vs TL2's **`9.60x`**.

---

## 3. `[NOT PROMISING]` Naive Add-Only Element-Wise Ternary GEMV (No LUT Grouping)
- **Design**: Eliminating multiplications via conditional add/sub per weight (`g = 1`) with 2-bit unpacked ternary weights (`2.0` bits/w).
- **Failure Mode (`breaks_at`)**: Performs `M * K` element-wise additions (`393,216` dense / `259,536` sparse at `512x768`) — **`2.94x` to `2.99x` more additions** than TL2 (`g = 3`) and `16.7%` larger weight footprint (`2.000` vs `1.667` bits/w).

---

## 4. `[NOT PROMISING]` Unamortized LUT GEMV on Tiny Output Dimension (`M < 5`)
- **Design**: Building per-group TL2 activation LUTs (`B_3 = 9` adds/group) for tiny output projections (`M = 2`).
- **Failure Mode (`breaks_at`)**: Formally proved in `proofs.lean` (Theorem 8: `lut_amortized_add_dominance`): TL2 beats naive add-only strictly iff `B_3 < M * (g - 1)`, i.e., `9 < 2M` (`M >= 5`). At `M = 2, K = 300`, `total_adds = 1,100 > 600` (`1.83x` slower than naive!).
