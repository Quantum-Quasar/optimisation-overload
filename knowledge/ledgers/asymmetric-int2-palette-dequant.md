# Ledger: Non-Uniform K-Means 2-Bit Palette Compression & Warp-Shuffle Register-LUT Dequantization
- **Directory:** `asymmetric-int2-palette-dequant/`
- **Audit Section(s):** Wave 51 — Asymmetric 2-Bit K-Means Palette Compression & Warp-Shuffle Register-LUT Dequantization
- **Verification Contract:** `python3 asymmetric-int2-palette-dequant/verify.py` (`PASS`) + `/usr/bin/lean asymmetric-int2-palette-dequant/proofs.lean` (`PASS`, 9 theorems, 0 `sorry`) + `pytest -q asymmetric-int2-palette-dequant/` (`PASS`)
- **Last Updated:** Wave 51 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Asym-KMeans2-LloydMax-Palette`** ($G=256$, 4 FP16 centroids, `2.25 bpp`) | `[PROMISING]` | Weight MSE **`0.08721`** (`6.81x` < Uniform-Sym, `5.85x` < Uniform-Asym); 1T LLM = **`281.25 GB`** (fits 1x 8x80GB node with `358.75 GB` KV free). | `0` bit-pack mismatches + 9 Lean 4.36.0 theorems. | Optimal for memory-capacity- and bandwidth-bound 1T-parameter single-node serving. |
| **`WarpShuffle-RegLUT-INT2-Dequant`** (`2x32b` Reg-LUT + `__shfl_sync`) | `[PROMISING]` | **`0` SMEM traffic**, `1.00x` replay factor, **`80.0 tok/s`** 1T batch-1 decode (**`6.79x`** FP16, **`2.33x`** vs SMEM-LUT). | Exact register-packing & speedup proofs in Lean 4. | Eliminates SMEM bank conflicts completely by keeping all 4 centroids in 2 warp registers. |
| **`Uniform-Sym-INT2-AbsMax`** (Dead End D1) | `[NOT PROMISING]` | Weight MSE explodes to **`0.59436`** (`6.81x` worse than KMeans2) when $\pm 4.5\sigma$ outliers stretch the uniform grid. | Deterministic counterexample (`seed=2026`). | Uniform 2-bit grids waste outer levels on rare outliers and collapse the dense core. |
| **`SharedMem-LUT-2Bit-Dequant`** (Dead End D2) | `[NOT PROMISING]` | **`7.25x`** average SMEM bank-conflict replay factor caps decode at `34.3 tok/s` (`2.33x` slower than WarpShuffle). | Deterministic 32-lane warp conflict sim + Lean 4 bound. | Random per-group 2-bit gathers collide across SMEM banks and stall tensor cores. |

## Reusable Verified Primitives (For Other Problems)
- **`16-Weight/uint32 Bit-Packer + WarpShuffle Register-LUT` (`pack_int2_u32`, `warp_shuffle_reglut_dequant`)**: Zero-waste 2-bit packing paired with 2-register (`64-bit`) palette broadcast eliminating SMEM bank conflicts on any 2-bit codebook format.
- **`Quantile-Seeded 1D Lloyd-Max K-Means` (`fit_kmeans_1d_4`)**: Fast 12-iteration non-uniform 4-level quantizer immune to outlier grid stretching.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Uniform-Sym-INT2-AbsMax` — quantize $G=256$ weight groups uniformly onto $\{-1.5, -0.5, +0.5, +1.5\} \cdot \Delta$ using group absmax.
  - **`breaks_at`:** Two $\pm 4.5\sigma$ outlier weights in a 256-element group inflate $\Delta$ by `~3x`, collapsing `>80%` of normal weights into the inner two levels and driving MSE to `0.59436` (`6.81x` worse than `Asym-KMeans2`).
  - **`salvage`:** 16-weight/uint32 bit-packing remains unchanged when replacing the uniform grid with a learned 4-entry FP16 palette.
  - **`closeness`:** Viable only after aggressive outlier clipping (`< 2.5 sigma`) or Hadamard pre-rotation of weights.

- **`kind`:** `hardware_wall`
  - **`strategy`:** `SharedMem-LUT-2Bit-Dequant` — store per-group 4-entry FP16 palettes in GPU Shared Memory and gather via 2-bit indices across 32 warp lanes.
  - **`breaks_at`:** Multi-group warp gathers hit an average **`7.25x` SMEM bank-conflict replay factor**, throttling HBM decode roofline efficiency from `84%` down to `36%` (`34.3` vs `80.0 tok/s`).
  - **`salvage`:** The 4-entry FP16 palette representation is only 64 bits (`2 x 32-bit` registers), so it never needs to live in SMEM.
  - **`closeness`:** Revived immediately by moving the palette into warp registers via `__shfl_sync` / `PRMT` (`WarpShuffle-RegLUT-INT2-Dequant`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `WarpShuffle-RegLUT-INT2-Dequant` with 2:4 structured sparsity to push 1T-parameter serving below `180 GB` (fitting on a single 4x80GB node).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 51 / Asymmetric INT2 Palette Dequant:** `[Empirical Note — Promising]` `Asym-KMeans2-LloydMax-Palette` + `WarpShuffle-RegLUT-INT2-Dequant` (`asymmetric-int2-palette-dequant/`) cut weight MSE `6.81x` vs uniform INT2 (`0.08721` vs `0.59436`), compress 1T params to `281.25 GB` (fitting a single 8x80GB node with `358.75 GB` KV free), and achieve `80.0 tok/s` batch-1 decode (`6.79x` FP16, `2.33x` vs SMEM-LUT; 9 Lean 4.36.0 theorems).
- **Wave 51 / Asymmetric INT2 Palette Dequant:** `[Empirical Note — Not Promising / Falsified]` Uniform symmetric absmax INT2 blows up MSE `6.81x` under $\pm 4.5\sigma$ outliers, and SMEM-LUT dequantization hits a `7.25x` bank-conflict replay wall (`34.3 tok/s`).
