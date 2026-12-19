# Non-Uniform K-Means 2-Bit Palette Compression & Warp-Shuffle Register-LUT Dequantization

Wave 51 research lab evaluating per-group ($G=256$) 1D K-means (Lloyd-Max) asymmetric 2-bit palette weight compression paired with zero-SMEM warp-shuffle register-LUT dequantization for single-node 1T-parameter LLM serving.

## Pathways Tested
1. **Novel Algorithm 1 — `Asym-KMeans2-LloydMax-Palette` (`[PROMISING]`):** Quantile-initialized 1D Lloyd-Max K-means ($K=4$ FP16 centroids per $G=256$ group, `2.25 bpp`, `16` weights/uint32).
2. **Novel Algorithm 2 — `WarpShuffle-RegLUT-INT2-Dequant` (`[PROMISING]`):** Packs the 4 FP16 palette entries into `2 x 32-bit` warp registers and dequantizes via `__shfl_sync`/`PRMT` with `0` SMEM transactions and `0` bank conflicts.
3. **Dead End D1 — `Uniform-Sym-INT2-AbsMax` (`[NOT PROMISING]`):** Naive uniform symmetric 2-bit absmax quantization where outliers stretch the grid and crush normal weights.
4. **Dead End D2 — `SharedMem-LUT-2Bit-Dequant` (`[NOT PROMISING]`):** Storing per-group palettes in GPU Shared Memory, triggering `7.25x` average warp bank-conflict replays.

## Headline Quantitative Results (Deterministic `seed=2026`, 1T Params on 8x80GB H100 Node)
| Pathway | Bits/Param | 1T Size (GB) | Weight MSE | SMEM Replay | 1T Batch-1 Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Asym-KMeans2` + `WarpShuffle-RegLUT` (C1/C2)** | **`2.25`** | **`281.25`** (`358.75 GB` KV free) | **`0.08721`** (`6.81x` < D1) | **`1.00x` (0 SMEM)** | **`80.0 tok/s`** (`6.79x` FP16) |
| `FP16` (Baseline) | `16.00` | `2000.0` (>3 nodes) | `0.00` | — | `11.8 tok/s` |
| `Uniform-Asym-MinMax` (Baseline) | `2.125` | `265.6` | `0.51007` (`5.85x` worse) | — | — |
| `Uniform-Sym-AbsMax` (D1) | `2.06` | `257.8` | `0.59436` (`6.81x` worse) | — | — |
| `SharedMem-LUT-2Bit` (D2) | `2.25` | `281.25` | `0.08721` | **`7.25x` conflict** | `34.3 tok/s` (`2.33x` slower) |

## Reproduction
```bash
/usr/bin/lean asymmetric-int2-palette-dequant/proofs.lean
python3 asymmetric-int2-palette-dequant/verify.py
pytest -q asymmetric-int2-palette-dequant/
```
