# `dna-genomics-long-conv-hyena-opt/` — 10M-bp Genomic Long-Conv Hyena/Evo FFT Kernels

Wave 41–42 Scientific AI Lab investigating sub-quadratic FFT-convolutional Hyena/Evo kernels for 10M-bp genomic sequences with exact circular-to-causal overlap-save tiling and Monarch Tensor-Core FFT fusion.

## Problem Statement
Modeling whole-chromosome 10M-bp genomic sequences is impossible with $O(N^2)$ attention (`45.5 s/layer` on B200), while monolithic $2N$-point FFTs spill GPU L2/SRAM (`160 MB/ch`) and incur repeated HBM passes for unfused Hyena gating. Dropping zero-padding (`Naive-Circular-FFT-NoPad`) breaks autoregressive causality by wrapping future nucleotides into the sequence prefix.

## Pathways Tested
- **`Exact-OverlapSave-Tiled-Hyena` (`[PROMISING]`):** Exact circular-to-causal overlap-save tiling ($B = 2K = 65{,}536$, $S = B - K + 1$) with `1.07e-14` FP64 parity, `2.67e-13` zero future leakage, and `305x` workspace reduction (`160.0 -> 0.52 MB/ch`).
- **`Fused-FlashFFTConv-Monarch-Hyena` (`[PROMISING]`):** Exact Monarch Tensor-Core FFT (`5.68e-14` parity; $16^4 = 65{,}536$ MMA) fused with Hyena pre/post gating (`2.56 ms` on B200: `5.5x` vs monolithic $2N$ FFT, `17,778x` vs quadratic attention).
- **`Naive-Circular-FFT-NoPad` (`[NOT PROMISING]`):** `26.16%` prefix error and `998.68` future-token leakage.
- **`Quadratic-Attention-10M-bp` (`[NOT PROMISING]`):** `45,511.1 ms/layer` (`17,778x` slower).
- **`Unfused-FullSeq-2N-FFT` (`[NOT PROMISING]`):** `160.0 MB/ch` workspace (`305x` larger) and `14.08 ms` (`5.5x` slower).

## Reproduction
```bash
/usr/bin/lean dna-genomics-long-conv-hyena-opt/proofs.lean
python3 dna-genomics-long-conv-hyena-opt/verify.py
pytest -q dna-genomics-long-conv-hyena-opt/
```
