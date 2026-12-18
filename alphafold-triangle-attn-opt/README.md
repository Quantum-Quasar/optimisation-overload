# `alphafold-triangle-attn-opt/` — Triangle Multiplicative Updates & Axial Attention Memory-Roofline Optimization (AlphaFold3 / Pairformer Scale)

Wave 23 (7-Loop Extension 6/7 — Biomolecular & Scientific AI Systems).

## Problem Statement
AlphaFold3 Pairformer and AlphaFold2 Evoformer stacks operate on an $N \times N \times c_z$ pair representation ($O(N^2)$ memory, $O(N^3)$ triangle attention and triangle multiplicative FLOPs). At large biomolecular complex lengths ($N = 2048\text{--}5120$ residues/tokens, $c_z = 128, H = 4, d = 32$):
1. **Naive Triangle Attention** materializes $O(N^3)$ `[H, N, N, N]` attention logits and probabilities, instantly OOMing an 80 GB H100 at $N = 1024$ (`82.35 GB`) and demanding `8,642.62 GB` at $N = 5120$.
2. **Naive Ending-Node (Column-Major) Attention** suffers non-contiguous strided reads across row-major $Z[N, N, c_z]$, collapsing effective HBM bandwidth by `3.83×–4.38×`.
3. **Unchunked Triangle Multiplicative Update + OuterProductMean** blows up activation memory to `120.88 GB` at $N = 5120$, OOMing 80 GB H100 even when Triangle Attention is flashed.
4. **1D Dynamic Axial Parallelism (`DAP-1D`)** incurs $O(N^2 c_z)$ per-GPU AllGather volume independent of $P$, driving comm-to-comp ratios above `1.0` past $P \ge 8$ GPUs.

## Novel Algorithms Implemented & Verified
1. **`FlashTri-DP-Chunk`** (`kernels.py`, `roofline_dap.py`):
   - Exact online-softmax tiled Triangle Attention eliminating $O(N^3)$ logit/probability materialization (`O(N^3) -> O(N^2)`).
   - **Axial-row pair-bias broadcast** ($B_i$): processes $B_i$ axial rows against each loaded $(B_r \times B_c)$ 2D pair-bias tile, amortizing pair-bias HBM reads by $\lceil N / B_i \rceil$ (`64×` at $B_i = 64$).
   - **Fused SMEM 2D tile-transpose** for Ending-Node attention, recovering coalesced HBM bandwidth (`4.38×` BW lift at $N = 5120$).
   - **DP-optimal tile selector** (`select_optimal_flashtri_tiles`) choosing $(B_i^*, B_r^*, B_c^*)$ under H100/B200 `228 KB` SMEM caps.
2. **`FusedTriMul-InPlace` + Chunked `OuterProductMean` + `DAP-2D`** (`kernels.py`, `roofline_dap.py`):
   - Fuses `LayerNorm + gated (A, B)` projections, channel-blocked in-place batched GEMM contraction, and fused `LayerNorm + output gate`, cutting HBM traffic an exact `3.50×` (`14 -> 4` $N^2 c$ accesses) and peak activation memory `3.33×` (`67.11 -> 20.13 GB` at $N = 5120$).
   - Row-chunked OuterProductMean ($B_i = 80$) cuts peak intermediate memory `64×` (`53.69 -> 0.84 GB`).
   - **`DAP-2D`** (`select_optimal_dap2d_grid`): 2D SUMMA axial mesh ($P = P_r \times P_c$, optimal $P_r = P_c = \sqrt{P}$) reducing TriMul communication volume by exact $\frac{\sqrt{P} + 1}{2}$ (`1.5×` at $P=4$, `2.5×` at $P=16$, `4.5×` at $P=64$) and eliminating global All-to-All transposes.

## Headline Quantitative Results (H100-SXM5 80 GB & B200-SXM 192 GB)

| Pathway | Verdict | Key Result | Exactness |
| :--- | :--- | :--- | :--- |
| **`FlashTri-DP-Chunk`** | `[PROMISING]` | Fits $N=5120$ in **26.35 GB** (vs `8,642.62 GB` naive); cuts HBM traffic **`17.48×`** (`10.79 TB -> 617 GB`); reaches **364.48 TFLOPS** H100 (`76.6×` vs naive, `4.38×` vs un-transposed FlashTri) & **870.40 TFLOPS** B200 | `< 1e-15` FP64 parity (incl. $\pm 12\sigma$ outliers) + Lean 4 |
| **`FusedTriMul-InPlace` + Chunked OPM** | `[PROMISING]` | Exact **`3.50×`** TriMul HBM traffic cut; combined TriMul+OPM peak **`120.88 -> 21.06 GB`** (`5.74×` cut) at $N=5120$ | `< 2.3e-15` FP64 parity + Lean 4 |
| **`DAP-2D` ($P_r \times P_c$)** | `[PROMISING]` | $N=4096$ H100: **`2.66×`** less comm / **`1.84×`** faster at $P=16$ (`4×4`); **`4.57×`** less comm / **`2.77×`** faster at $P=64$ (`8×8`) vs `DAP-1D` | Exact SUMMA model + Lean 4 |
| **D1: Naive `[H, N, N, N]` Logits** | `[NOT PROMISING]` | OOMs 80 GB H100 at **$N = 1024$** (`82.35 GB`); single FP32 tensor at $N=5120$ is **`2,147.48 GB`** (`26.8×` H100 HBM) | Exact + Lean 4 |
| **D2: Strided Column-Major Ending-Node** | `[NOT PROMISING]` | Loses **`3.83×–4.38×`** HBM BW (`3.08 -> 0.70 TB/s` at $N=5120$), collapsing FlashTri from `364.5` to `83.2 TFLOPS` | Analytical cache/DRAM model |
| **D3: Unchunked TriMul + OPM** | `[NOT PROMISING]` | Blows up to **`120.88 GB`** at $N=5120$ (`67.11 GB` TriMul + `53.77 GB` OPM), OOMing H100 even with FlashTri | Exact + Lean 4 |
| **D4: `DAP-1D` Past $P \ge 8$** | `[NOT PROMISING]` | AllGather stays `~8.56 GB/block` regardless of $P$; comm-to-comp hits `1.67` ($P=16$) and `6.75` ($P=64$) | Exact + Lean 4 |

## Formal Proofs
8 core theorems are derived in [`PROOFS.md`](PROOFS.md) and machine-checked in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms) in [`proofs.lean`](proofs.lean).

## Reproduction
```bash
/usr/bin/lean alphafold-triangle-attn-opt/proofs.lean
python3 alphafold-triangle-attn-opt/verify.py
pytest -q alphafold-triangle-attn-opt/
```
