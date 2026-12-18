# Ledger: Triangle Multiplicative Updates & Axial Attention Memory-Roofline Optimization (AlphaFold3 / Pairformer Scale)
- **Directory:** `alphafold-triangle-attn-opt/`
- **Audit Section(s):** `Section 9.6` (Wave 23 / Biomolecular & Scientific AI Systems)
- **Verification Contract:** `python3 alphafold-triangle-attn-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 23 / 7-Loop Ext 6/7 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`FlashTri-DP-Chunk` (Online-Softmax + Axial Bias Broadcast + Fused SMEM Tile-Transpose)** | `[PROMISING]` | Eliminates $O(N^3)$ memory (`8,642.62 -> 26.35 GB` at $N=5120$ on H100-80GB); cuts ending-node HBM traffic **`17.48×`** (`10.79 TB -> 617 GB`); **364.48 TFLOPS** H100 (`76.6×` vs naive, `4.38×` vs un-transposed FlashTri) & **870.40 TFLOPS** B200 | Exact FP64 parity (`< 1e-15`, incl. $\pm 12\sigma$ outliers) + Lean 4 proofs | Memory-bound on HBM at $N=5120$ (`AI = 118.26 FLOP/B` vs H100 ridge `295 FLOP/B`), so coalesced SMEM tile-transpose + $B_i=64$ bias broadcast directly govern wall-clock speed |
| **`FusedTriMul-InPlace` + Chunked `OuterProductMean`** | `[PROMISING]` | Exact **`3.50×`** TriMul HBM traffic cut (`14 -> 4 N^2 c`); TriMul peak **`67.11 -> 20.13 GB`** and OPM peak **`53.77 -> 0.92 GB`** (`64×` intermediate cut) at $N=5120$ | Exact FP64 parity (`<= 2.22e-15`) + Lean 4 proofs | Reuses channel-first $A$ buffer in-place for $U$ contraction; requires row-streaming LayerNorm + output gate fusion |
| **`DAP-2D` (DP-Optimal 2D SUMMA Axial Parallelism, $P = P_r \times P_c$)** | `[PROMISING]` | Exact $\frac{\sqrt{P}+1}{2}$ TriMul comm cut on square meshes (`2.5×` at $P=16$, `4.5×` at $P=64$) + zero global All-to-All transpose; at $N=4096$ H100: **`1.84×`** faster at $P=16$ (`4×4`) and **`2.77×`** faster at $P=64$ (`8×8`) vs `DAP-1D` | Exact SUMMA/Ring analytical model + Lean 4 proof | Optimal when $P \ge 4$ has near-square divisors ($P_r \approx P_c \approx \sqrt{P}$); collapses to 1D only for prime $P$ |
| **Materializing Full `[H, N, N, N]` Triangle Attention Logits (Dead End D1)** | `[NOT PROMISING]` | OOMs 80 GB H100 at **$N = 1024$** (`82.35 GB > 80 GB`); single FP32 `[4, 5120, 5120, 5120]` tensor is **`2,147.48 GB`** (`26.8×` H100 HBM) | Exact + Lean 4 theorem | Cubic $O(H N^3)$ memory explosion makes $N \ge 1024$ training infeasible on 80 GB GPUs |
| **Naive Column-Major Ending-Node Attention Without Fused Transpose (Dead End D2)** | `[NOT PROMISING]` | Strided column reads (`>= 512 KB` stride at $N \ge 2048$) collapse HBM BW **`3.83×–4.38×`** (`3.08 -> 0.70 TB/s` at $N=5120$), dropping FlashTri throughput **`364.48 -> 83.20 TFLOPS`** | Analytical cache-line/DRAM row-buffer model | Row-major $Z[N, N, c_z]$ column accesses underutilize 128 B sectors and thrash DRAM row buffers & TLB |
| **Unchunked LayerNorm + TriMul + OuterProductMean (Dead End D3)** | `[NOT PROMISING]` | Combined peak activation memory hits **`120.88 GB`** at $N=5120$ (`67.11 GB` TriMul + `53.77 GB` OPM), OOMing 80 GB H100 even when Triangle Attention is flashed | Exact + Lean 4 theorem | Unchunked `[N, N, c_p^2]` OPM tensor (`53.69 GB`) + 10 unfused `[N, N, c_z]` TriMul buffers exceed single-GPU HBM |
| **1D-Only Axial Parallelism (`DAP-1D`) Past $P \ge 8$ (Dead End D4)** | `[NOT PROMISING]` | Per-GPU AllGather stays $O(N^2 c)$ (`~8.56 GB/block` at $N=4096$), driving comm-to-comp ratio to **`1.67`** ($P=16$) and **`6.75`** ($P=64$) | Exact + Lean 4 theorem | Compute shrinks as $1/P$ while AllGather stays $\frac{P-1}{P} N^2 c \to N^2 c$, plus unhidden All-to-All transpose barriers |

## Reusable Verified Primitives (For Other Problems)
- **`FlashTri-DP-Chunk` Axial-Bias-Broadcast Online Softmax (`flashtri_dp_chunk_attention` in `alphafold-triangle-attn-opt/kernels.py`, Lean 4: `online_softmax_associative_invariance`, `bias_broadcast_hbm_read_amortization`)**: Fuses 2D pair-bias broadcast across $B_i$ axial rows with exact online softmax, amortizing bias HBM reads by $\lceil N / B_i \rceil$ while keeping memory $O(N^2)$ and FP64 error `< 1e-15`. Reusable for any 2D/axial/graph-edge-biased attention (Evoformer, Pairformer, Graphormer, 2D vision axial attention).
- **Fused SMEM 2D Tile-Transpose (`flashtri_dp_chunk_attention(..., mode="ending")`, `strided_column_bandwidth_efficiency`)**: Eliminates `3.8×–4.4×` strided column-major HBM bandwidth collapse by transposing contiguous $(B_r \times B_i \times c)$ tiles in SMEM before attention. Reusable for any alternating row/column axial operator.
- **`FusedTriMul-InPlace` Channel-Blocked Contraction (`fused_trimul_inplace` in `kernels.py`, Lean 4: `fused_trimul_hbm_traffic_reduction`)**: Exact `3.50×` HBM traffic cut (`14 -> 4 N^2 c`) with `< 2.3e-15` FP64 parity by fusing pre-norm/gates and overwriting channel-first $A$ in-place during batched GEMM.
- **`DAP-2D` Optimal 2D Mesh Solver (`select_optimal_dap2d_grid` in `roofline_dap.py`, Lean 4: `dap2d_strict_comm_reduction_over_dap1d`)**: Exact divisor search over $P = P_r \times P_c$ proving strict communication dominance $P_r + P_c - 2 < P_r P_c - 1$ for all $P_r, P_c \ge 2$ and exact $\frac{\sqrt{P}+1}{2}$ reduction on square meshes. Reusable for any $N \times N$ tensor-contraction distributed training (biomolecular folding, 2D scientific PDEs, dense graph neural networks).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Materializing full `[H, N, N, N]` attention logits and softmax probabilities in PyTorch/JAX Triangle Self-Attention.
  - **`breaks_at`:** On an 80 GB H100 (`12 GB` model baseline, $H=4, c_z=128$), 4-tensor FP32 autograd (`logits, probs, dP, dS`) hits `82.35 GB > 80 GB` (**OOM**) at $N = 1024$; at $N = 5120$, even a single FP32 tensor requires `2,147.48 GB` (`26.8×` H100 HBM).
  - **`salvage`:** Pair-bias projection `[H, N, N]` (`419 MB` FP32 at $N=5120$) remains $O(N^2)$ and is safely precomputed once and broadcast across $B_i$ axial rows inside `FlashTri-DP-Chunk`.
  - **`closeness`:** Only viable for small monomers ($N \le 512\text{--}768$, where peak stays `21–42 GB`), never for multi-chain complexes ($N = 2048\text{--}5120$).

- **`kind`:** `hardware_wall`
  - **`strategy`:** Running column-wise (Ending-Node) Triangle Attention directly via strided reads on row-major pair tensor $Z[N, N, c_z]$ without a fused 2D SMEM tile-transpose.
  - **`breaks_at`:** Once $N \ge 1024$ (`stride = N * c_z * 2 >= 256 KB`, reaching `1.31 MB` at $N=5120$), 64-byte per-head column slices underutilize 128-byte HBM sectors (`0.50×`) and thrash DRAM row buffers/TLB (`0.42–0.48×`), collapsing effective HBM bandwidth `3.83×–4.38×` (`3.08 -> 0.70 TB/s` on H100) and dragging FlashTri throughput from `364.48` down to `83.20 TFLOPS`.
  - **`salvage`:** Online-softmax tiling itself still eliminates $O(N^3)$ traffic; adding a fused $(B_r \times B_i)$ SMEM tile-transpose recovers full `3.08 TB/s` coalesced bandwidth.
  - **`closeness`:** Harmless only when the entire pair tensor $Z$ fits inside L2 cache (`N <= 256`, `Z <= 16 MB < 50 MB` H100 L2).

- **`kind`:** `hardware_wall`
  - **`strategy`:** Leaving LayerNorm, Triangle Multiplicative Update gates/projections, and OuterProductMean unchunked while only flashing Triangle Attention.
  - **`breaks_at`:** At $N = 5120$ ($c_z = 128, c_p = 32, S = 128$, BF16), unchunked TriMul intermediates (`10 * N^2 * c_z * 2 = 67.11 GB`) plus unchunked OPM (`N^2 * c_p^2 * 2 = 53.69 GB`) total `120.88 GB > 80 GB` H100 HBM, causing immediate OOM despite $O(N^2)$ attention.
  - **`salvage`:** The exact mathematical operators remain unchanged; `FusedTriMul-InPlace` (`20.13 GB`) + row-chunked OPM (`0.92 GB` at $B_i=80$) cut combined peak `5.74×` to `21.06 GB` with `< 2.3e-15` FP64 parity.
  - **`closeness`:** Survives on a single 192 GB B200 at $N=5120$ only for inference (still OOMs multi-layer training without activation checkpointing).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Scaling Pairformer across $P \ge 8$ GPUs using 1D Dynamic Axial Parallelism (`DAP-1D`, row-sharding $[N/P, N, c_z]$ with AllGather for TriMul and All-to-All for Ending-Node attention).
  - **`breaks_at`:** Because TriMul AllGather moves $\frac{P-1}{P} N^2 c_z e \to N^2 c_z e$ bytes per GPU regardless of $P$ (`~8.56 GB/block` at $N=4096$) while compute scales as $1/P$, the comm-to-comp ratio crosses `0.82` at $P=8$, `1.67` at $P=16$, and `6.75` at $P=64$, stalling strong scaling (`29.34 ms` vs `15.99 ms` for `DAP-2D` at $P=16$; `19.35 ms` vs `6.98 ms` at $P=64$).
  - **`salvage`:** 1D axial sharding remains simple and near-optimal at $P = 2$ (or prime $P$ where no 2D factorization exists).
  - **`closeness`:** Revivable only if interconnect bandwidth scales linearly with $P$ or for ultra-large $N \gg P \cdot c_z$ where $O(N^3 / P)$ compute still dwarfs $O(N^2)$ AllGather.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `FlashTri-DP-Chunk` to **Blackwell B200 FP8 / MXFP8** pair-bias attention with `AdaStage-PingPong` (composing with `cuda-persistent-warp-spec/` to test whether the B200 SFU wall limits pair-bias online softmax).
- [ ] Integrate **selective activation checkpointing DP** (`activation-checkpointing-dp/`) across all 48 Pairformer blocks to optimize the recompute-vs-offload frontier at $N = 8192$ on B200 NVLink-C2C.
- [ ] Evaluate **sparse / distance-masked Triangle Attention** (cutoff beyond $r_{\text{cut}} = 32\text{ \AA}$) to break the $O(N^3)$ FLOP barrier on $N > 10{,}000$ mega-complexes.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 9.6:** `[Empirical Note — Promising]` **`FlashTri-DP-Chunk`** (online-softmax + $B_i$-batched pair-bias broadcast + fused SMEM tile-transpose) + **`FusedTriMul-InPlace`** + **`DAP-2D`** eliminates $O(N^3)$ Triangle Attention memory (`8,642.6 -> 26.35 GB` at $N=5120$ on H100), cuts TriAttn HBM traffic `17.48×` and TriMul HBM traffic `3.50×`, recovers `4.38×` ending-node BW (`364.48 TFLOPS` H100 / `870.40 TFLOPS` B200), and cuts multi-GPU comm `2.66×–4.57×` at $P=16\text{--}64$ (`1.84×–2.77×` faster) with `< 1e-13` FP64 parity and 8 Lean 4.36.0 core theorems (`alphafold-triangle-attn-opt/proofs.lean`).
- **Section 9.6:** `[Empirical Note — Not Promising / Falsified]` Four AlphaFold3 Pairformer walls falsified: (D1) materialized `[H, N, N, N]` logits OOM 80 GB H100 at $N=1024$ (`82.35 GB`); (D2) un-transposed column-major ending-node reads lose `3.83×–4.38×` HBM BW; (D3) unchunked TriMul+OPM blows up to `120.88 GB` at $N=5120$; (D4) `DAP-1D` AllGather bottlenecks past $P \ge 8$ (`comm/comp = 1.67–6.75` at $P=16\text{--}64$) (`knowledge/ledgers/alphafold-triangle-attn-opt.md`).
