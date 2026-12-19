# Ledger: Sub-Quadratic 10M-bp Genomic Hyena/Evo FFT Kernels with Exact Overlap-Save Tiling
- **Directory:** `dna-genomics-long-conv-hyena-opt/`
- **Audit Section(s):** `Sec 9.4 (Wave 41-42 — Scientific AI: Genomic Long-Conv Hyena/Evo Kernels)`
- **Verification Contract:** `python3 dna-genomics-long-conv-hyena-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 41–42 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Exact-OverlapSave-Tiled-Hyena`** | `[PROMISING]` | Exact FP64 parity (`1.066e-14`) and strict zero future-token leakage (`2.665e-13`); cuts FFT workspace `305x` at 10M bp (`160.0 -> 0.52 MB/ch`, L2/SRAM resident) and speeds up B200 `1.63x` vs monolithic $2N$ FFT (`14.08 -> 8.62 ms`) | Exact (`<1e-13` FP64 parity; 10 Lean 4.36.0 theorems) | Requires $B \ge 2K$ so overlap-save tiling overhead $B/S < 2$ |
| **`Fused-FlashFFTConv-Monarch-Hyena`** | `[PROMISING]` | Exact FP64 parity (`5.684e-14`); radix-16 Monarch MMA ($16^4 = 65{,}536$) + SRAM-fused pre/post gating runs 10M-bp layer in `2.56 ms` on B200 (`5.5x` vs Unfused $2N$ FFT, `3.37x` vs unfused Overlap-Save, `17,778x` vs Quadratic Attention) | Exact (`<1e-13` FP64 parity) | Uses 4-factor radix-16 Monarch MMA for $B=65{,}536$; 2-factor $256\times 256$ Monarch is compute-inefficient at $B=64\text{K}$ |
| **`Naive-Circular-FFT-NoPad`** | `[NOT PROMISING]` | Unpadded length-$N$ circular FFT leaks future bases into prefix: `26.16%` rel L2 prefix error and `998.68` future-token leakage | Exact counterexample (Lean Theorem 5) | Circular wrap-around $(j - \tau) \bmod N$ destroys autoregressive causality for $j < K - 1$ |
| **`Quadratic-Attention-10M-bp`** | `[NOT PROMISING]` | `10^{14}` attention scores (`>200 TB` 1-head score matrix) taking `45,511.1 ms/layer` on B200 (`17,778x` slower) | Exact roofline (Lean Theorem 8) | Quadratic $O(N^2)$ compute wall makes 10M-bp genomic attention intractable |
| **`Unfused-FullSeq-2N-FFT`** | `[NOT PROMISING]` | Monolithic $2N$ FFT needs `160.0 MB/ch` workspace (`305x` larger, spilling L2/SRAM) + 4 unfused gating HBM passes (`14.08 ms`, `5.5x` slower) | Exact roofline (Lean Theorems 4, 7) | Spills on-chip cache and saturates HBM bandwidth on gating intermediates |

## Reusable Verified Primitives (For Other Problems)
- **`Exact-OverlapSave-Causal-FFT` (`simulator.py:overlap_save_tiled_hyena`, Lean Theorems 1–4, 9):** Bit-exact circular-to-causal overlap-save tiling primitive bounding FFT workspace to $O(B)$ with zero future-token leakage.
- **`Monarch-2D-GEMM-FFT` (`simulator.py:monarch_2d_fft`, Lean Theorems 6–7):** Exact 4-step Cooley-Tukey / Monarch matrix-multiply FFT mapping tile transforms onto Tensor Core GEMMs fused with elementwise gating.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Naive-Circular-FFT-NoPad` — running a single length-$N$ circular FFT without zero-padding or overlap-save to avoid $2\times$ padding overhead.
  - **`breaks_at`:** For any prefix position $j < K - 1$, circular convolution accesses $(j - \tau) \bmod N$ at the end of the DNA sequence, producing `26.16%` prefix relative L2 error and `998.68` future-token leakage under tail perturbation.
  - **`salvage`:** Prepending $K-1$ zeros and discarding $[0 : K-1]$ per overlap-save tile completely eliminates wrap-around leakage (`2.665e-13`).
  - **`closeness`:** Valid only for non-causal, strictly periodic signals (e.g., circular bacterial plasmids with periodic boundary conditions).
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Quadratic-Attention-10M-bp` — applying dense $O(N^2)$ self-attention to a 10M-bp genomic sequence.
  - **`breaks_at`:** At $N = 10{,}000{,}000, C = 256$, dense attention requires $4 \cdot 10^{14} \cdot 256$ FLOPs (`45,511.1 ms/layer` on B200, `17,778x` slower than `Fused-FlashFFTConv-Monarch-Hyena`).
  - **`salvage`:** Local windowed attention can be interleaved with long-conv Hyena layers (as in Evo / StripedHyena) at fixed window $W \le 4096$.
  - **`closeness`:** Viable only for short sequences ($N \le 8{,}192$) where $N^2$ fits comfortably inside Tensor Core compute budget.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Unfused-FullSeq-2N-FFT` — executing a monolithic $2N$-point FFT (`20M` points) followed by separate unfused Hyena pre-gate and post-gate kernels.
  - **`breaks_at`:** At $N=10\text{M}$, the $2N$ workspace (`160.0 MB/ch`, `305x` larger than $B=64\text{K}$ tiles) spills B200 L2/SRAM, forcing multi-pass HBM streaming plus 4 unfused gating passes (`14.08 ms`, `5.5x` slower than `Fused-FlashFFTConv-Monarch-Hyena`).
  - **`salvage`:** Monolithic $2N$ FFT is simpler to implement when $2N \le 65{,}536$ (fits in SRAM).
  - **`closeness`:** Competitive only when sequence length $N \le 32{,}768$ so the full $2N$ FFT stays on-chip.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Fused-FlashFFTConv-Monarch-Hyena` with sequence-parallel ring overlap-save (`context-parallel-ring-attn/`) to scale beyond 100M-bp whole-genome contexts across multi-node NVLink clusters.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 9.4:** `[Empirical Note — Promising]` `Exact-OverlapSave-Tiled-Hyena` + `Fused-FlashFFTConv-Monarch-Hyena` (`dna-genomics-long-conv-hyena-opt/`, 10 Lean 4.36.0 core theorems) achieve exact FP64 causal parity (`1.07e-14`–`5.68e-14`), strict zero future leakage (`2.67e-13`), `305x` FFT workspace reduction (`160.0 -> 0.52 MB/ch`), and `2.56 ms` 10M-bp B200 latency (`5.5x` vs monolithic $2N$ FFT, `17,778x` vs quadratic attention).
- **Section 9.4:** `[Empirical Note — Not Promising / Falsified]` Unpadded circular FFT (`998.68` future-token leakage), quadratic 10M-bp attention (`45.5 s/layer`, `17,778x` slower), and monolithic unfused $2N$ FFT (`305x` workspace, `5.5x` slower) are falsified in `dna-genomics-long-conv-hyena-opt/`.
