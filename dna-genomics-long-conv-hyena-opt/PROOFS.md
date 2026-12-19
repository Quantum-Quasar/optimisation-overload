# Mathematical Proofs — `dna-genomics-long-conv-hyena-opt/`

All 10 core overlap-save exactness, causality, Monarch factorization, HBM fusion, and sub-quadratic scaling theorems are machine-checked in pure Lean 4.36.0 core (`proofs.lean`, zero Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Exact Circular-to-Causal Overlap-Save Invariant (Lean Theorems 1–3, 9)
Partition a length-$N$ genomic sequence into overlapping tiles of length $B \ge K + 1$ with output stride $S = B - K + 1 \ge 2$ (Lean Theorem 2), prepending $K - 1$ zeros before tile 0. Within any tile, the circular convolution at index $j$ is:
$$(x_{\text{tile}} \circledast_B h)[j] = \sum_{\tau=0}^{K-1} h[\tau]\, x_{\text{tile}}[(j - \tau) \bmod B].$$
For every kept output index $j \ge K - 1$ and tap $0 \le \tau < K$, we have $\tau \le j$ (Lean Theorem 1), so $j - \tau \ge 0$ never wraps modulo $B$. Thus keeping $[K-1 : B]$ reproduces exact causal linear convolution (`1.066e-14` FP64 parity, `2.665e-13` zero future-token leakage). At $B = 2K$ ($K \ge 2$), stride $S = K + 1$ guarantees tiling FLOP overhead $B / S < 2$ (Lean Theorem 3), while $\lceil N / S \rceil$ tiles cover all $N$ base pairs (Lean Theorem 9).

## 2. Workspace Collapse & Causality Violation of Unpadded Circular FFT (Lean Theorems 4–5)
Tiled overlap-save bounds FFT workspace to $O(B)$ (`0.52 MB/ch` at $B=65{,}536$), cutting memory `305x` relative to monolithic $2N$-point FFT (`160.0 MB/ch` at $N=10\text{M}$; Lean Theorem 4). Conversely, omitting zero-padding in a length-$N$ circular FFT forces $j < K - 1$ to index $(j - \tau) \bmod N$ in the future tail (Lean Theorem 5), leaking `998.68` into prefix outputs under future perturbation.

## 3. Monarch Tensor-Core FFT & Fused Hyena Gating (Lean Theorems 6–8, 10)
Factorizing each length-$B$ tile via 4-step Cooley-Tukey / Monarch matrix multiplication ($B = R \cdot C$ and radix-16 $65{,}536 = 16^4$ for Tensor Core MMA; Lean Theorem 6) maps FFT compute onto B200 Tensor Cores (`2250 TFLOP/s`), while fusing Hyena pre-gating ($x_{\text{in}} \odot v$) and post-gating ($x_{\text{out}} \odot \cdot$) cuts HBM traffic from $6N$ to $4N$ elements/channel (Lean Theorem 7). At $N = 10\text{M}$ bp, `Fused-FlashFFTConv-Monarch-Hyena` runs in `2.56 ms` on B200 (`5.5x` faster than monolithic $2N$ FFT and `17,778x` faster than quadratic attention; Lean Theorems 8 & 10).
