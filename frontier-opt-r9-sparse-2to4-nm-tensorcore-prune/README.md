# 2:4 Structured Sparsity: Exact Channel-Permutation Optimization & Compressed Metadata GEMM

Fundamental algorithmic optimization for NVIDIA Sparse Tensor Core 2:4 GEMM: exploiting exact orthogonal column-permutation invariance $X W = (X P)(P^T W)$ ($P P^T = I$) to spread clustered outlier channels across distinct 4-element blocks before top-2-of-4 magnitude pruning, paired with a true compressed 2:4 value + 2-bit-index metadata sparse GEMM kernel (`2.00×` exact MAC halving and `43.75%` exact FP16 footprint savings).

## Files
- `proofs.lean` — Pure Lean 4 (`Init` only; zero `Mathlib`, zero `sorry`, zero custom `axiom`) formalizing **13 theorems**: orthogonal transposition involution (`P^2 = I`), exact single- and multi-swap permutation invariance `(X P)(P^T W) = X W`, exact `2×` dot-product & GEMM MAC halving, exact `36`-bit vs `64`-bit FP16 + 2-bit metadata storage (`43.75%` savings, `9/16` scaling), exhaustive L2 optimality of top-2 selection per 4-block, `≥ 50%` energy preservation, strict monotone descent & finite termination of channel-swap search, zero-loss outlier-collision recovery, and unstructured 50% CSR metadata bloat.
- `sim.py` — Deterministic NumPy implementation of dense GEMM, unpermuted 2:4 pruning, two-stage channel-permutation optimization (energy-sorted snake striping + monotone 2-opt swaps), 2-bit nibble-packed metadata compression/decompression, true compressed 2:4 sparse GEMM kernel, and 3 graveyard probes.
- `verify.py` — Standalone verification script (Lean 4 compiler check + invariance + round-trip + compressed GEMM parity + MAC/byte savings + permutation gain + graveyard probes).
- `test_sparse_2to4.py` — 9-test pytest suite.
- `graveyard.md` — 3 rejected designs with exact measured failure modes.

## Verified Results (`B = 64, K = 512, N = 512`, outlier-clustered LLM weights)

| Variant | MACs | FP16 Weight+Meta Bytes | Weight L2 Pruning Loss | GEMM Rel Err |
|---|---:|---:|---:|---:|
| Dense GEMM Baseline | 16,777,216 | 524,288 B | 0.0 | 0.00% |
| Unpermuted 2:4 Pruning | 8,388,608 (**2.00×**) | 294,912 B (**-43.75%**) | 28,659.4 | 36.39% |
| **Channel-Permuted 2:4 Compressed GEMM** | **8,388,608 (2.00×)** | **294,912 B (-43.75%)** | **2,738.4 (10.47× cut)** | **11.18% (3.25× cut)** |
| Unstructured 50% CSR (Graveyard G2) | 8,388,608 | 526,336 B (+0.39% bloat) | — | — |

- **Algebraic Permutation Invariance `(X P)(P^T W) = X W`:** `1.14e-13` (`< 1e-12`).
- **2-Bit Metadata Pack/Unpack Round-Trip Error:** `0.00e+00` (exact).
- **Compressed 2:4 GEMM vs Masked Dense GEMM Parity:** `1.14e-13` (`< 1e-12`).

## Reproducing
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
