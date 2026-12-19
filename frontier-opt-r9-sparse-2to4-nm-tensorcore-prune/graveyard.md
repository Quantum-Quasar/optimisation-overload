# Graveyard — Rejected 2:4 Sparsity Designs & Quantitative Failure Modes

All three failure modes below are deterministically reproduced by `sim.probe_graveyard_failures()` and verified in `verify.py` and `test_sparse_2to4.py`.

## G1. `[NOT PROMISING]` Naive Unpermuted 2:4 Pruning on Outlier-Clustered LLM Weights
- **Failure Mechanism:** In real Transformers, high-magnitude outlier channels cluster inside contiguous attention-head and LayerNorm blocks. Unpermuted 2:4 pruning forces 3–4 outlier channels into the same 4-element hardware block and forcibly zeroes 50% of them, destroying model accuracy.
- **Measured Breakage (`512×512` outlier-clustered weight matrix, `B = 64`):**
  - Unpermuted 2:4: `L2_loss = 28,659.4`, `GEMM_rel_err = 36.39%`.
  - Channel-Permuted 2:4 (`(X P)(P^T W)`): `L2_loss = 2,738.4` (**10.47× lower L2 pruning loss**), `GEMM_rel_err = 11.18%` (**3.25× lower GEMM error**).
- **Formal Counterpart:** `outlier_collision_zero_loss_after_perm` and `channel_swap_strict_monotone_improvement` in `proofs.lean`.

## G2. `[NOT PROMISING]` Unstructured 50% CSR Sparsity (Metadata Overhead Negates Compression)
- **Failure Mechanism:** Storing 50% unstructured sparsity in FP16 CSR requires a 16-bit column index alongside every 16-bit nonzero value (`2 × (16 + 16) = 64` bits per 4 weights, plus `row_ptr`), completely erasing the 50% weight reduction and adding irregular gather overhead.
- **Measured Breakage (`512×512` FP16 weight matrix):**
  - Dense FP16: **524,288 bytes** (`64` bits / 4 weights).
  - Unstructured 50% CSR: **526,336 bytes** (**-0.39% negative savings**; **1.78× larger** than 2:4!).
  - NVIDIA 2:4 Compressed (`vals + 2-bit local indices`): **294,912 bytes** (`36` bits / 4 weights = **43.75% exact savings**).
- **Formal Counterpart:** `sparse_2to4_fp16_bits_36_vs_64` and `unstructured_csr_50pct_worse_than_2to4` in `proofs.lean`.

## G3. `[NOT PROMISING]` Broken Activation Alignment (`X @ (P^T W)` — Forgetting to Permute `X`)
- **Failure Mechanism:** Channel permutation `W' = P^T W` is only algebraically invariant when the incoming activation columns are permuted identically (`X' = X P`, or absorbed offline into the preceding layer's output channels). Multiplying unpermuted `X` against permuted `W'` scrambles every inner-product coordinate.
- **Measured Breakage (`B = 64, K = 512, N = 512`):**
  - Misaligned `X @ (P^T W_2:4)`: `GEMM_rel_err = 141.30%` (**12.63× error blowup** vs aligned `11.18%`!).
- **Formal Counterpart:** `dot_perm_swap_invariant` and `dot_perm_two_swaps_invariant` in `proofs.lean`.
