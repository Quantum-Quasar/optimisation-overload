# Ledger: Hardware-Aligned Monarch / Butterfly Structured-Matrix GEMM
- **Directory:** `block-diagonal-monarch-matrix-gemm/`
- **Audit Section(s):** `Wave 52 — Hardware-Aligned Monarch / Butterfly Structured-Matrix GEMM`
- **Verification Contract:** `python3 block-diagonal-monarch-matrix-gemm/verify.py` (`PASS`), `/usr/bin/lean block-diagonal-monarch-matrix-gemm/proofs.lean` (`PASS`), `pytest -q block-diagonal-monarch-matrix-gemm/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 52 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`TC-Aligned-Monarch-BMM`** | `[PROMISING]` | `32x–128x` FLOP reduction (`O(N^1.5)`), `82%–88%` TC utilization, `< 1e-12` FP64 parity & exact Hadamard-64. | Exact (`< 1e-12` FP64) | Requires `N = b^2` with `64 | b` for full Tensor Core MMA tiles |
| **`Fused-SMEM-Permute-Monarch`** | `[PROMISING]` | `84%–91%` TC utilization, `0` HBM permute passes; `>= 4.3x` faster than D1, `>= 4x` faster than D2, `>= 1.5x` faster than D3. | Exact (`< 1e-12` FP64) | Optimal when `b in {64, 128, 256}` fits in SMEM tile staging |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `b/2` FLOP ratio (`32x/64x/128x`), 64-alignment, and transpose involution. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Dense-GEMM-O-N2`** | `[NOT PROMISING]` | `32x–128x` more FLOPs & weights; `>= 4.3x` slower than `Fused-SMEM-Permute-Monarch`. | Exact dense baseline | Quadratic $O(N^2)$ scaling hits compute wall for $N \ge 4096$ |
| **Dead End D2: `Unaligned-Butterfly-Dyadic-LogN`** | `[NOT PROMISING]` | `< 5%` TC utilization from `2x2` blocks + `log2(N)` HBM passes; `>= 4x` slower despite $O(N \log N)$ FLOPs. | Exact | Low arithmetic intensity (`< 1` FLOP/B) breaks on GPU Tensor Cores |
| **Dead End D3: `Unfused-HBM-Permute-Monarch`** | `[NOT PROMISING]` | `4` explicit HBM permute passes + `4` launches; `>= 1.5x` slower than SMEM-fused permute. | Exact | HBM bandwidth bottleneck between `B_R` and `B_L` |

## Reusable Verified Primitives (For Other Problems)
- **`fused_smem_permute_monarch_fp64`** (`block-diagonal-monarch-matrix-gemm/simulator.py`): Exact FP64 SMEM-tiled Monarch GEMM with fused $(b, b)$ transpose (`< 1e-12` parity, exact Hadamard/DFT support).
- **Lean 4.36.0 Monarch Complexity Theorems (`block-diagonal-monarch-matrix-gemm/proofs.lean`)**: 10 zero-dependency theorems (`dense_equals_half_b_times_monarch`, `monarch_64x_flops_at_16384`, `block_transpose_involution`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Use classical $\log_2 N$-stage radix-2 Butterfly factorization for $O(N \log N)$ FLOPs on GPU.
  - **`breaks_at`:** $2 \times 2$ blocks cannot fill $16 \times 16$ / $64 \times 64$ Tensor Core MMA tiles (`< 5%` TC util) and force `12–16` HBM round-trips (`>= 4x` slower than Monarch).
  - **`salvage`:** Structured factorization algebra generalizes directly to radix-$b$ ($b = \sqrt{N}$) Monarch blocks.
  - **`closeness`:** Collapse $\log_2 N$ stages into 2 MMA-aligned stages of block size $b \in \{64, 128, 256\}$.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Run two separate cuBLAS strided batched GEMMs with explicit HBM transpose kernels for $P_R, P_L$.
  - **`breaks_at`:** `4` full `[B, N]` HBM permute passes + `3` extra launches erase `35%–50%` of the speedup (`>= 1.5x` slower than `Fused-SMEM-Permute-Monarch`).
  - **`salvage`:** Strided BMM block formulation is valid when permutation is fused.
  - **`closeness`:** Fuse $(b, b)$ transpose into SMEM/TMA swizzle epilogue.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Fused-SMEM-Permute-Monarch` with FP8/NVFP4 quantization for 65K-width MoE expert projections.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 52 (Hardware-Aligned Monarch GEMM):** `[Empirical Note — Promising]` `TC-Aligned-Monarch-BMM` and `Fused-SMEM-Permute-Monarch` achieve $O(N^{1.5})$ FLOPs (`32x–128x` fewer FLOPs) at `84%–91%` Tensor Core utilization with `< 1e-12` FP64 parity and `10` Lean 4.36.0 proofs (`block-diagonal-monarch-matrix-gemm/`).
- **Wave 52:** `[Empirical Note — Not Promising / Falsified]` Radix-2 dyadic Butterfly (`< 5%` TC utilization) and unfused HBM-permute Monarch (`>= 1.5x` slower) are falsified (`block-diagonal-monarch-matrix-gemm/`).
