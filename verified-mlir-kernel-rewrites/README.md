# End-to-End Formally Verified MLIR/Triton Kernel Schedule Rewrites & Numerical Error Certificates (`verified-mlir-kernel-rewrites/`)

**Wave 25 — 2028+ Frontier #3 (Lean 4 $\to$ IR)**

Bridges prior labs [`mlir-triton-autotune-search/`](../mlir-triton-autotune-search/) (fast 7-D MLIR/Triton schedule autotuning) and [`lean4-ieee754-fp-bounds/`](../lean4-ieee754-fp-bounds/) (pure Lean 4.36.0 IEEE-754/Higham dyadic bounds) into a sub-2 ms compile-time **verified kernel rewrite checker and numerical error certificate emitter**.

## Novel Algorithms

1. **`CertMLIR-RewriteEngine`** (`ir_engine.py`): Sound symbolic verifier over typed MLIR/Triton schedule IR (`KernelScheduleIR`) checking five rewrite classes in **~0.044 ms mean / ~0.062 ms max** warm CPU latency (well under `<2 ms`):
   - **Loop Tiling & Predicated Boundary Masking** (`predicated_mask` + `k_zero_pad` enforcement on non-divisible `(M, N, K)`).
   - **L2 Cache CTA Swizzling** (Triton `GROUP_SIZE_M` bijectivity & tail-clamp check).
   - **Split-K Reduction Partitioning & Synchronization** (disjoint complete cover of `[0, K)` + race-free epilogue reduction).
   - **TMA Async Multi-Stage Ring-Buffer Pipelining** (H100/B200 `228 KB = 233,472 B` SMEM ceiling + RAW `mbarrier.wait` and WAR consumer-release `mbarrier.arrive` hazard freedom).
   - **FlashAttention Online-Softmax Fusion** (FP32 running state `(m, l, O)`, non-positive shift rescaling `exp(s - m_new)`, and causal all-masked `-inf` guard).
2. **`HighamTreeCert`** (`ir_engine.py`): Compositional two-tier numerical error certificate emitter separating inner-MMA accumulation depth (`d_local`, `u_acc`) from cross-split epilogue depth (`d_epilogue`, `u_partial`), emitting exact Higham $\Gamma_{\text{total}} = \gamma_{\text{local}} + \gamma_{\text{epilogue}} + \gamma_{\text{local}}\gamma_{\text{epilogue}}$ and online-softmax logit-sensitivity bounds, and rejecting schedules whose Higham denominator collapses ($d \cdot u \ge 1$).

## Headline Verified Results

| Check / Pathway | Verdict | Quantitative Result | Lean 4 Ref |
| :--- | :--- | :--- | :--- |
| **Pure Lean 4.36.0 Core Proofs (`proofs.lean`)** | `[PROMISING]` | `12` theorems (`Init` only, `0` Mathlib, `0 sorry`, `0` custom axioms) | Thms 1–12 |
| **`CertMLIR-RewriteEngine` (24-Schedule Corpus)** | `[PROMISING]` | `12/12` valid CERTIFIED, `12/12` buggy REJECTED (`0` FP, `0` FN; `~0.044 ms` warm mean) | Thms 1–12 |
| **L2 Swizzle Exhaustive Bijectivity** | `[PROMISING]` | `956/956` PIDs across non-divisible grids (`0` collisions, `0` OOB) | Thm 4 |
| **`HighamTreeCert` Empirical Soundness** | `[PROMISING]` | `100%` sound (`k=256 s=4` tree: `2.35e-7 <= 3.93e-6`, `3.88x` tighter than seq; online-softmax: `1.53e-7 <= 6.89e-5`) | Thms 8–12 |
| **D1: BF16 Split-K Without FP32 Partial Buffer** | `[NOT PROMISING]` | Rejected; `50.00%` unit-sum swamping (`K=4096, S=8`) & `100.00%` cancellation vs `0.00%` FP32 | Thm 10 |
| **D2: Unmasked Non-Divisible Tile Boundary** | `[NOT PROMISING]` | Rejected; `28,672` OOB reads, `6,384` OOB writes, canary corrupted (`2.80e13` err) vs `0` OOB masked | Thms 2–3 |
| **D3: Omitted TMA Ring-Buffer Barriers** | `[NOT PROMISING]` | Rejected; `1` RAW hazard (`err=1.951`), `29` WAR hazards (`err=2.682`) vs `0` hazards (`0.00e0` err) | Thm 6 |
| **D4: Naive FP Associativity / Unshifted FP16 Softmax** | `[NOT PROMISING]` | Rejected; unshifted FP16 softmax overflows to `Inf/NaN` vs certified FP32 `1.53e-7` rel err | Thm 12 |

## Reproduction

```bash
/usr/bin/lean verified-mlir-kernel-rewrites/proofs.lean
python3 verified-mlir-kernel-rewrites/verify.py
pytest -q verified-mlir-kernel-rewrites/
```
