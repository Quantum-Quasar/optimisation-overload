# Ledger: End-to-End Formally Verified MLIR/Triton Kernel Schedule Rewrites & Numerical Error Certificates
- **Directory:** `verified-mlir-kernel-rewrites/`
- **Audit Section(s):** `Sec 5.3 / Wave 25 (2028+ Frontier #3: Verified MLIR/Triton Rewrites & Numerical Certificates)`
- **Verification Contract:** `python3 verified-mlir-kernel-rewrites/verify.py` (`PASS`)
- **Last Updated:** Wave 25 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`CertMLIR-RewriteEngine` (Sound Symbolic MLIR/Triton Verifier)** | `[PROMISING]` | `12/12` valid schedules CERTIFIED, `12/12` buggy schedules REJECTED (`0` FP, `0` FN) in `~0.044 ms` mean / `~0.062 ms` max warm CPU latency (`<2 ms` budget); `956/956` exhaustive L2 swizzle PID bijections (`0` collisions) | Yes (12 pure Lean 4.36.0 core theorems, `0 sorry`, `0` custom axioms; deterministic SHA-256 certificates) | Covers structured tiling, L2 swizzle, split-K, TMA ring buffers, and online-softmax IR; arbitrary unstructured pointer arithmetic requires full separation logic |
| **`HighamTreeCert` (Compositional Two-Tier Error Certificate Emitter)** | `[PROMISING]` | `100%` empirical soundness across FP32 GEMM (`k=256 s=1`: `8.27e-7 <= 1.53e-5`; `k=256 s=4` tree: `2.35e-7 <= 3.93e-6`, `3.88x` tighter; non-divisible `k=300 s=8`: `2.14e-7 <= 2.68e-6`) and causal online-softmax (`1.53e-7 <= 6.89e-5`) | Sound worst-case Higham upper bound (`empirical_rel <= certified_bound`) | Conditioned bound requires an upper estimate of input condition number `kappa` and max logit magnitude |
| **D1: Unguarded Split-K Accumulation in BF16 Without FP32 Partial-Sum Buffer** | `[NOT PROMISING]` | Rejected by `HighamTreeCert`; BF16 `gamma_d` diverges for `d >= 256` (`50.00%` unit-sum swamping at `K=4096, S=8`; `100.00%` catastrophic cancellation on `[+16384, +1, -16384]`) vs `0.00%` error in FP32 split-K | Deterministic exact BF16 RTNE emulation + Lean Thm 10 | BF16 unit roundoff `2^-8 = 1/256` cannot survive reductions `d >= 256` or large-offset cancellation |
| **D2: Off-by-One Non-Divisible Tile Boundary Without Predicated Masking** | `[NOT PROMISING]` | Rejected by `CertMLIR-RewriteEngine`; `M=N=K=100` tiled by `(64,64,32)` causes `28,672` OOB reads, `6,384` OOB writes, canary memory corruption (`max_abs_err=2.80e13`) vs `0` OOB and `1.20e-3` rel err with predicated masking + K zero-padding | Exact canary-padded HBM simulation + Lean Thms 2–3 | Fails on every non-divisible dimension (`M % BM != 0`, `N % BN != 0`, or `K % BK != 0`) |
| **D3: Barrier-Omitted Producer-Consumer TMA Async Pipelining (RAW/WAR Races)** | `[NOT PROMISING]` | Rejected by `CertMLIR-RewriteEngine`; on a 3-stage, 32-iter ring buffer, omitting `mbarrier.wait` yields `1` RAW hazard (`err=1.951`) and omitting consumer-release `mbarrier.arrive` yields `29` WAR slot-clobber hazards (`err=2.682`) vs `0` hazards (`0.00e0` err) | Exact discrete-event cycle simulator + Lean Thm 6 | Any `P >= 2` circular SMEM pipeline without both RAW and WAR barriers silently corrupts reused slots |
| **D4: Naive Algebraic Reassociation & Unshifted FP16 Softmax Assuming Exact FP** | `[NOT PROMISING]` | Rejected by `CertMLIR-RewriteEngine` + `HighamTreeCert`; unshifted FP16 online-softmax overflows `exp(s) > 65,504` (`Inf/NaN`) for logits `> 11.09`, vs certified FP32 max-shift online-softmax (`1.53e-7` rel err, `max_exp_arg = 0.00 <= 0`) | Deterministic FP16/FP32 simulation + Lean Thm 12 | Floating-point addition is non-associative and FP16 `exp` overflows at `x > 11.09` |

## Reusable Verified Primitives (For Other Problems)
- **`CertMLIRRewriteEngine`** (`verified-mlir-kernel-rewrites/ir_engine.py`, `proofs.lean` Thms 1–12): Drop-in `<0.1 ms` symbolic gatekeeper that can wrap `mlir-triton-autotune-search`'s `HardwareCliff-ParetoPruner` / `FeasibleRoofline-BO` to guarantee every emitted MLIR/Triton schedule is memory-safe, hazard-free, and numerically certified.
- **`HighamTreeCert`** (`verified-mlir-kernel-rewrites/ir_engine.py`, `proofs.lean` Thms 8–11): Compositional two-tier Higham error certificate `gamma_local + gamma_epilogue + gamma_local * gamma_epilogue` applicable to any split-K GEMM, ring-allreduce, or hierarchical reduction kernel.
- **`L2SwizzleBijection`** (`verified-mlir-kernel-rewrites/ir_engine.py:swizzle_coords`, `unswizzle_pid`, `proofs.lean:l2_swizzle_bijection`): Machine-checked bijective Triton `GROUP_SIZE_M` swizzle with exact inverse for arbitrary non-divisible `(grid_m, grid_n, G)`.
- **`RingBufferHazardInvariant`** (`verified-mlir-kernel-rewrites/proofs.lean:ring_buffer_raw_war_hazard_freedom`): Pure Lean 4 formalization of `P`-stage circular TMA SMEM slot aliasing `(t + P) % P = t % P` and RAW/WAR barrier invariants.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Unguarded Split-K accumulation using BF16 inner accumulators or BF16 partial-sum buffers without FP32 accumulation/epilogue storage.
  - **`breaks_at`:** `d_local >= 256` (`U_BF16 = 256`, Lean Thm 10) where Higham `gamma_d` ceases to exist (`50.00%` unit-sum error at `K=4096, split_k=8` as each split swamps at `256.0`), and `100.00%` catastrophic cancellation on `[+16384, +1, -16384]` because `ULP_BF16(16384) = 128 >> 1`.
  - **`salvage`:** Split-K partitioning (`split_k_partition_completeness`, Thm 5) and pairwise-tree epilogue reduction strictly tighten worst-case Higham depth (`Thm 9`: `3.88x` tighter at `K=256, S=4`) once inner accumulators and partial-sum buffers use FP32.
  - **`closeness`:** Only safe for tiny reductions `K < 32` with `kappa ~ 1` and loose tolerances (`> 5%`).

- **`kind`:** `false_step`
  - **`strategy`:** Omitting predicated boundary masking (`offs < dim`) or K-dimension zero-padding (`other=0.0`) on tiled GEMM/attention kernels to save predication instructions.
  - **`breaks_at`:** Any non-divisible shape (`M % BM != 0`, `N % BN != 0`, or `K % BK != 0`; Lean Thm 2). On `M=N=K=100` with `(64,64,32)`, causes `28,672` OOB HBM reads, `6,384` OOB HBM writes, and `2.80e13` error from canary corruption.
  - **`salvage`:** Unmasked fast-path specialization is sound strictly for interior tiles (`tm < M / BM` and `tn < N / BN` and `tk < K / BK`) when paired with a masked boundary epilogue/peel loop.
  - **`closeness`:** Valid only when `M % BM == 0 ∧ N % BN == 0 ∧ K % BK == 0` is statically guaranteed by shape specialization.

- **`kind`:** `counterexample`
  - **`strategy`:** Multi-stage (`P >= 2`) TMA async producer-consumer pipelining omitting either `mbarrier.wait` (RAW) or consumer-release `mbarrier.arrive` (WAR) to reduce synchronization overhead.
  - **`breaks_at`:** Iteration `0` for omitted RAW (`1` RAW hazard, `err=1.951`) and iteration `t + P` (`t >= 0`, slot `(t + P) % P = t % P`, Lean Thm 6) for omitted WAR (`29` WAR hazards over 32 iterations at `P=3`, `err=2.682`).
  - **`salvage`:** Circular `P`-stage SMEM ring buffers achieve `0` hazards and `0.00e0` error with full TMA/WGMMA overlap once both `mbarrier.wait` and consumer-release `mbarrier.arrive` are emitted.
  - **`closeness`:** Omitting WAR release is only safe if total K-iterations `<= P` (no slot is ever reused).

- **`kind`:** `false_step`
  - **`strategy`:** Naive algebraic reassociation assuming floating-point addition is exact, or unshifted FP16 online-softmax fusion without max-shift rescaling and causal all-masked guards.
  - **`breaks_at`:** Logit magnitude `|s| > 11.09` in FP16 (`exp(11.09) > 65,504 = FP16_max`, causing `Inf/NaN`), or fully-masked causal tiles where `(-inf) - (-inf) = NaN`, or ill-conditioned split-K reassociation exceeding `target_rel_tol`.
  - **`salvage`:** Online-softmax fusion with FP32 state `(m, l, O)`, `m_new = max(m_old, m_tile)` non-positive shift (`max_exp_arg <= 0`, Lean Thm 12), and `isfinite` causal guards achieves `1.53e-7` rel error with zero overflow/NaN.
  - **`closeness`:** Unshifted FP16 `exp` only avoids overflow if logits are strictly clamped to `<= 10.0`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Export `CertMLIR-RewriteEngine` certificates directly as MLIR attribute annotations (`#certmlir.verified<hash=..., gamma=...>`) inside a live `mlir-opt` / Triton compiler pass.
- [ ] Extend `proofs.lean` to formalize asynchronous Blackwell `tcgen05` TMEM double-buffering + warp-specialized persistent-CTA producer/consumer queues.
- [ ] Couple `CertMLIR-RewriteEngine` directly as a hard constraint inside `mlir-triton-autotune-search`'s `FeasibleRoofline-BO` loop so autotuning jointly optimizes TFLOPS subject to certified numerical error tolerance.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.3:** `[Empirical Note — Promising]` `CertMLIR-RewriteEngine` + `HighamTreeCert` (`verified-mlir-kernel-rewrites/`) achieves `100%` precision/recall (`12/12` valid certified, `12/12` buggy rejected, `0` FP/FN) in `~0.044 ms` warm CPU latency (`<2 ms` budget), `956/956` exhaustive L2 swizzle bijections, and `100%` Higham empirical soundness, backed by `12` machine-checked pure Lean 4.36.0 core theorems (`0 sorry`, `0` custom axioms).
- **Section 5.3:** `[Empirical Note — Not Promising / Falsified]` Unguarded BF16 split-K (`50%` unit-sum swamping / `100%` cancellation), unmasked non-divisible tiling (`28,672` OOB reads, `6,384` OOB writes, canary corruption), barrier-omitted TMA ring buffers (`1` RAW / `29` WAR hazards), and unshifted FP16 online-softmax (`Inf/NaN` overflow for logits `> 11.09`) are formally and empirically falsified.
