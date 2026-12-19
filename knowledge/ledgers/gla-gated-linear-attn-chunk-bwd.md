# Ledger: Gated Linear Attention Chunkwise Parallel Scan & Backward Recomputation Tiling
- **Directory:** `gla-gated-linear-attn-chunk-bwd/`
- **Audit Section(s):** `Wave 74 — Attention Variants & State-Space Hybrids (GLA Chunkwise Backward)`
- **Verification Contract:** `python3 gla-gated-linear-attn-chunk-bwd/verify.py` (`PASS`), `/usr/bin/lean gla-gated-linear-attn-chunk-bwd/proofs.lean` (`PASS`), `pytest -q gla-gated-linear-attn-chunk-bwd/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 74 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`LogSpace-Shifted-Chunkwise-GLA-Recomp`** | `[PROMISING]` | `64x` state checkpoint reduction (`2.15 GB` vs `137.4 GB` D2 OOM at `128K`); `0` FP32 NaNs (`7.84e-07` err vs `2775` NaNs in D1); `<= 1.33e-15` FP64 fwd+bwd parity. | Exact (`<= 1.33e-15` FP64) | Dominant for all long-context GLA training |
| **`Optimal-ChunkSize-Roofline-Tiler`** | `[PROMISING]` | Selects `C=128` at `d=128` (`3.85 ms`, `1.07 GB`, `26.3x` faster than D3) and `C=64` at `d=256` (`2.88 ms`, `30.4x` faster than D3) within `228 KB` SM SRAM. | Exact (`<= 1.33e-15` FP64) | Hardware-aware SRAM + HBM roofline optimality |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `C x` checkpoint reduction, `1024x` FLOP savings at `64K`, and `C = 2d` balance. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Naive-Cumprod-Ratio-Decay`** | `[NOT PROMISING]` | Produces `2775 / 8256` (`33.6%`) `NaN`s in FP32 at `C=128, g=0.15` from `gamma_t -> 0.0` underflow (`0/0`). | Catastrophic NaN | Unusable for data-dependent forget gates in FP32/BF16 |
| **Dead End D2: `Token-Level-State-Materialization-Bwd`** | `[NOT PROMISING]` | Consumes `68.7 GB` (`64K`) to `137.4 GB` (`128K`) HBM for states (`64x–128x` larger than Alg1/Alg2), OOMing `40 GB` budget. | Exact | Violates HBM capacity at `N >= 64K` or `d >= 256` |
| **Dead End D3: `Pure-Recurrent-Sequential-Scan`** | `[NOT PROMISING]` | `26.3x–30.4x` slower than Alg2 (`50.49 ms` at `64K`, `100.99 ms` at `128K`) due to `4%` TensorCore utilization and `O(N)` serial latency. | Exact | Memory-bandwidth and serial-dependency wall |

## Reusable Verified Primitives (For Other Problems)
- **`gla_chunkwise_logspace_fwd_bwd_fp64`** (`gla-gated-linear-attn-chunk-bwd/simulator.py`): Exact FP64 chunkwise forward + SRAM-recomputation backward with shifted log-space decay (`b_i - b_j <= 0`) and reverse suffix-sum `dW`.
- **Lean 4.36.0 Chunkwise Scan Theorems (`gla-gated-linear-attn-chunk-bwd/proofs.lean`)**: 10 zero-dependency theorems (`exact_C_fold_state_mem_reduction`, `logspace_decay_telescoping`, `balanced_chunk_size_eq_2d`, `total_chunkwise_lt_quadratic`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Compute intra-chunk decay factors via cumulative product `gamma_t = prod(g_r)` and ratio `gamma_i / gamma_j`.
  - **`breaks_at`:** Underflows FP32 subnormal floor (`~1.4e-45`) at step `t >= 55` for `g = 0.15`, producing `2775 / 8256` (`33.6%`) `NaN`s at `C = 128`.
  - **`salvage`:** Works only when `C * (-log(g_min)) < 85` in FP32 (e.g., `g >= 0.9` with `C <= 64`).
  - **`closeness`:** Replace ratio with local chunk shifted log-prefix subtraction `exp(b_i - b_j)` (`LogSpace-Shifted-Chunkwise-GLA-Recomp`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Materialize all `N` per-token recurrent states `S_t` in HBM to avoid backward recomputation.
  - **`breaks_at`:** Requires `B * H * N * d^2 * 2` bytes (`68.7 GB` at `64K`, `137.4 GB` at `128K`), exceeding `40 GB` HBM budget by `1.7x–3.4x`.
  - **`salvage`:** Only viable for tiny sequences (`N <= 4096`) or tiny head dimensions (`d <= 32`).
  - **`closeness`:** Checkpoint only `M = N / C` chunk-boundary states `H_m` and recompute intra-chunk tiles in SRAM.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Execute GLA as an unchunked token-by-token recurrence (`C = 1`) to achieve `O(d^2)` state memory.
  - **`breaks_at`:** `O(1)` arithmetic intensity starves TensorCores (`~4%` utilization) and incurs `O(N)` serial step latency, running `26.3x–30.4x` slower than Alg 2.
  - **`salvage`:** Optimal only during single-token autoregressive inference decode (`N_step = 1`).
  - **`closeness`:** Use chunkwise parallel scan (`C in {64, 128}`) for training and prefill.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Optimal-ChunkSize-Roofline-Tiler` to non-uniform ragged packed batches with chunk-boundary state resets.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 74 (GLA Chunkwise Parallel Scan & Backward Recomputation):** `[Empirical Note — Promising]` `LogSpace-Shifted-Chunkwise-GLA-Recomp` and `Optimal-ChunkSize-Roofline-Tiler` deliver `64x–128x` state checkpoint reduction, `26.3x–30.4x` speedup over pure recurrent scan, `0` FP32 NaNs, `<= 1.33e-15` FP64 fwd+bwd parity, and `10` verified Lean 4.36.0 theorems (`gla-gated-linear-attn-chunk-bwd/`).
- **Wave 74:** `[Empirical Note — Not Promising / Falsified]` Naive `cumprod` ratio decay (`2775/8256` FP32 NaNs), token-level state materialization (`137.4 GB` OOM at `128K`), and pure sequential recurrence (`26.3x–30.4x` slowdown) are falsified (`gla-gated-linear-attn-chunk-bwd/`).
