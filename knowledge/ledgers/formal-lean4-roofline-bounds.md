# Ledger: Lean 4 Formal Verification of Roofline Arithmetic-Intensity & Communication-Bound Laws
- **Directory:** `formal-lean4-roofline-bounds/`
- **Audit Section(s):** `Wave 80 — Lean 4 Formal Verification of Roofline Arithmetic-Intensity & Communication-Bound Laws`
- **Verification Contract:** `python3 formal-lean4-roofline-bounds/verify.py` (`PASS`), `/usr/bin/lean formal-lean4-roofline-bounds/proofs.lean` (`PASS`), `pytest -q formal-lean4-roofline-bounds/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 80 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Exact-Integer-Roofline-Certifier`** | `[PROMISING]` | `0` boundary misclassifications across all 5 H100 kernels (catches adversarial near-ridge kernel where float32 D3 fails) and exact ridge batch crossover `B* = 299`. | Exact (`fractions.Fraction` / integer) | Unconditional for integer FLOP/byte specs |
| **`3D-Hierarchical-Roofline-Overlap-Solver`** | `[PROMISING]` | Certifies exact 3-roof lower bound `max(T_c, T_m, T_n)` and tight overlap ceiling `[1.0x, 3.0x]` (`3.00x` exact on balanced 3-roof kernel). | Exact | Assumes ideal async hardware overlap as lower bound |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `12` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving roofline caps, division-free ridge criteria, 2x/3x overlap ceilings, and communication-hiding sufficiency. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Naive-Compute-Only-Estimator`** | `[NOT PROMISING]` | Underestimates lower bound by `298.51x` on 70B batch-1 decode GEMV and `4.00x` on TP8 comm-bound layers. | Exact baseline | Ignores HBM3 and NVLink bandwidth roofs |
| **Dead End D2: `Additive-NoOverlap-Estimator`** | `[NOT PROMISING]` | Overestimates overlapped lower bound by up to `3.00x` on balanced compute/HBM/NVLink kernels. | Exact baseline | Treats async-overlapped stages as strictly serial |
| **Dead End D3: `Float32-RidgePoint-Classifier`** | `[NOT PROMISING]` | Misclassifies near-ridge boundary kernels (`T_comp` vs `T_mem` differing by `1e-11`) due to float32 truncation. | Lossy IEEE-754 binary32 | Fails whenever `|W*B - Q*P| / (Q*P) < 2^-24` |

## Reusable Verified Primitives (For Other Problems)
- **`classify_exact_integer` & `certify_kernel` & `min_batch_for_compute_bound`** (`formal-lean4-roofline-bounds/simulator.py`): Division-free exact roofline certifier and ridge-point batch solver.
- **Lean 4.36.0 Roofline Theorems (`formal-lean4-roofline-bounds/proofs.lean`)**: 12 zero-dependency theorems (`ridge_point_memory_bound_exact`, `overlap_speedup_ceiling_3roof`, `balanced_triple_achieves_3x_overlap_gain`, `comm_hidden_when_le_compute`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Estimate GPU kernel latency from peak compute (`W / P_peak`) alone.
  - **`breaks_at`:** On 70B batch-1 decode (`I = 1 FLOP/B` vs H100 ridge `298.5 FLOP/B`), compute-only underestimates latency by `298.51x`; on TP8 small-batch, by `4.00x`.
  - **`salvage`:** Valid only when `W * B_mem >= Q_mem * P_peak` and `W * B_comm >= Q_comm * P_peak`.
  - **`closeness`:** Use `max(T_c, T_m, T_n)` via `3D-Hierarchical-Roofline-Overlap-Solver`.
- **`kind`:** `gap`
  - **`strategy`:** Dead End D2 — Sum `T_c + T_m + T_n` as a tight execution latency model.
  - **`breaks_at`:** When a kernel is balanced across compute, HBM, and NVLink (`T_c = T_m = T_n`), additive summation overestimates double-buffered overlapped execution by `3.00x`.
  - **`salvage`:** `T_c + T_m + T_n` remains a valid upper bound for strictly non-overlapped serial execution.
  - **`closeness`:** Bracket real schedules between `max(T_c, T_m, T_n)` and `T_c + T_m + T_n`.
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D3 — Classify roofline bottlenecks using single-precision `float32` arithmetic intensity.
  - **`breaks_at`:** Whenever `W * B_mem` and `Q_mem * P_peak` differ by less than `float32` machine epsilon (`~6e-8`), `float32` rounds them equal and misclassifies `MEMORY`-bound kernels as `COMPUTE`-bound.
  - **`salvage`:** `float32` classification is safe only far away from the ridge point (`|I - I*| > 1e-4 * I*`).
  - **`closeness`:** Replace division with exact cross-multiplied integer comparison `W * B <= Q * P`.
