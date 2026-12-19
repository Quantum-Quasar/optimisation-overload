# Graveyard: Rejected & Unsound Bilinear Tensor Decompositions

This file documents three failed or unsafe bilinear scheme designs caught by the Brent-equation verifier and FP32 stability diagnostics.

## 1. `[NOT PROMISING]` Rank-6 Truncation of 2×2 Matrix Multiplication
- **Idea:** Drop the 7th product (`M7`) from Strassen's 2×2 scheme to chase a 25% multiply reduction (`6/8`).
- **Exact Failure Mode:** Violates the Hopcroft–Kerr / Winograd lower bound (`rank(<2,2,2>) = 7`). The Brent-equation certificate immediately rejects it with **`4` exact tensor mismatches** (`rank6_truncation_brent_exact = False`, `rank6_truncation_mismatches = 4` across `C0` entries).
- **Breaks At:** Any rank `< 7` for `<2,2,2>` matrix multiplication over any field/ring.

## 2. `[NOT PROMISING]` Unpruned Over-Parameterized Rank-9 Search Outputs
- **Idea:** Accept raw evolutionary/RL tensor-decomposition outputs (e.g., AlphaTensor-style search trajectories) whenever Brent equations pass, without pruning zero-norm or exact canceling `+t / -t` rank-1 pairs.
- **Exact Failure Mode:** A bloated rank-9 scheme with 2 canceling dummy terms still satisfies all 64 Brent equations (`rank9_redundant_brent_exact = True`), wasting `28.6%` extra multiplies (`9` vs `7`) and `+4` additions unless explicitly audited.
- **Mitigation:** `detect_redundant_terms` flags both canceling terms (`rank9_redundant_terms_detected = 2`) and reduces the scheme back to minimal rank `7`.

## 3. `[NOT PROMISING]` Unguarded FP32 Winograd 2×2 on High-Dynamic-Range Matrices
- **Idea:** Deploy Winograd 2×2 (`15` additions) unconditionally in FP32 without dynamic-range / scaling guards because it is algebraically exact over `Int`/`Real` (Lean Theorem 14).
- **Exact Failure Mode:** Winograd mixes `M0 = a0 * b0` into `C1 = M0 + M2 + M3 + M5`. On `A = [[1e6, 1], [0, 0]]`, `B = [[1e6, 1e-2], [0, 1]]` in true FP32, `M0 = 1e12` bleeds into `C1` and amplifies absolute FP32 error to **`6960.0`** vs **`4096.0`** for naive matmul (componentwise error on `C1` explodes from `0` to `6960.0`, Higham 1990).
- **Breaks At:** Dynamic range `max|A| * max|B| / |C_ij| > 2^23` in FP32.
- **Mitigation:** Guard fast bilinear schemes with FP64 accumulation (`FP64Err <= 1.07e-14`), integer/modular rings, or block-scaling preconditioning.
