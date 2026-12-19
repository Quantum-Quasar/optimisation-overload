# Graveyard & Rejected Designs (`stochastic-rounding-fp8-master-free`)

Every rejected or failing design is logged with its exact quantitative `breaks_at` failure mode so future iterations do not repeat dead ends.

### 1. Deterministic RTNE BF16 Without Master Weights (`RTNE-BF16`)
- **`kind`:** `known_barrier`
- **`strategy`:** Drop FP32 master weights and apply deterministic round-to-nearest-even (`RTNE`) directly to BF16 weights (`2 B/param`).
- **`breaks_at`:** Exact half-ULP swamping threshold $|\eta g| < 0.5 \cdot \text{ulp}_{\text{BF16}}(w) = 2^{-8} = 3.90625 \times 10^{-3}$ at $|w| = 1.0$ (proven in Lean 4 `rtne_swamping_deadlock` & `rtne_swamping_k_steps_zero`). Across 500 steps on our 128-D quadratic benchmark, `RTNE-BF16` hits **`0.00%` active updates** (total deadlock) at `lr = 1e-5` (`loss 0.132502`) and `lr = 1e-4` (`loss 0.132502`, `2.10×` worse than `FP32-Master`), and stalls at **`0.097005`** (`0.52%` active steps, **`28.9×` worse** than `FP32-Master` `0.003358`) even at `lr = 1e-3`.
- **`salvage`:** BF16 forward pass remains accurate when paired with unbiased SR + Kahan residual compensation.
- **`closeness`:** Requires unbiased stochastic rounding or sub-ULP residual accumulation to break the $0.5 \cdot \text{ulp}$ barrier.

### 2. Deterministic RTNE FP8-E4M3 Without Master Weights (`RTNE-FP8`)
- **`kind`:** `known_barrier`
- **`strategy`:** Store and update weights directly in FP8-E4M3 (`1 B/param`) using deterministic RTNE.
- **`breaks_at`:** FP8-E4M3 has `ulp(1.0) = 2^-3 = 0.125`, putting the half-ULP swamping cliff at **`0.0625`** (`16×` worse than BF16). Across the entire tested learning-rate range `lr in {1e-5, 1e-4, 1e-3}`, `RTNE-FP8` produces **`0.00%` active updates** and stalls identically at initial loss **`0.136581`** (**`40.7×` worse** than `FP32-Master` at `lr = 1e-3`).
- **`salvage`:** FP8-E4M3 weights remain viable for forward/backward GEMMs when paired with a 1-byte INT8-SR Kahan residual (`SRKahan-FP8`, `2 B/param`).
- **`closeness`:** Needs `SRKahan-FP8` (`0.009290` loss at `lr = 1e-3`, `14.7×` better than `RTNE-FP8`) and sufficient steps to accumulate past `0.5 * ulp_FP8`.

### 3. Pure Stochastic Rounding on Coarse FP8 Grids (`Pure-SR-FP8`)
- **`kind`:** `regime_inversion`
- **`strategy`:** Eliminate master weights via pure unbiased stochastic rounding directly onto the FP8-E4M3 grid (`1 B/param`, zero residual buffer).
- **`breaks_at`:** Although unbiased in expectation, each rounded step injects variance up to $\text{ulp}_{\text{FP8}}^2 / 4 = 0.125^2 / 4 = 3.906 \times 10^{-3}$ (proven in `sr_variance_upper_bound`), creating a high late-convergence noise floor: at `lr = 1e-4` loss degrades to **`0.074389`** (`+18.1%` vs `FP32-Master` `0.062999`, vs `+1.15%` for `SRKahan-FP8`), and at `lr = 1e-3` loss stalls at **`0.014913`** (**`1.61×` worse** than `SRKahan-FP8` `0.009290` and **`4.44×` worse** than `FP32-Master`).
- **`salvage`:** Unbiasedness still eliminates total swamping deadlock even at `lr = 1e-5`.
- **`closeness`:** Adding a 1-byte INT8-SR Kahan residual (`SRKahan-FP8`) shrinks per-step rounding variance by $254^2 \approx 64{,}516\times$ while staying at `2 B/param` (`3×` smaller than `FP32+BF16`).

### 4. Deterministic INT8 Kahan Residual Without SR (`DetKahan-BF16`)
- **`kind`:** `false_step`
- **`strategy`:** Pair BF16 weights with a 1-byte INT8 Kahan residual quantized via deterministic RTNE instead of stochastic rounding (`3 B/param`).
- **`breaks_at`:** Merely pushes the swamping cliff down by `254×` to `ulp(w) / 508 ≈ 1.54e-5` (at $|w| = 1.0$); at `lr = 1e-5`, small-curvature coordinates drop below `1.54e-5` and swamp inside the INT8 residual buffer itself, degrading loss to **`0.122831`** (`+0.86%` vs `FP32-Master`, vs `+0.03%` for `SRKahan-BF16`) and dropping active updates (`0.13%` vs `0.16%`).
- **`salvage`:** At larger learning rates (`lr >= 1e-4`), updates exceed the INT8 half-ULP threshold and `DetKahan-BF16` matches `SRKahan-BF16`.
- **`closeness`:** Applying unbiased stochastic rounding to the 1-byte INT8 residual quantization (`SRKahan-BF16`) completely eliminates secondary residual swamping at zero extra memory cost.
