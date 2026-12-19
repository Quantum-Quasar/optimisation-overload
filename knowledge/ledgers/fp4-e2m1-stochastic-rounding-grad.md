# Ledger: FP4 E2M1 Stochastic Rounding Variance Bounds for Backward Gradient Accumulation
- **Directory:** `fp4-e2m1-stochastic-rounding-grad/`
- **Audit Section(s):** `Wave 72 — FP4 E2M1 Stochastic Rounding Variance Bounds for Backward Gradient Accumulation`
- **Verification Contract:** `python3 fp4-e2m1-stochastic-rounding-grad/verify.py` (`PASS`), `/usr/bin/lean fp4-e2m1-stochastic-rounding-grad/proofs.lean` (`PASS`), `pytest -q fp4-e2m1-stochastic-rounding-grad/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 72 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`FP4-E2M1-BlockSR-Accum`** | `[PROMISING]` | `32.37–33.21 dB` SQNR at $T=64$ (obeys $\Delta^2 / (4T)$ variance bound); `>= +11.61 dB` over RTN, `>= +7.63 dB` over PerTensor-SR. | Exact unbiased expectation; lossy FP4 | Microscaling ($B=32$) isolates outlier spikes while SR eliminates RTN dead-zone bias |
| **`FP4-E2M1-StratifiedSR-VR`** | `[PROMISING]` | `48.43–49.42 dB` SQNR (`> 20x` lower variance than i.i.d. BlockSR); `>= +15.76 dB` over BlockSR, `>= +27.55 dB` over RTN, `>= +23.39 dB` over PerTensor-SR, `>= +47.41 dB` over Clip99-RTN. | Exact marginal unbiasedness; lossy FP4 | Randomly shifted stratified dithering across $T$ micro-batches collapses rounding variance toward $O(1/T^2)$ |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact SR unbiasedness, tight $\Delta^2/4$ variance bound, $k^2$ outlier variance blowup, and `4.25 bpw` MXFP4 rate. | Exact (machine-checked) | Unconditional over exact arithmetic |
| **Dead End D1: `FP4-E2M1-RTN-Deterministic`** | `[NOT PROMISING]` | `20.76–21.23 dB` SQNR (`small_grad_rel_bias = 1.000`, `100%` stagnation on small gradients; `>= 27.55 dB` worse than StratifiedSR-VR). | Lossy FP4 | Deterministic rounding zeroes all $|g| < 0.25 \cdot s$ permanently across all $T$ steps |
| **Dead End D2: `FP4-E2M1-PerTensor-SR-NoBlock`** | `[NOT PROMISING]` | `24.51–25.18 dB` SQNR (`>= 23.39 dB` worse than StratifiedSR-VR). | Unbiased; high variance | Sparse $18\times$–$24\times$ outlier blocks inflate global $\Delta^2$ by $324\times$–$576\times$ |
| **Dead End D3: `FP4-E2M1-NaiveClip99-RTN`** | `[NOT PROMISING]` | `0.78–1.02 dB` SQNR (`>= 47.41 dB` worse than StratifiedSR-VR). | Lossy FP4 | Percentile clipping destroys true large gradients while retaining RTN small-gradient stagnation |

## Reusable Verified Primitives (For Other Problems)
- **`_fp4_e2m1_sr_norm`** (`fp4-e2m1-stochastic-rounding-grad/simulator.py`): Exact vectorized OCP MXFP4 E2M1 stochastic rounder returning both rounded values and local bin widths $\Delta_k$.
- **`run_alg2_stratified_sr_vr`** (`fp4-e2m1-stochastic-rounding-grad/simulator.py`): Randomly shifted stratified-dither SR primitive achieving `> 20x` variance reduction over i.i.d. SR while preserving exact marginal unbiasedness.
- **Lean 4.36.0 Stochastic Rounding Theorems (`fp4-e2m1-stochastic-rounding-grad/proofs.lean`)**: `sr_unbiasedness_exact`, `sr_variance_quarter_bound`, `sr_variance_tight_at_midpoint`, `outlier_scale_variance_quadratic_blowup`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D1 — Accumulate backward FP4 E2M1 micro-batch gradients using deterministic RTN.
  - **`breaks_at`:** Any coordinate with $|g| < 0.25 \cdot s$ (here $|g| \le 0.08$ in blocks with $s \approx 0.47$) rounds deterministically to `0.0` on every micro-batch, producing `100%` relative bias (`small_grad_rel_bias = 1.000`) regardless of $T$.
  - **`salvage`:** Microscaled $B = 32$ block layout (`4.25 bpw`) is directly reused with stochastic rounding.
  - **`closeness`:** Replace deterministic RTN with `FP4-E2M1-BlockSR-Accum` or `FP4-E2M1-StratifiedSR-VR`.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Use global per-tensor FP4 E2M1 stochastic rounding to avoid $B=32$ block exponent overhead.
  - **`breaks_at`:** Sparse outlier blocks ($18\times$–$24\times$ magnitude in just 3 of 128 blocks) inflate global $\Delta$ by $18\times$–$24\times$, multiplying variance $\Delta^2 / 4$ by $324\times$–$576\times$ and losing `>= 23.39 dB` vs StratifiedSR-VR.
  - **`salvage`:** Unbiased SR expectation holds globally, only variance explodes.
  - **`closeness`:** Works only on homogeneous Gaussian gradients with no outlier blocks; use $B=32$ microscaling (`+0.25 bpw`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Implement stateless counter-based Philox/WyHash stratified dither generation in CUDA/Triton backward GEMM epilogues for zero-overhead `FP4-E2M1-StratifiedSR-VR`.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 72 (FP4 E2M1 Stochastic Rounding Variance Bounds):** `[Empirical Note — Promising]` `FP4-E2M1-StratifiedSR-VR` achieves `48.43–49.42 dB` accumulated gradient SQNR at $T=64$ (`> 20x` lower variance than i.i.d. `BlockSR`, `>= +27.55 dB` over deterministic RTN) while preserving exact marginal unbiasedness, backed by 10 Lean 4.36.0 proofs (`fp4-e2m1-stochastic-rounding-grad/`).
- **Wave 72:** `[Empirical Note — Not Promising / Falsified]` Deterministic FP4 RTN (`100%` small-gradient stagnation), per-tensor SR (`>= 23.39 dB` loss from $k^2$ outlier variance blowup), and 99th-percentile clipped RTN (`< 1.1 dB`) are falsified (`fp4-e2m1-stochastic-rounding-grad/`).
