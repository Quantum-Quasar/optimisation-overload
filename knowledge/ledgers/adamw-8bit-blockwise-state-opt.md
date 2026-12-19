# Ledger: 8-Bit Blockwise Dynamic-Exponent AdamW State Quantization & Drift Bounds
- **Directory:** `adamw-8bit-blockwise-state-opt/`
- **Audit Section(s):** `Wave 77 — Large-Scale Distributed Training & Optimization`
- **Verification Contract:** `python3 adamw-8bit-blockwise-state-opt/verify.py` (`PASS`), `/usr/bin/lean adamw-8bit-blockwise-state-opt/proofs.lean` (`PASS`), `pytest -q adamw-8bit-blockwise-state-opt/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 77 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Blockwise-DynamicTree-8Bit-AdamW`** | `[PROMISING]` | Compresses optimizer HBM by `3.94x` (`142.19 GB` vs `560.0 GB` on 70B), cuts normal-block outlier error by `36.7x` vs D1, converges without divergence (`mean_update_drift=0.005247`). | Bounded drift | Deterministic rounding can still zero tiny `v_t` inside an outlier's own block |
| **`Stochastic-Floor-Blockwise-8Bit-AdamW`** | `[PROMISING]` | Adds unbiased stochastic rounding + `v_t` floor (`1e-16`), cutting mean update drift to `0.000812` (`6.5x` tighter than A1, `>24,000x` tighter than D1) and reaching `0.000493` loss vs `0.000422` FP32 at `3.94x` compression. | Bounded drift (`<1e-3`) | Requires block size `B <= 2048` and non-zero `v_t` floor |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `>3.9x` (`B=256`) and `>3.99x` (`B=2048`) compression, blockwise outlier isolation, denominator floor safety, and linear drift bounds. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Global-PerTensor-Linear-Int8`** | `[NOT PROMISING]` | Single global absmax scale yields `36.7x` worse normal-block error and diverges catastrophically (`final_loss=123,640.46`, `mean_update_drift=19.75`). | Lossy (diverges) | Single `25-sigma` outlier collapses dynamic range of all normal channels |
| **Dead End D2: `Unscaled-FixedRange-FP8-State`** | `[NOT PROMISING]` | Fixed-exponent FP8 E4M3 underflows small `v_t < 2^-9` to zero, causing denominator blowup and divergence (`final_loss=222,356.35`, `mean_update_drift=11.15`). | Lossy (diverges) | Fixed exponent range cannot represent `v_t ~ 1e-10..1e-4` |
| **Dead End D3: `FP32-Uncompressed-AdamW`** | `[NOT PROMISING]` | Exact reference (`final_loss=0.000422`) but requires `8.0 bytes/param` (`560 GB` on 70B, `3.94x` higher HBM). | Exact baseline | Hardware HBM wall on large-scale Transformer training |

## Reusable Verified Primitives (For Other Problems)
- **`build_dynamic_exponent_codebook` & `quantize_dequantize_blockwise_dynamic`** (`adamw-8bit-blockwise-state-opt/simulator.py`): 256-level signed/unsigned log-spaced LUT with stochastic rounding and `v_t` floor.
- **Lean 4.36.0 Optimizer Quantization Theorems (`adamw-8bit-blockwise-state-opt/proofs.lean`)**: 10 zero-dependency theorems (`blockwise_256_over_39x_compression`, `blockwise_outlier_isolation`, `second_moment_floor_prevents_div_zero`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Quantize AdamW `m_t` and `v_t` with uniform linear INT8 and a single per-tensor absmax scale.
  - **`breaks_at`:** A single `25-sigma` outlier channel inflates the global scale, zeroing normal channels' `v_t` and driving `final_loss = 123,640.46` (`mean_update_drift = 19.75`, diverged).
  - **`salvage`:** `2.0 bytes/param` raw payload size.
  - **`closeness`:** Partition tensors into independent `B=256..2048` blocks with per-block FP32 absmax scales and a dynamic-exponent LUT (`Stochastic-Floor-Blockwise-8Bit-AdamW`).
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D2 — Store AdamW states directly in unscaled FP8 E4M3 (`min subnormal = 2^-9`).
  - **`breaks_at`:** Second-moment entries `v_t < 1e-3` underflow to `0.0`, exploding `m_t / (sqrt(v_t) + eps)` to `final_loss = 222,356.35` (`diverged = True`).
  - **`salvage`:** Hardware FP8 tensor-core storage format for activations/weights.
  - **`closeness`:** Always pair 8-bit optimizer states with per-block absmax scaling + positive `v_t` floor.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Retain uncompressed FP32 `m_t` and `v_t` states (`8 bytes/param`).
  - **`breaks_at`:** `560 GB` optimizer state footprint for 70B parameters (`3.94x` higher than 8-bit blockwise).
  - **`salvage`:** Gold-standard exact reference for drift calibration.
  - **`closeness`:** Use `Stochastic-Floor-Blockwise-8Bit-AdamW` (`142.19 GB` on 70B, `<1e-3` mean update drift).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Stochastic-Floor-Blockwise-8Bit-AdamW` to 4-bit blockwise second-moment (`v_t`) + 8-bit first-moment (`m_t`) hybrid quantization for `5.3x` optimizer HBM compression.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 77 (8-Bit Blockwise Dynamic-Exponent AdamW):** `[Empirical Note — Promising]` `Stochastic-Floor-Blockwise-8Bit-AdamW` cuts optimizer HBM by `3.94x` (`142.19 GB` vs `560 GB` on 70B) with `0.000812` mean update drift (`0.000493` vs `0.000422` FP32 loss) under `+/-25-sigma` outliers, backed by `10` Lean 4.36.0 proofs (`adamw-8bit-blockwise-state-opt/`).
- **Wave 77:** `[Empirical Note — Not Promising / Falsified]` Global per-tensor linear INT8 (`final_loss=123,640`, diverged), unscaled FP8 E4M3 (`final_loss=222,356`, diverged), and uncompressed FP32 (`560 GB` HBM wall) are falsified (`adamw-8bit-blockwise-state-opt/`).
