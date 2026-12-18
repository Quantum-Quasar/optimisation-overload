# Ledger: Hardware-Native Sub-4-Bit FP4 + Hybrid E4M3/E5M2 Micro-Exponent Backward-Gradient Training
- **Directory:** `fp4-hybrid-bwd-quant/`
- **Audit Section(s):** `Section 4.5`, `Section 5.2.1`, `Guardrail C9` (Wave 15 · 2027+ Frontier #1)
- **Verification Contract:** `python3 fp4-hybrid-bwd-quant/verify.py` (`PASS`, `18.61s` CPU; `/usr/bin/lean fp4-hybrid-bwd-quant/proofs.lean` `PASS`, `0 sorry`, `0` custom axioms; `pytest -q fp4-hybrid-bwd-quant/tests` `10 passed`)
- **Last Updated:** Wave 15 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **DynaBias-HyScale-FP4 (B=16 & B=32) + Dual-Axis Hadamard + VO-SR** | `[PROMISING]` | **0.00%** scale underflow & **0.00%** overflow on 9-decade (`10^-7..10^2`) gradients (`+18.52 dB` small-row SQNR vs NVFP4); closes Transformer-MLP val-loss gap vs BF16 completely (**-0.12%** at B=16 / `4.50` b/e, **-0.29%** at B=32 / `4.25` b/e vs `+1.41%` MXFP4 & `+0.51%` NVFP4) | Bit-exact codec (`0/267` mismatches); Lean 4 proven (`0 sorry`); unbiased VO-SR (`0.0006` MC bias) | Exact `breaks_at` ceiling at `9.575` decades (`3.758e9x` block-max ratio; `15.48%` underflow at 11 decades, where E8M0 fallback is required) |
| **Machine-Checked Lean 4.36.0 Core Proof Suite (`proofs.lean`)** | `[PROMISING]` | 8 core theorems (10 declarations) verified in pure Lean 4.36.0 `Init` (`0 sorry`, `0` custom axioms): bit-budget invariance, `16,384x` range gain, zero-underflow theorem, loss-scale impossibility, `3.16x` SR variance reduction vs E8M0, VO-SR unbiasedness & strict optimality, Hadamard parity | Exact formal proof (`0 sorry`) | Applies to all OCP FP4 E2M1 + 8-bit UE4M3/UE5M2/E8M0 microscaling hardware |
| **Uniform E5M2 Micro-Exponents on Dense Forward Activations** | `[MIXED]` | Eliminates 9-decade backward underflow (`0.00%`), but loses **-0.96 dB** SQNR on dense Gaussian forward activations (`18.98 dB` vs `19.94 dB` for DynaBias-HyScale B16 with `100%` UE4M3 residency) | Bit-exact codec | Strictly dominated by SignBit-HyScale on dense activations at identical `4.50` b/e budget |
| **Uniform E4M3 Block-16 (NVFP4) on Wide-Range Backward Gradients** | `[NOT PROMISING]` | **42.63%** scale underflow and **1.51 dB** small-row SQNR on 9-decade gradients; **7.88%** backward scale underflow and **+0.51%** val-loss gap in Transformer-MLP training | Bit-exact codec | Guardrail C9 cliff: E4M3FN's `5.36`-decade (`229,376x`) scale span cannot represent 7–9 decade backward gradients |
| **Naive Global Loss Scaling (`1e3x`) on E4M3/NVFP4** | `[NOT PROMISING]` | Collapses 9-decade SQNR to **0.04 dB** (**31.69%** scale overflow + **8.79%** underflow); Transformer-MLP training suffers **100.00%** backward scale overflow and **+14.63%** val-loss degradation | Bit-exact codec; impossibility proven in Lean 4 Theorem 4 | Dynamic-range conservation: scalar multiplication shifts the E4M3 window without widening it |
| **Unrotated FP4 Backward on `±12σ` Outlier Gradients** | `[NOT PROMISING]` | **-4.80 dB** SQNR collapse on `±12σ` outliers (`14.62 dB` vs `19.42 dB` rotated) and **+4.23%** Transformer-MLP val-loss degradation vs BF16 | Bit-exact codec | Block max is dominated by single outlier channel, starving 15–31 normal entries of FP4 dynamic range |

## Reusable Verified Primitives (For Other Problems)
- **`SignBit-HyScale 8-Bit Codec` (`fp4-hybrid-bwd-quant/formats_hyscale.py`, Lean Theorem 1):** Zero-overhead sign-bit-stolen per-block hybrid scale format (`bit7=0` $\to$ UE4M3 `[2^-9, 448]`, `bit7=1` $\to$ UE5M2 `[2^-16, 57344]`; 251 finite codes, `0` round-trip mismatches, exact `4.50` b/e at `B=16` and `4.25` b/e at `B=32`).
- **`DynaBias Tensor Exponent-Bias Anchor` (`compute_dynabias_tensor_scale`, Lean Theorems 2–3):** Closed-form anchor selector maximizing 3-bit-mantissa UE4M3 block residency while guaranteeing `0.00%` block-scale underflow and overflow up to `9.575` decades (`3.758e9x` block-max ratio).
- **`Ceil-Scaled VO-SR + Dual-Axis Rademacher-Hadamard` (`encode_fp4_sr`, `dual_axis_hadamard_2d`, Lean Theorems 5–8):** Exact unbiased non-uniform FP4 stochastic rounding with proven strict variance optimality, `3.16x` (`256/81`) worst-case SR variance reduction over E8M0, and `<1.78e-15` 2D orthogonal GEMM invariance.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Uniform E4M3FN block-16 micro-exponent scaling (NVFP4) applied directly to wide-dynamic-range backward gradients.
  - **`breaks_at`:** Block-max dynamic range $> 229{,}376\times$ (`5.36` decades); at `9.0` decades (`10^-7..10^2`), produces `42.63%` block-scale underflow and collapses small-row SQNR to `1.51 dB` (and `7.88%` underflow / `+0.51%` val-loss gap in Transformer-MLP training).
  - **`salvage`:** UE4M3's 3-bit mantissa remains optimal for the top `4.46` decades (`[2^-6, 448]`) and dense forward activations (`20.43 dB` nearest / `19.94 dB` ceil), directly reused as the `bit7=0` branch of `SignBit-HyScale`.
  - **`closeness`:** Holds when gradient dynamic range is $\le 5.36$ decades (e.g., LayerNorm-stabilized narrow layers); revived universally up to `9.575` decades by stealing unused `bit7` for per-block UE5M2 fallback.

- **`kind`:** `counterexample`
  - **`strategy`:** Naive global static/dynamic loss scaling (`c = 1000x`) on E4M3/NVFP4 backward gradients to rescue underflowing small blocks.
  - **`breaks_at`:** Mathematically impossible for ANY $c > 0$ whenever $g_{\max} / g_{\min} > 229{,}376$ (Lean Theorem 4); empirically at `c = 1000x`, 9-decade SQNR collapses to `0.04 dB` (`31.69%` overflow + `8.79%` underflow) and Transformer-MLP loss degrades by `+14.63%` (`100.00%` backward scale overflow).
  - **`salvage`:** Global tensor scale $S_{\text{tensor}}$ is still useful for anchoring a *hybrid* format's sweet spot (as in `DynaBias`), provided the per-block scale format itself spans the required dynamic range.
  - **`closeness`:** Only works when the *entire* gradient tensor fits within `5.36` decades and is merely shifted below FP16/FP8 normal range.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Unrotated FP4 backward quantization without Hadamard rotation on `±12σ` channel-outlier tensors.
  - **`breaks_at`:** Single `±12σ` channel per 16–32 block inflates block scale by `~4x`, causing `-4.80 dB` SQNR collapse (`14.62 dB` vs `19.42 dB`) and `+4.23%` Transformer-MLP validation loss degradation vs BF16.
  - **`salvage`:** Block-wise FP4 quantizer + VO-SR remain valid once preceded by orthonormal block Rademacher-Hadamard rotation (`<1.78e-15` exact 2D parity).
  - **`closeness`:** Acceptable only on strictly sub-Gaussian, outlier-free tensors (`kurtosis <= 3`).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Uniform E5M2 block micro-exponents applied to dense forward activations.
  - **`breaks_at`:** Dense Gaussian activations (`128 × 256`) suffer `-0.96 dB` SQNR loss (`18.98 dB` vs `19.94 dB` for `DynaBias-HyScale B16`) because every block wastes 1 mantissa bit even when dynamic range is `< 2` decades.
  - **`salvage`:** UE5M2's `[2^-16, 57344]` range is ideal as the `bit7=1` tail branch of `SignBit-HyScale`.
  - **`closeness`:** Parity with `SignBit-HyScale` only when `>90%` of blocks sit outside UE4M3's `[2^-6, 448]` normal window.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `SignBit-HyScale` bit-7 decode mux + `DynaBias` two-pass reduction into a Blackwell/Rubin Triton/PTX microkernel benchmark to measure real silicon latency overhead (`<2%` predicted over NVFP4).
- [ ] Extend `DynaBias-HyScale` with automatic per-tensor E8M0 fallback when live block dynamic range exceeds the proven `9.575`-decade ceiling (e.g., extreme MoE routing gradients > 10 decades).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.5 / 5.2.1 (Guardrail C9 Resolution):** `[Empirical Note — Promising]` `SignBit-HyScale-FP4 + DynaBias + Dual-Axis Hadamard + VO-SR` (`fp4-hybrid-bwd-quant/`) resolves Guardrail C9 at **0 extra bits** (`4.50` b/e at `B=16`, `4.25` b/e at `B=32`) by stealing the unused MSB sign bit of positive 8-bit FP8 scales (`bit7=0` UE4M3 / `bit7=1` UE5M2). Eliminates 9-decade (`10^-7..10^2`) backward scale underflow (`42.63% -> 0.00%`, `+18.52 dB` small-row SQNR) and closes the Transformer-MLP BF16 loss gap (`-0.12%` at `B=16`, `-0.29%` at `B=32` vs `+1.41%` MXFP4), backed by 8 machine-checked Lean 4.36.0 core theorems (`0 sorry`). Naive global loss scaling is formally falsified (`+14.63%` loss, Lean Theorem 4).
