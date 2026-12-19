# Ledger: Factored Second-Moment CAME/Adafactor + Confidence-Guided FP8 Moment Quantization
- **Directory:** `adafactor-came-sublinear-opt-mem/`
- **Audit Section(s):** Wave 58 — Sublinear Optimizer HBM State via Factored Moments & Blockwise FP8
- **Verification Contract:** `python3 adafactor-came-sublinear-opt-mem/verify.py` (`PASS`)
- **Last Updated:** Wave 58 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `CAME-ConfFP8`** | `[PROMISING]` | **`6.919x`** HBM reduction at $128^2$ (**`7.642x`** at $1024^2$); **`0.075566`** final loss (**`-12.25%`** vs FP32-AdamW `0.086117`) | Exact byte model + Lean 4 (`came_beats_6x_general`) | Blockwise FP8-E4M3 ($B=128$) isolates outliers while factored $(R_u, C_u)$ confidence damps step variance |
| **Algo 2: `Adafactor-BlockFP8-EMA`** | `[PROMISING]` | **`7.314x`** HBM reduction at $128^2$; **`0.087344`** final loss (`+1.4%` vs FP32-AdamW) | Exact byte model + Lean 4 (`adafactor_fp8_beats_7x_at_128`) | Stochastic-rounded blockwise FP8 EMA preserves momentum signal without confidence matrix overhead |
| **`Naive-Adafactor-NoMomentum`** | `[MIXED]` | **`128.0x`** state reduction (`1,024 B`), but **`0.079723`** final loss (`+5.5%` worse than `CAME-ConfFP8`) | Exact FP64 | Zero first moment exposes weights to raw unsmoothed mini-batch variance |
| **F1: `Unscaled-Global-FP8-Moments`** | `[NOT PROMISING]` | **`1.001567`** final loss (**`13.25x`** worse than `CAME-ConfFP8`) at only `3.999x` HBM reduction | Exact FP8-E4M3 sim | Single global scale underflows non-outlier channels when $60\times$ outlier rows dominate `amax` |
| **F2: `Static-INT4-Moments-NoConfidence`** | `[NOT PROMISING]` | **`53.589811`** final loss (**`709x`** worse than `CAME-ConfFP8`; diverges) | Exact INT4 sim | Fixed uniform 4-bit clipping destroys second-moment dynamic range and destabilizes adaptive denominator |

## Reusable Verified Primitives (For Other Problems)
- **`BlockwiseStochasticFP8Quantizer`**: Vectorized FP8-E4M3 blockwise quantizer ($B=128$, 3.125% scale metadata overhead) with optional unbiased stochastic rounding (`adafactor-came-sublinear-opt-mem/simulator.py:quantize_fp8_e4m3_blockwise`, overhead bound proved in `proofs.lean:blockwise_scale_overhead_bound`).
- **`FactoredConfidenceDamping`**: Sublinear $O(m+n)$ rank-1 factorization of $(u_t - m_q)^2$ guaranteeing $>6\times$ optimizer HBM compression for all $n \ge 64$ (`simulator.py:run_optimizer`, proved in `proofs.lean:came_beats_6x_general`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** F1 — `Unscaled-Global-FP8-Moments`: quantize dense $m, v$ to FP8-E4M3 using a single per-tensor global scale.
  - **`breaks_at`:** Row/channel outlier ratio $\ge 60\times$ (squared gradient dynamic range $\ge 3600\times$ with $12\times$ bursts): global `amax` pushes normal channels below FP8-E4M3 subnormal resolution ($2^{-9} \cdot \text{scale}$), yielding `1.001567` final loss (`13.25x` worse than `CAME-ConfFP8`).
  - **`salvage`:** FP8-E4M3 1-byte storage layout is viable once paired with blockwise scaling ($B=128$) and factored FP32 second moments.
  - **`closeness`:** Only works on perfectly isotropic, outlier-free tensors with dynamic range $< 100\times$.
- **`kind`:** `counterexample`
  - **`strategy`:** F2 — `Static-INT4-Moments-NoConfidence`: pack $m, v$ into static uniform INT4 (`clip_val` fixed) without dynamic block scales or confidence damping.
  - **`breaks_at`:** Immediately under anisotropic gradients (`row_scale=60`): uniform 4-bit quantization clips $v$ and injects coarse step bias, exploding loss to `53.589811` (`709x` worse).
  - **`salvage`:** Confirms that 4-bit moment compression requires non-uniform (normal-float/blockwise) quantization plus FP32 factored second moments.
  - **`closeness`:** Could only converge with dynamic per-block logarithmic quantization and strict gradient clipping.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `CAME-ConfFP8` with ZeRO-2 / FSDP optimizer state sharding to measure combined HBM + all-gather communication savings.
- [ ] Extend blockwise FP8 moment quantization to MXFP8 (`block_size=32`, E8M0 shared exponent) on Blackwell tensor cores.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 58 (CAME/Adafactor Sublinear FP8 Optimizer State):** `[Empirical Note — Promising]` `CAME-ConfFP8` and `Adafactor-BlockFP8-EMA` cut optimizer HBM state by **`6.92x–7.64x`** over FP32-AdamW while matching or beating convergence (`0.0756` vs `0.0861` loss), falsifying global-scale FP8 (`13.25x` worse) and static INT4 (`709x` worse) (`adafactor-came-sublinear-opt-mem/`, 9 Lean 4.36.0 theorems).
