# Ledger: NormalFloat4 Double-Quantization Block-Size & Second-Order Scale Bit-Allocation
- **Directory:** `nf4-double-quant-block-opt/`
- **Audit Section(s):** `Wave 72 — NormalFloat4 Double-Quantization Block-Size & Second-Order Scale Bit-Allocation`
- **Verification Contract:** `python3 nf4-double-quant-block-opt/verify.py` (`PASS`), `/usr/bin/lean nf4-double-quant-block-opt/proofs.lean` (`PASS`), `pytest -q nf4-double-quant-block-opt/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 72 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`NF4-DoubleQuant-LogScale-B64`** | `[PROMISING]` | `18.32–18.94 dB` SQNR at `4.1289 bpw`; `> 99%` lower scale MSE vs 4-bit linear DQ and `>= +3.13 dB` over INT4-SingleQuant (`4.50 bpw`). | Exact zero handling; lossy 4-bit | Log-domain unsigned 8-bit scale quantization preserves uniform relative error across 25x variance spreads |
| **`NF4-AdaptiveBlock-ParetoDQ`** | `[PROMISING]` | `19.65–19.84 dB` SQNR at `4.1050 bpw`; `>= +0.90 dB` over LogScale-B64 at lower bpw, `>= +4.03 dB` over D1, `>= +6.39 dB` over D2, `>= +8.80 dB` over D3. | Exact zero handling; lossy 4-bit | Crest-factor routing allocates `B1=32` (6b log scale) to top-25% heavy-tailed chunks and `B1=128` (8b log scale) to smooth Gaussian chunks |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving NF4 cardinality, 6112-bit superblock savings, `< 0.13 bpw` overhead, and adaptive bit-budget dominance. | Exact (machine-checked) | Unconditional over exact arithmetic |
| **Dead End D1: `INT4-Uniform-SingleQuant-B64`** | `[NOT PROMISING]` | `15.02–15.81 dB` at `4.5000 bpw` (`>= 4.03 dB` worse than Adaptive-ParetoDQ while costing `0.395 bpw` more). | Lossy 4-bit | Uniform grid mismatches Gaussian density and FP32 scales waste `0.50 bpw` |
| **Dead End D2: `NF4-CoarseBlock-B512-NoDQ`** | `[NOT PROMISING]` | `13.14–13.26 dB` at `4.0625 bpw` (`>= 6.39 dB` worse than Adaptive-ParetoDQ). | Lossy 4-bit | `8x` wider block exposes 512 weights to every localized outlier spike |
| **Dead End D3: `NF4-Naive4BitLinearScaleDQ`** | `[NOT PROMISING]` | `10.28–10.89 dB` at `4.0645 bpw` (`>= 8.80 dB` worse than Adaptive-ParetoDQ). | Lossy 4-bit | 16-level linear scale grid zeroes out small-variance channels when absmax ratios exceed `8x` |

## Reusable Verified Primitives (For Other Problems)
- **`double_quant_scales_log`** (`nf4-double-quant-block-opt/simulator.py`): Unsigned log-domain second-order scale quantizer achieving `< 2%` worst-case relative scale error across 3 orders of magnitude.
- **`run_alg2_nf4_adaptive_pareto_dq`** (`nf4-double-quant-block-opt/simulator.py`): Crest-factor-guided heterogeneous block-size (`B1 in {32, 128}`) NF4 allocator that strictly Pareto-dominates uniform `B1=64` on both SQNR and effective bpw.
- **Lean 4.36.0 Double-Quant Theorems (`nf4-double-quant-block-opt/proofs.lean`)**: `double_quant_strictly_saves_vs_single`, `adaptive_pareto_scale_overhead_le_fixed`, `double_quant_error_decomposition`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Eliminate double-quantization metadata overhead by enlarging first-order NF4 block size from `B1=64` to `B1=512`.
  - **`breaks_at`:** Localized outlier spikes `>= 7x` row std occur in `>= 15%` of channels; `B1=512` dilutes 8x more weights per spike, losing `>= 6.39 dB` SQNR vs Adaptive-ParetoDQ.
  - **`salvage`:** Coarse blocks (`B1=128`) are safe on low-crest Gaussian chunks when routed selectively via `NF4-AdaptiveBlock-ParetoDQ`.
  - **`closeness`:** Viable only after Hadamard/Cayley incoherence rotation removes all localized weight spikes (`crest < 3.5`).
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Push double-quantization scale width down to 4-bit linear quantization (`b1q=4`) to approach `4.06 bpw`.
  - **`breaks_at`:** Cross-channel absmax scale ratios `>= 8x` (typical `15x–30x` in LLM projections) cause scales `< max/30` to quantize to `0.0` on a 16-level linear grid, losing `>= 8.80 dB` SQNR.
  - **`salvage`:** Second-order superblock grouping (`B2=256`) works cleanly when paired with log-domain 6-bit or 8-bit scale quantization.
  - **`closeness`:** Replace linear scale grid with `double_quant_scales_log` (log-domain 6-bit/8-bit), which recovers `> 99%` of scale fidelity.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse 1-bit per-128-chunk routing mask into warp-level NF4 dequantization kernels with shared-memory LUT prefetch.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 72 (NF4 Double-Quantization Block-Size & Scale Bit-Allocation):** `[Empirical Note — Promising]` `NF4-AdaptiveBlock-ParetoDQ` achieves `19.65–19.84 dB` SQNR at `4.1050 bpw`, outperforming fixed `LogScale-B64` (`>= +0.90 dB` at lower bpw) and `INT4-SingleQuant` (`>= +4.03 dB` while saving `0.395 bpw`), backed by 10 Lean 4.36.0 proofs (`nf4-double-quant-block-opt/`).
- **Wave 72:** `[Empirical Note — Not Promising / Falsified]` Coarse `B1=512` NF4 (`>= 6.39 dB` loss) and naive 4-bit linear double-quantized scales (`>= 8.80 dB` loss) are falsified on non-stationary LLM weights (`nf4-double-quant-block-opt/`).
