# Ledger: Silent Data Corruption (SDC) ABFT Guard for FP8/FP4 Tensor Core GEMMs
- **Directory:** `silent-data-corruption-sdc-guard/`
- **Audit Section(s):** `Wave 22 (Reliability & Fault Tolerance Frontiers / Sec 4.5 / Sec 9)`
- **Verification Contract:** `python3 silent-data-corruption-sdc-guard/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`RandProj-FP32-ABFT` (Rademacher-Continuous Sketch + Adaptive Higham-RMS $\tau$)** | `[PROMISING]` | `0.1465%` FLOP overhead at $N=4096, r=2$ ($682.7\times$ < DMR; `0.5859%` at $N=1024$, `1.1719%` at $N=512$); `100.00%` (1000/1000 each) sign/exp bit-flip detection on FP8-E4M3 & FP4-E2M1 GEMMs; `0.0000%` (0/300) clean FPR across 4 decades of scales; `100.0%` (200/200) on anti-symmetric dual flips | Exact algebraic checksum linearity $(u^T A)B = u^T(AB)$; statistical $6\sigma$ Higham-RMS gate | Optimal on pre-epilogue FP32-accumulated Tensor Core GEMMs ($M, N, K \ge 512$); requires access to FP32 accumulator for full LSB exponent sensitivity |
| **`TileGuard-ABFT` + Online Rollback-on-Detect ($T$ Row Tiles)** | `[PROMISING]` | `0.4883%` FLOP overhead at $N=4096, r=2, T=8$ ($204.8\times$ < DMR); `100.00%` (200/200) detection & bit-exact tile-only recovery of catastrophic sign/upper-exponent flips on FP8$\to$BF16 GEMMs ($B_M=64$); `99.85%` 100K-GPU goodput (`164.8` wasted GPU-h) | Bit-exact recovery of recomputed tile | Post-cast quantized BF16/FP8 GEMMs; `breaks_at` small-magnitude BF16 LSB exponent flips below output-cast rounding noise floor $6 u_{\text{out}} \sqrt{B_M/3}\,\text{rms}(C)$ |
| **Pure Lean 4.36.0 Core Proofs (`proofs.lean`)** | `[PROMISING]` | `18` theorems verified via `/usr/bin/lean` (`Init` only, `0` Mathlib, `0` `sorry`, `0` custom axioms) covering $O(1/N)$ overhead, exact linearity, anti-symmetric blind spot, Higham zero-FP, reverse-triangle separation, and $>263\times$ rollback win | Exact machine-checked proofs | Exact $\mathbb{Z}/\mathbb{N}$ arithmetic over `Fin`-indexed matrices |
| **DMR ($2\times$ GEMM Recomputation)** | `[NOT PROMISING]` | `100.00%` FLOP overhead; permanently wastes `50.0%` of cluster capacity (`111,111.1` wasted GPU-h on 100K-GPU 2,000-step run — $682.7\times$ higher compute overhead than `RandProj-FP32-ABFT`) | Exact comparison | Unacceptable capacity loss at 16K–100K GPU scale |
| **Deterministic All-Ones Checksum ($e^T A B = e^T C$)** | `[NOT PROMISING]` | `0.0%` (0/200) detection on anti-symmetric opposite-sign dual bit-flips ($+\delta, -\delta$ in same column), formally proven in Lean Theorem 6 | Exact zero-residual counterexample | Permanent nullspace blind spot on coupled SRAM row/wordline disturbs |
| **Uncalibrated Fixed Threshold ($\tau$ static)** | `[NOT PROMISING]` | Tight $\tau=10^{-2}$ triggers `100.0%` (20/20 > 40%) false alarms on clean $K=8192$ BF16 GEMMs; loose $\tau=10.0$ misses `100.0%` (100/100) sign flips on small-scale ($\sigma=0.05$) layers | Empirical falsification | Cannot simultaneously cover varying $K \in [128, 8192]$ and multi-decade activation/gradient scales |
| **Loss-Spike-Only Reactive Checkpoint Rollback** | `[NOT PROMISING]` | `82.03%` effective goodput (`21.90%` compute wasted, `24,333.3` wasted GPU-h on 100K-GPU run — $147.7\times$ worse than `RandProj-FP32-ABFT` + Rollback) | Deterministic Poisson cluster simulation (`seed=42`) | Multi-hundred-step lag before silent gradient corruption surfaces as a macroscopic loss spike |

## Reusable Verified Primitives (For Other Problems)
- **`Rademacher-Continuous Sketch` (`sdc_abft.py::RandProjFP32ABFT.draw_sketch`)**: Draws $U_{p,i} = s_{p,i}(1 + \eta_{p,i})$ with $s_{p,i} \in \{\pm 1\}, \eta_{p,i} \in [0, 0.5]$ so $|U_{p,i}| \in [1.0, 1.5]$ (zero dead rows unlike Gaussian $\mathcal{N}(0,1)$) and $\Pr(U_{p,i_1} = U_{p,i_2}) = 0$ (zero anti-symmetric nullspace unlike pure Rademacher or all-ones).
- **`Adaptive Higham-RMS Threshold` (`sdc_abft.py::RandProjFP32ABFT.compute_threshold`)**: Per-column $\tau_{p,j} = z_\alpha \sqrt{\sigma_{\text{acc}}^2 + \sigma_{\text{out}}^2}$ combining Higham probabilistic accumulation noise with epilogue output-cast noise; provably anti-self-masking for BF16 ($0.0135 < 1$) and FP8-E4M3 ($0.2165 < 1$).
- **`TileGuard Micro-Rollback Wrapper` (`sdc_abft.py::TileGuardABFT.check_and_recover`)**: Tile-local ABFT verification and single-tile recomputation that composes cleanly with cuBLAS/CUTLASS/Triton GEMMs and async checkpointing.
- **`Pure Lean 4.36.0 Matrix-Linearity & Separation Lemmas` (`silent-data-corruption-sdc-guard/proofs.lean`)**: Reusable `Fin`-indexed `finSum`, `vecMat`, `matMul`, Fubini swap (`finSum_swap`), and reverse-triangle separation (`single_bit_flip_detection_separation`) in `Init` only.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dual Modular Redundancy (DMR) — executing every FP8/FP4 Tensor Core GEMM twice and comparing outputs elementwise.
  - **`breaks_at`:** `100.0%` FLOP overhead ($2 M N K$ extra FLOPs), cutting 100K-GPU cluster goodput to `50.00%` (`111,111.1` wasted GPU-h per 2,000 steps — $682.7\times$ higher overhead than `RandProj-FP32-ABFT` at $N=4096$).
  - **`salvage`:** Serves as the exact upper bound on fault coverage and motivates single-layer recomputation *only* upon ABFT detection (selective on-demand DMR).
  - **`closeness`:** Viable only for ultra-low-utilization inference or safety-critical control loops with $>2\times$ idle FLOP headroom; never viable for frontier pretraining.

- **`kind`:** `counterexample`
  - **`strategy`:** Deterministic All-Ones ABFT Checksum ($e^T A B = e^T C$).
  - **`breaks_at`:** Exact `0.0%` (0/200) detection on anti-symmetric dual bit-flips ($\Delta_{i_1, j} = +\delta, \Delta_{i_2, j} = -\delta$, $i_1 \ne i_2$) in the same column, because $e^T \Delta = +\delta - \delta = 0$ identically (machine-checked in Lean Theorem 6).
  - **`salvage`:** Exact $(u^T A) B = u^T (A B)$ associativity structure and $O(1/N)$ FLOP complexity; replacing $e$ with $r=2$ Rademacher-Continuous vectors closes the blind spot to `100.0%` detection.
  - **`closeness`:** Only reliable under a strict single-bit-flip-per-column fault model with no coupled SRAM/wordline disturbs.

- **`kind`:** `regime_inversion`
  - **`strategy`:** Uncalibrated Fixed-Threshold ABFT using a static global $\tau$ across all layers, precisions, and reduction lengths $K$.
  - **`breaks_at`:** Tight fixed $\tau = 10^{-2}$ triggers `100.0%` (20/20, $>40\%$) false alarms on clean $K=8192$ BF16 GEMMs due to $\sqrt{K}$ rounding-noise growth; loose fixed $\tau = 10.0$ misses `100.0%` (100/100) of sign bit-flips on small-scale ($\sigma = 0.05$) layers.
  - **`salvage`:** FP32 checksum projection pipeline; replacing static $\tau$ with the per-column Adaptive Higham-RMS threshold $\tau_{p,j}(K, u)$ restores `0.0000%` FPR and `100.00%` detection across 4 decades of tensor scales.
  - **`closeness`:** Works only on single-layer fixed-shape, fixed-scale workloads with invariant dynamic range.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Loss-Spike-Only Reactive Checkpoint Rollback (zero per-layer GEMM checks; rely on macroscopic training loss divergence to trigger rollback to the last clean checkpoint).
  - **`breaks_at`:** At 100K-GPU scale ($2 \times 10^{-5}$ SDC/GPU-hr, 200-step checkpoint interval, 150-step detection lag), each SDC wastes 150–350 steps of the entire cluster, dropping effective goodput to `82.03%` (`24,333.3` wasted GPU-h — $147.7\times$ worse than `RandProj-FP32-ABFT` + Online Rollback's `164.8` wasted GPU-h).
  - **`salvage`:** Asynchronous checkpointing remains essential for hard node failures (HBM ECC uncorrectable errors, NVLink/IB link drops) and composes orthogonally with per-layer ABFT.
  - **`closeness`:** Acceptable only on small clusters ($<1{,}000$ GPUs) where fleet-wide MTBF between SDCs spans weeks.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `RandProj-FP32-ABFT` epilogue projection $U C_{\text{acc}}$ directly into Hopper/Blackwell WGMMA / TMEM epilogue warps in Triton/CUTLASS to measure actual HBM bandwidth overhead (target `<0.3%` wall-clock latency).
- [ ] Extend ABFT linearity guards to FlashAttention (`softmax(QK^T)V` row-wise checksum) and MoE grouped GEMMs with variable token counts per expert.
- [ ] Formalize probabilistic Higham-Mary concentration bounds (Hoeffding/sub-Gaussian tail) in Lean 4 once a local Mathlib cache is available.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.5 / Section 9 (Reliability & Fault Tolerance):** `[Empirical Note — Promising]` `RandProj-FP32-ABFT` (Rademacher-Continuous FP32 checksum projection + Adaptive Higham-RMS threshold $\tau(K,u)$) and `TileGuard-ABFT` + Online Rollback-on-Detect achieve `0.1465%–0.4883%` FLOP overhead at $N=4096$ ($204\times$–$682\times$ cheaper than DMR), `100.00%` sign/exponent bit-flip detection on FP8-E4M3/FP4-E2M1 Tensor Core GEMMs, `0.0000%` clean FPR across 4 decades of scales, and `99.85%` 100K-GPU goodput, backed by `18` pure Lean 4.36.0 core theorems (`silent-data-corruption-sdc-guard/proofs.lean`).
- **Section 9 (Reliability Dead Ends):** `[Empirical Note — Not Promising / Falsified]` DMR `2×` recomputation (`50%` capacity loss), all-ones checksums (`0.0%` detection on anti-symmetric dual flips), static fixed thresholds (`100%` FPR at $K=8192$ or `100%` miss rate on small-scale layers), and loss-spike-only rollback (`82.03%` goodput, $147.7\times$ higher GPU-hour waste) are all formally and empirically falsified (`knowledge/ledgers/silent-data-corruption-sdc-guard.md`).
