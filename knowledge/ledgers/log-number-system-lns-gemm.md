# Ledger: Logarithmic Number System (LNS) Multiplier-Free Mitchell-Corrected GEMM
- **Directory:** `log-number-system-lns-gemm/`
- **Audit Section(s):** Wave 35 — LNS Multiplier-Free GEMM, Error Accumulation, & 4nm CMOS Roofline
- **Verification Contract:** `python3 log-number-system-lns-gemm/verify.py` (`PASS`) + `/usr/bin/lean log-number-system-lns-gemm/proofs.lean` (`PASS`, 10 theorems, 0 `sorry`) + `pytest -q log-number-system-lns-gemm/` (`PASS`)
- **Last Updated:** Wave 35 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`LNS-PiecewiseMitchell-LinAcc`** (4-Seg Shift-Add PWL Log + 32-Entry Exp2 LUT LinAcc) | `[PROMISING]` | **0 multipliers**; at $K=1024$: **0.0007** pos-GEMM RMSE (**55.28x** vs Raw Mitchell) and **0.0098** zero-mean RMSE (**32.36x** vs Pure-LNS-Phi). | `0.00e+00` on powers of 2; 10 Lean 4 theorems on bias, gates, and roofline. | Optimal across $K \in [64, 4096]$ with $F=5$ fractional bits and linear accumulation. |
| **`LNS-Hybrid-LogMul-CSA-Roofline`** (8/10-Bit LNS LogMul + Linear CSA Systolic Array) | `[PROMISING]` | 4nm CMOS **16.67 TOPS/W** (LNS-10, `0.12 pJ/MAC`, `18.0 um^2`) and **20.00 TOPS/W** (LNS-8) — **2.33x–2.80x** vs FP8 E4M3 (`7.14 TOPS/W`). | Exact analytical 4nm CMOS gate/energy model + Lean 4 ordering proof. | Strictly dominates FP8/INT8 MACs when log-multiply is paired with linear accumulation. |
| **`Raw-Mitchell-LNS-GEMM`** (Dead End D1: Uncorrected $\log_2(1+m) \approx m$) | `[NOT PROMISING]` | Exact `-1/9` (`-11.11%`) midpoint deficit; persistent `-3.81%` bias at $K=1024$ (**55.28x** worse RMSE than PWL4-LinAcc). | Exact `-1/9` deficit verified in Python + Lean 4. | Breaks on any correlated/non-negative GEMM because one-sided bias accumulates as $O(K)$. |
| **`Pure-LNS-GaussianLog-Sub-Accum`** (Dead End D2: Log-Domain $\Phi_+/\Phi_-$ Accumulation) | `[NOT PROMISING]` | Zero-mean $K=1024$ RMSE explodes to **0.3166** (**32.36x** worse); $F=8$ ROM (`6144 b/MAC`) burns `0.42 pJ/MAC` (**4.76 TOPS/W**, slower/hotter than FP8). | Exact $\Phi_\pm$ simulation + Lean 4 ROM-ratio & energy proofs. | Breaks at both numerical ($d \to 0$ cancellation) and hardware ($O(2^F)$ ROM wall for $F \ge 7$). |

## Reusable Verified Primitives (For Other Problems)
- **`Dyadic 4-Segment Shift-Add Log2` (`pwl4_log2_mag`)**: Multiplier-free $\log_2$ converter using power-of-2 slopes `{1.25, 1.0, 0.875, 0.75}` and minimax intercepts (`log-number-system-lns-gemm/simulator.py`), cutting max $\log_2$ error from `0.086` to `<0.013` bits with near-zero mean bias.
- **`Hybrid LogMul + Shift-LUT Linear Accumulator` (`gemm_pwl4_mitchell_linacc`)**: Decouples $O(B)$ log-domain multiplication from linear carry-save accumulation via a 32-entry $2^f$ LUT, avoiding $\Phi_-(d)$ singularities completely.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Raw-Mitchell-LNS-GEMM` — use uncorrected Mitchell $\log_2(1+m) \approx m$ and $2^f \approx 1+f$ for multiplier-free GEMM.
  - **`breaks_at`:** Systematic one-sided underestimation peaks at `-1/9` (`-11.11%` at $m_1=m_2=0.5$) and locks positive GEMM relative RMSE at `0.0381` across all $K \in [64, 1024]$ (**55.28x worse** than PWL4-LinAcc).
  - **`salvage`:** The zero-multiplier log-addition datapath is 100% reusable once a 4-segment shift-add bias correction is prepended.
  - **`closeness`:** Tolerable only for coarse relative ranking/scoring tasks where a uniform $-4\%$ to $-11\%$ scale attenuation is irrelevant.

- **`kind`:** `hardware_wall`
  - **`strategy`:** `Pure-LNS-GaussianLog-Sub-Accum` — keep both multiplication and accumulation inside the log domain using $\Phi_+(d)$ and $\Phi_-(d)$ LUTs.
  - **`breaks_at`:** Fails on two walls simultaneously: (1) $\Phi_-(d) \to -\infty$ cancellation drives zero-mean $K=1024$ RMSE to `0.3166` (**32.36x worse**), and (2) $F=8$ ROM storage (`6144 bits/MAC`) inflates energy to `0.42 pJ/MAC` (`4.76 TOPS/W`), worse than standard FP8 E4M3 (`0.28 pJ/MAC`).
  - **`salvage`:** Log-domain multiplication (`l_a + l_b`) remains strictly superior when paired with linear accumulation (`LNS-Hybrid-LogMul-CSA`).
  - **`closeness`:** Viable only for ultra-low-precision ($F \le 3$) non-negative workloads where $\Phi_-(d)$ subtraction never triggers.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `LNS-PiecewiseMitchell-LinAcc` to fused block-floating-point exponent sharing across 16-element microscaling tiles.
- [ ] Synthesize RTL gate-level power comparison for 32-entry shared exp2 LUT vs per-lane LUT in systolic arrays.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 35 / LNS Multiplier-Free GEMM:** `[Empirical Note — Promising]` `LNS-PiecewiseMitchell-LinAcc` + `LNS-Hybrid-LogMul-CSA-Roofline` (`log-number-system-lns-gemm/`) eliminates hardware multipliers while cutting $K=1024$ RMSE by **55.28x** vs Raw Mitchell (`0.0007` vs `0.0381`) and **32.36x** vs Pure-LNS (`0.0098` vs `0.3166`), achieving **2.33x–2.80x TOPS/W** over FP8 E4M3 on 4nm CMOS (10 Lean 4.36.0 theorems).
- **Wave 35 / LNS Multiplier-Free GEMM:** `[Empirical Note — Not Promising / Falsified]` Raw Mitchell suffers non-decaying `-3.81%` to `-11.11%` bias drift, and Pure-LNS $\Phi_\pm(d)$ accumulation breaks at both $d \to 0$ cancellation (`0.3166` RMSE) and the $O(2^F)$ ROM energy wall (`0.42 pJ/MAC` at $F=8$).
