# Ledger: Mechanized Lean 4.36.0 Formal Verification of Low-Precision Floating-Point Error Bounds & Stochastic Rounding
- **Directory:** `lean4-ieee754-fp-bounds/`
- **Audit Section(s):** `Section 4.5`, `Section 5.2`, `Formal Verification` (Wave 16 · 2027+ Frontier #7)
- **Verification Contract:** `python3 lean4-ieee754-fp-bounds/verify.py` (`PASS`, `2.85s` CPU; `/usr/bin/lean lean4-ieee754-fp-bounds/proofs.lean` `PASS`, `18` theorems, `0 sorry`, `0` custom axioms; `pytest -q lean4-ieee754-fp-bounds/tests` `10 passed`)
- **Last Updated:** Wave 16 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Pure Lean 4.36.0 Core IEEE-754/OCP Dyadic Library (`proofs.lean`)** | `[PROMISING]` | **18 machine-checked theorems** compiled in `1.7–2.6s` (`Init` only, zero `Mathlib`): exact `FP32/BF16/E4M3/E5M2/FP4` unit roundoffs, subnormal-normal continuity, RTNE bound `\|fl(x)-x\| <= u\|x\|`, SR unbiasedness + exact variance identity + `Delta^2/4` bound + strict optimality, Higham dot-product bounds, Hadamard invariance, and `16,384x` E5M2/E4M3 separation | Exact formal proof (`0 sorry`, `0` custom axioms) | Applies universally to all IEEE-754 and OCP microscaling binary floating-point formats |
| **Exhaustive 528-Code Bit-Level Cross-Check + SR MC Audit (`fp_model.py`, `verify.py`)** | `[PROMISING]` | **0/528 bit mismatches** across all `256` E4M3FN (`254` finite), `256` E5M2 (`248` finite), and `16` FP4-E2M1 (`16` finite) codes + exact BF16 extrema; `max_norm_rel <= u` across every binade; 200k-sample SR bias `<= 8.7e-5` and emp. variance within `2e-5` of exact `(x-q0)(q1-x)` | Bit-exact `Fraction` codec + deterministic seed=42 | Runs in `<3s` CPU; directly cross-checks every Lean theorem against exhaustive bit tables |
| **FP32 Accumulation on Long Inner Products ($K \ge 1024$)** | `[PROMISING]` | **0.00%** positive-sum error at $K=1024, 4096$; `2.50e-7` Gaussian conditioned relative error at $K=4096$ (strictly below Higham $\gamma_{4096} = 2.44 \times 10^{-4}$, **37,880x** tighter than BF16) | Higham-certified (`K < 2^24`) | Holds up to $K \ll 2^{24}$ (`16.7M`); requires FP64/compensated summation only for ultra-ill-conditioned sums beyond $10^6$ terms |
| **BF16 Sequential Accumulation on Long Inner Products ($K = 1024, 4096$)** | `[NOT PROMISING]` | **75.00% error** at $K=1024$ (`256.0` vs `1024.0`) and **93.75% error** at $K=4096$ (`256.0` vs `4096.0`) due to swamping at sum `= 256`; Gaussian conditioned error `9.47e-3` at $K=4096$ | Falsified + Lean Theorem 14 | Higham's validity condition $K < U_{\text{BF16}} = 256$ breaks completely at $K \ge 256$ |
| **Deterministic RTNE Weight Updates Under Small Steps ($|\eta g| < \Delta / 2$)** | `[NOT PROMISING]` | **100.00% stagnation** (`0.0000` movement over `1,000` BF16 steps of `0.001` at `w0=1.0`, where $\Delta/2 = 0.00390625$); SR escapes stagnation and converges to `2.0469` vs target `2.0000` | Falsified + Lean Theorems 7 & 12 | Any parameter update with $|\eta g| \le \operatorname{ULP}(w)/2$ is identically annihilated by deterministic nearest rounding |
| **Naive Global Fixed-Point INT8 Scaling Without Exponent Range** | `[NOT PROMISING]` | **52.17% overall underflow-to-zero** and **100.00% annihilation** on `|x| < 0.1` for a 5-decade (`10^-3..10^2`) tensor (vs **0.00%** underflow for FP8-E4M3FN and FP8-E5M2) | Impossibility proven (Lean Theorem 17) | Signed INT8 dynamic range is strictly `127x` (`2.10` decades) — `1,806x` narrower than E4M3 and `2.95e7x` narrower than E5M2 |

## Reusable Verified Primitives (For Other Problems)
- **`Dyadic` & `FPFormat` + `decodeDyadic` (`lean4-ieee754-fp-bounds/proofs.lean`, Theorems 1–3):** Pure Lean 4.36.0 core (`Init`-only) formal model of IEEE-754/OCP binary floating-point formats with proven universal subnormal-normal continuity and exact decoded extrema for FP32, BF16, FP8-E4M3FN, FP8-E5M2, and FP4-E2M1.
- **Nearest-Rounding & Stochastic-Rounding Error Kernel (`proofs.lean`, Theorems 4–12):** Reusable machine-checked theorems certifying $|fl(x) - x| \le u |x|$, subnormal gradual underflow $|fl(x) - x| \le \text{minSub}/2$, exact SR unbiasedness $\mathbb{E}[\text{SR}(x)] = x$, exact SR variance $\operatorname{Var}(\text{SR}(x)) = (x - q_0)(q_1 - x) \le \Delta^2/4$, and strict variance optimality over all unbiased 2-point quantizers.
- **Higham Dot-Product & Dynamic-Range Separation Bounds (`proofs.lean`, Theorems 13–17):** Inductive list-level accumulation error bound, exact $65{,}536\times$ FP32/BF16 roundoff separation, $2 \times 2$ Walsh-Hadamard inner-product/energy invariance, and $16{,}384\times$ E5M2/E4M3 dynamic-range separation.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Sequential BF16 accumulation (`acc = fl_BF16(acc + prod)`) inside long GEMM/attention inner products ($K = 1024, 4096$).
  - **`breaks_at`:** $K \ge U_{\text{BF16}} = 256$ (Lean Theorem 14): Higham's relative error denominator $1 - K u_{\text{BF16}} \le 0$ collapses; on unit positive sums, running sum freezes at `256.0`, causing `75.00%` error at $K=1024$ and `93.75%` error at $K=4096$ (and `37,880x` worse Gaussian conditioned error than FP32 at $K=4096$).
  - **`salvage`:** BF16 remains valid for operand storage (`u = 2^-8`) and ultra-short reductions ($K \ll 64$) when paired with FP32 tensor-core accumulators.
  - **`closeness`:** Revived only by accumulating in FP32 (`U = 16,777,216`, `gamma_4096 = 2.44e-4`) or using pairwise/tree reduction with FP32 partial sums.

- **`kind`:** `known_barrier`
  - **`strategy`:** Deterministic round-to-nearest-even (RTNE) parameter updates directly on low-precision weights (BF16/FP8/FP4) without FP32 master weights or stochastic rounding.
  - **`breaks_at`:** Update magnitude $|\eta g| \le \Delta / 2 = \operatorname{ULP}(w)/2$ (Lean Theorem 7); at $w_0 = 1.0$ in BF16 ($\Delta/2 = 0.00390625$), 1,000 consecutive steps of `0.001` produce `0.0000` movement (`100.00%` stagnation).
  - **`salvage`:** RTNE remains optimal for minimizing single-step L2 quantization error on inference weights and forward activations.
  - **`closeness`:** Immediately revived by Stochastic Rounding (`sr_escapes_stagnation`, Lean Theorem 12), which converges to `2.0469` vs target `2.0000` on the identical trajectory, or by maintaining FP32 master weights.

- **`kind`:** `known_barrier`
  - **`strategy`:** Naive global fixed-point `INT8` tensor quantization (`q = round(x / s) * s`) without per-block exponents or floating-point exponent bits on wide-dynamic-range tensors.
  - **`breaks_at`:** Any tensor with dynamic range $x_{\max} / x_{\min} > 127$ (`2.10` decades, Lean Theorem 17); on a 5-decade (`10^-3..10^2`) tensor, `52.17%` of all entries and `100.00%` of entries with `|x| < 0.1` underflow to `0` for every positive global scale $c > 0$.
  - **`salvage`:** Fixed-point INT8 integer MAC units remain usable inside fine-grained block-floating-point / microscaling formats (e.g., MXINT8 with per-block E8M0 exponents) where exponent range is restored per 16–32 block.
  - **`closeness`:** Works only on narrow, bounded tensors ($x_{\max} / x_{\min} \le 127$) such as post-LayerNorm uniform activations without outliers.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `proofs.lean` with mechanized pairwise/Kahan compensated summation bounds ($\mathcal{O}(u \log K)$ vs $\mathcal{O}(K u)$) in pure Lean 4.36.0 core.
- [ ] Formalize fused-multiply-add (FMA) single-rounding error vs separate multiply-then-add double-rounding error in `Dyadic`.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.5 / 5.2 (Wave 16 Frontier #7 — Mechanized FP Formalization):** `[Empirical Note — Promising]` `lean4-ieee754-fp-bounds/` delivers a **18-theorem pure Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms) formalization of IEEE-754/OCP low-precision floating-point arithmetic (`FP32/BF16/FP8-E4M3FN/FP8-E5M2/FP4-E2M1`), proving exact unit roundoffs, universal subnormal-normal continuity, RTNE relative bounds, SR exact unbiasedness & $\Delta^2/4$ variance optimality, Higham dot-product accumulation bounds, and $16{,}384\times$ E5M2/E4M3 dynamic-range separation — cross-checked with `0/528` exhaustive bit mismatches in `<3s` CPU. Formally falsifies BF16 accumulation at $K=4096$ (`93.75%` error), deterministic RTNE stagnation (`0.0000` movement for $|\eta g| < \Delta/2$), and global fixed-point INT8 scaling (`52.17%` underflow on 5-decade tensors).
