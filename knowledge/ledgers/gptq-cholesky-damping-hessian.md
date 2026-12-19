# Ledger: GPTQ Cholesky Damping & Hessian Inverse Stability Under Low-Rank Calibration
- **Directory:** `gptq-cholesky-damping-hessian/`
- **Audit Section(s):** `Wave 72 — GPTQ Cholesky Damping & Hessian Inverse Stability Under Low-Rank Calibration`
- **Verification Contract:** `python3 gptq-cholesky-damping-hessian/verify.py` (`PASS`), `/usr/bin/lean gptq-cholesky-damping-hessian/proofs.lean` (`PASS`), `pytest -q gptq-cholesky-damping-hessian/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 72 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`GPTQ-SpectralAdaptive-Damp`** | `[PROMISING]` | `25.85–27.61 dB` output SQNR, `0` Cholesky failures, `>= +3.56 dB` over OverDamp-100% and `>= +10.56 dB` over RTN-4bit. | Exact SPD Cholesky; lossy 4-bit | Effective-rank $r_{\text{eff}}$ scales damping automatically to calibration rank deficiency |
| **`GPTQ-Woodbury-LowRank-ExactInv`** | `[PROMISING]` | `26.61–28.48 dB` output SQNR, `<= 1.34e-13` FP64 inverse parity vs dense `inv`, `> 12x` fewer factorization ops at `N=32, d=128`, `>= +4.85 dB` over D2 and `>= +11.81 dB` over D3. | Exact Woodbury FP64 inverse (`< 1.4e-13`); lossy 4-bit | Factors $N \times N$ Gram matrix directly when $N < d$ while keeping tight spectral damping |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving SPD positivity, monotone condition bounds, nullity $\ge 1$, and $> 12\times$ Woodbury FLOP savings. | Exact (machine-checked) | Unconditional over exact arithmetic |
| **Dead End D1: `GPTQ-ZeroDamp-NaiveCholesky`** | `[NOT PROMISING]` | `100%` Cholesky failure rate on low-rank calibration (`N < d`); `1e-12` jitter yields $\kappa > 10^{10}$. | Fails SPD | Singular nullspace of dimension $\ge d - N$ breaks Cholesky |
| **Dead End D2: `GPTQ-OverDamp-100pct`** | `[NOT PROMISING]` | `21.76–23.11 dB` output SQNR (`>= 4.85 dB` worse than Woodbury-ExactInv). | Lossy 4-bit | $\lambda = 1.0\,\bar{h}$ forces $H^{-1} \approx \lambda^{-1} I$, erasing off-diagonal error feedback |
| **Dead End D3: `RTN-4bit-NoHessian`** | `[NOT PROMISING]` | `14.80–16.11 dB` output SQNR (`>= 11.81 dB` worse than Woodbury-ExactInv). | Lossy 4-bit | No cross-column error compensation for correlated activations |

## Reusable Verified Primitives (For Other Problems)
- **`woodbury_hessian_inverse`** (`gptq-cholesky-damping-hessian/simulator.py`): Exact FP64 (`< 1.4e-13`) $O(N^2 d)$ Sherman-Morrison-Woodbury inverse for low-rank activation Hessians ($N < d$).
- **`run_alg1_spectral_adaptive_gptq`** (`gptq-cholesky-damping-hessian/simulator.py`): Effective-rank $r_{\text{eff}} = (\operatorname{tr} H)^2 / \|H\|_F^2$ adaptive Tikhonov damping with SPD retry ladder.
- **Lean 4.36.0 Hessian Stability Theorems (`gptq-cholesky-damping-hessian/proofs.lean`)**: `larger_damping_tightens_cond_bound`, `woodbury_flop_advantage_12x`, `woodbury_scalar_identity`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D1 — Run GPTQ Cholesky factorization with zero or machine-epsilon damping ($\lambda \le 10^{-12}$) on small-sample calibration batches ($N < d$).
  - **`breaks_at`:** Any $N < d$ (here $N \in \{24, 32, 48\}, d = 128$) guarantees $\operatorname{nullity}(H) \ge d - N \ge 80$, causing immediate `LinAlgError` in Cholesky or $\kappa > 10^{10}$ under tiny jitter.
  - **`salvage`:** Sequential column error feedback `_gptq_sequential_update` works cleanly once $H_\lambda$ is regularized.
  - **`closeness`:** Requires $N \gg d$ full-rank i.i.d. calibration samples, or replacing dense un-damped Cholesky with `GPTQ-Woodbury-LowRank-ExactInv` ($\lambda = 0.01\,\bar{h}$).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Guarantee Cholesky stability by aggressively over-damping ($\lambda = 1.0\,\bar{h}$).
  - **`breaks_at`:** At $\lambda / \bar{h} \ge 1.0$, off-diagonal entries of $H^{-1}$ attenuate by $> 2\times$ relative to diagonal, losing `>= 4.85 dB` output SQNR on correlated low-rank activations.
  - **`salvage`:** Guaranteed SPD stability without retries.
  - **`closeness`:** Keep damping in the sweet spot `0.005–0.05 * mean_diag` via `GPTQ-SpectralAdaptive-Damp` or `GPTQ-Woodbury-LowRank-ExactInv`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `woodbury_hessian_inverse` to streaming chunked calibration ($N > d$ with low effective rank via randomized Nyström sketch).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 72 (GPTQ Cholesky Damping & Woodbury Inverse):** `[Empirical Note — Promising]` `GPTQ-Woodbury-LowRank-ExactInv` achieves exact FP64 inverse parity (`<= 1.34e-13`) at $O(N^2 d)$ cost and `26.61–28.48 dB` output SQNR (`>= +4.85 dB` over OverDamp-100%, `>= +11.81 dB` over RTN-4bit), backed by 10 Lean 4.36.0 proofs (`gptq-cholesky-damping-hessian/`).
- **Wave 72:** `[Empirical Note — Not Promising / Falsified]` Zero-damping Cholesky (`100%` singular failure on $N < d$) and 100% over-damping (`>= 4.85 dB` output SQNR loss) are falsified (`gptq-cholesky-damping-hessian/`).
