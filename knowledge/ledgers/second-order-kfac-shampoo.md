# Ledger: Second-Order Optimizers (Distributed Shampoo / SOAP / K-FAC Amortization & Coupled-Newton Stability)
- **Directory:** `second-order-kfac-shampoo/`
- **Audit Section(s):** `Sec 3, 4.5, 5.4`
- **Verification Contract:** `python3 second-order-kfac-shampoo/verify.py` (`PASS`) | `pytest second-order-kfac-shampoo/tests` (`PASS`) | `/usr/bin/lean second-order-kfac-shampoo/proofs.lean` (`PASS`, 9 declarations, 0 `sorry`, 0 axioms)
- **Last Updated:** Loop 8 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Novel Algorithm 1: Drift-Triggered Adaptive-Frequency SOAP (`AdaFreq-SOAP`)** | `[PROMISING]` | Strictly dominates fixed $T_{\text{inv}}$ across phase transitions: `3.063e-02` loss with 2 `eigh` refreshes (172 GPU cost units) vs SOAP $T=1$ (`3.657e-02`, 6.51x cost), $T=10$ (`3.736e-02`, 1.49x cost), and $T=250$ (`1.866e-01`, 6.09x worse loss); on 3-layer MLP hits `4.233e-03` (2 refreshes) vs SOAP $T=10$ (`5.105e-03`, 10 refreshes) and AdamW (`1.451e-02`, 3.43x lower loss) | Exact $O(d^2)$ drift (`<1e-14` parity) & exact rotated-basis eigendecomposition | Needs $T_{\min} \ge 2$ hysteresis and $\delta^* \in [0.08, 0.15]$ to avoid chattering under high-noise mini-batches |
| **Novel Algorithm 2: Spectral-Damped Warm-Started Newton-Schulz Inverse (`WS-NS-Inv`) for K-FAC** | `[PROMISING]` | Cuts K-FAC Newton iterations **2.77x** on $\kappa=10^5$ phase-shift quadratic (346 $\to$ 125 iters) and **2.33x** on 3-layer MLP (484 $\to$ 208 iters) with 6-digit loss parity to exact `eigh` (`9.829775e-03` vs `9.829773e-03`), `1.7e-7`–`4.0e-12` FP64 matrix parity, and 0 divergences | Exact FP32 (`<1e-5`) / FP64 (`<1e-11`) parity | Applies to $p=1$ (K-FAC $A^{-1}$) where Hotelling-Bodewig is commutation-free; does **not** apply naively to $p=4$ |
| **Spectral-Radius-Scaled Coupled Newton (`SR-CN-FP32`) for Shampoo $A^{-1/4}$** | `[PROMISING]` | Cuts FP32 Coupled Newton iterations across all $\kappa \in [10^1, 10^7]$ (7$\to$5 at $\kappa=10^1$, 17$\to$15 at $\kappa=10^5$) while preserving $[X_0, A]=0$ exactness (`4.2e-7`–`5.9e-5` FP32 parity) | Exact up to FP32 roundoff (`<1e-4` for $\kappa \le 10^5$) | Requires FP32 accumulation and Tikhonov damping $\epsilon \ge 10^{-6}$ for $\kappa \ge 10^5$ |
| **Block-Diagonal Kronecker Splitting (`max_precond_dim=1024`)** | `[PROMISING]` | At $d=8192$ (32 layers, $4d$ FFN), slashes Kronecker state **18.67x** (`672.0 GB -> 36.0 GB`) and `eigh` FLOPs **490.67x** (`1744.6 s -> 3.56 s`); makes $d=4096$ SOAP fit on a single 80 GiB H100 (`216.0 GB -> 66.0 GB`) | Approximate (drops cross-block curvature) | Mandatory at $d \ge 4096$; loses cross-block correlation beyond 1024-wide blocks |
| **Coupled Newton-Schulz $p=4$ in BF16 ($\kappa \ge 10^4$)** | `[NOT PROMISING]` | Fails to converge to `1e-3` at all $\kappa \ge 10^1$ and catastrophically diverges/oscillates at $\kappa \ge 10^4$ (`rel_err = 8.01` at $\kappa=10^4$, `0.564` at $\kappa=10^5$, `2.05` at $\kappa=10^6$) | Lossy / diverges | BF16 unit roundoff $u=2^{-8}$ wipes out $\lambda_{\min}(M_0)$ in $S_k = \frac{5}{4}I - \frac{1}{4}M_k$ and 4th-power step amplifies noise |
| **Unblocked Shampoo/SOAP at $d \ge 4096$–$8192$** | `[NOT PROMISING]` | 32-layer unblocked SOAP consumes `216.0 GB` at $d=4096$ (2.7x H100 80 GiB OOM) and `864.0 GB` + `1744.6 s`/refresh at $d=8192$ | Exact Kronecker | $O(d^2)$ state ($336 L d^2$ bytes) and $O(d^3)$ `eigh` wall; requires block-diagonal splitting |
| **Unamortized Second-Order Refresh ($T_{\text{inv}} = 1$)** | `[NOT PROMISING]` | At $d=4096$, `eigh` every step costs **6.11x** (block-1024) to **749.2x** (unblocked) fwd+bwd time and **6.51x** higher GPU cost than `AdaFreq-SOAP` on $\kappa=10^5$ | Exact | Optimizer inversion completely dominates step wall-clock |
| **Stale Fixed Amortization ($T_{\text{inv}} \ge 250$) Across Curvature Shifts** | `[NOT PROMISING]` | Degrades final loss **6.09x** vs `AdaFreq-SOAP` (`1.866e-01` vs `3.063e-02`) and **5.00x** vs SOAP $T=10$ (`3.736e-02`) across a $\kappa=10^5$ eigenbasis rotation | Approximate (stale basis) | Rotated AdamW variance lags behind rotated Hessian eigenbasis |
| **Naive Non-Commuting Warm-Start for Coupled Newton $p=4$** | `[NOT PROMISING]` | Setting $M_0 = X_{\text{prev}}^2 A_{\text{next}} X_{\text{prev}}^2$ when $[X_{\text{prev}}, A_{\text{next}}] \neq 0$ violates $X_k^4 A = M_k$ and silently converges to wrong operator (`9.9%` error at $\kappa=10^4$, `17.7%` at $\kappa=10^5$, `32.3%` at $\kappa=10^7$) | Broken (wrong fixed point) | Coupled Newton $p=4$ strictly requires $[X_0, A] = 0$; use `SR-CN-FP32` for $p=4$ or `WS-NS-Inv` for $p=1$ |

## Reusable Verified Primitives (For Other Problems)
- **`AdaFreqSOAPOptimizer.offdiag_drift(C)`** (`second-order-kfac-shampoo/optimizers.py`): Exact $O(d^2)$ zero-GEMM off-diagonal Frobenius energy $\sqrt{\max(0, \|C\|_F^2 - \|\operatorname{diag}(C)\|_2^2)} / \|C\|_F$ verified to `<1e-14` parity; reusable for any adaptive eigenbasis / subspace tracking optimizer or low-rank preconditioner.
- **`ws_newton_schulz_inv(A, X_prev, eps)`** (`second-order-kfac-shampoo/matrix_roots.py`): Commutation-free spectral-damped warm-started Hotelling-Bodewig inverse solver with guaranteed $\rho(I - A X_0) < 1$ via $O(d^2)$ $\min(\|M\|_\infty, \|M\|_F)$ rescaling; reusable in K-FAC, natural gradient, and Kalman/RLS updates.
- **`optimal_amortization_frequency(c0, c_inv, gamma)`** (`second-order-kfac-shampoo/roofline.py`): Exact closed-form $T^*_{\text{inv}} = \sqrt{C_{\text{inv}}(1-\gamma)/(\gamma C_0)}$ for any amortized periodic preconditioner or graph-recompilation schedule.
- **Lean 4 Core Proof Library** (`second-order-kfac-shampoo/proofs.lean`): 9 machine-checked theorems (`amortized_step_cost_strict_monotone`, `amortization_overhead_crossover`, `kronecker_memory_lt_full_hessian`, `block_diagonal_memory_identity`, `block_diagonal_flop_identity`, `coupled_newton_inv4_invariant`, `tikhonov_pd_preservation`, `tikhonov_condition_number_strict_improvement`, `offdiag_frobenius_pythagoras`) in pure Lean 4.36.0 core with 0 `sorry` and 0 custom axioms.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Run Coupled Newton-Schulz inverse 4th-root ($p=4$) in native BF16 Tensor Core precision for Shampoo preconditioners.
  - **`breaks_at`:** $\kappa \ge 10^4$ with $\epsilon = 10^{-6}$ (fails to converge to `1e-3` at all $\kappa \ge 10^1$; explodes to `rel_err = 8.009` at $\kappa=10^4$, `0.564` at $\kappa=10^5$, `2.05` at $\kappa=10^6$).
  - **`salvage`:** Coupled Newton-Schulz recurrence and `SR-CN` spectral scaling remain exact in FP32 (`8.7e-6` at $\kappa=10^4$, `8.4e-5` at $\kappa=10^5$) and FP64 (`3.0e-12`).
  - **`closeness`:** Revivable only if heavy Tikhonov damping caps effective $\kappa_{\text{eff}} \le 10^2$ or accumulation/state are kept in FP32 while only outer GEMMs use TF32/FP32.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Maintain full unblocked Kronecker preconditioners $(L, R, Q_L, Q_R)$ in FP32 for large Transformers ($d \ge 4096$, $4d$ FFN).
  - **`breaks_at`:** $d = 4096$ (32 layers: `216.0 GB` total SOAP state = `2.7x` single-GPU 80 GiB H100 OOM) and $d = 8192$ (`864.0 GB` state + `1744.6 s` per full-model `eigh` refresh).
  - **`salvage`:** Block-diagonal splitting (`max_precond_dim=1024`) cuts Kronecker state `18.67x` and `eigh` FLOPs `490.67x` at $d=8192$ with exact Lean-verified $k\times$ / $k^2\times$ identities.
  - **`closeness`:** Unblocked Shampoo/SOAP is viable only at $d \le 2048$ (`54.0 GB` total state for 32 layers) or when sharded across $\ge 16$ DP ranks with ZeRO-1 optimizer-state partitioning.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Refresh Shampoo/SOAP eigendecompositions every step ($T_{\text{inv}} = 1$) to eliminate staleness completely.
  - **`breaks_at`:** $T_{\text{inv}} = 1$ at $d = 4096$ incurs `6.11x` (block-1024) to `749.2x` (unblocked) `eigh`-to-fwd/bwd overhead and `6.51x` higher total GPU cost than `AdaFreq-SOAP` on $\kappa = 10^5$ with slightly worse final loss (`3.657e-02` vs `3.063e-02`).
  - **`salvage`:** Exact closed-form $T^*_{\text{inv}} = \sqrt{C_{\text{inv}}(1-\gamma)/(\gamma C_0)}$ and `AdaFreq-SOAP` recover full second-order convergence at `<8%` amortized overhead.
  - **`closeness`:** $T_{\text{inv}} = 1$ is only tolerable for tiny layers ($d \le 128$) or giant micro-batches ($B \cdot S \ge 10^6$ tokens/step) where $C_{\text{inv}} \ll C_0$.

- **`kind`:** `regime_inversion`
  - **`strategy`:** Use aggressive fixed amortization $T_{\text{inv}} \ge 250$ throughout training to minimize optimizer overhead.
  - **`breaks_at`:** $T_{\text{inv}} = 250$ across a mid-training curvature phase shift ($\kappa = 10^5$): final loss degrades `6.09x` vs `AdaFreq-SOAP` (`1.866e-01` vs `3.063e-02`) and `5.00x` vs `SOAP T=10` (`3.736e-02`).
  - **`salvage`:** Long intervals $T_{\text{eff}} \in [100, 250]$ are safe once `AdaFreq-SOAP`'s $O(d^2)$ drift metric confirms $\Delta(Q, L_t) < \delta^*$.
  - **`closeness`:** Works only in late-stage stationary flat basins after all curvature phase transitions have settled.

- **`kind`:** `counterexample`
  - **`strategy`:** Warm-start Coupled Newton-Schulz inverse 4th-root ($p=4$) from previous root $X_{\text{prev}}$ via $M_0 = X_{\text{prev}}^2 A_{\text{next}} X_{\text{prev}}^2$.
  - **`breaks_at`:** Any non-commuting EMA update $[X_{\text{prev}}, A_{\text{next}}] \neq 0$ at $\kappa \ge 10^3$: silently converges to $X_{\text{prev}} M_0^{-1/4} \neq A_{\text{next}}^{-1/4}$ with `9.9%` relative error at $\kappa=10^4$, `17.7%` at $\kappa=10^5$, and `32.3%` at $\kappa=10^7$.
  - **`salvage`:** For $p=1$ (K-FAC $A^{-1}$), `WS-NS-Inv` is strictly commutation-free and cuts Newton iterations `2.33x`–`2.77x` with exact parity; for $p=4$, `SR-CN-FP32` preserves $[X_0, A]=0$ and cuts iterations safely.
  - **`closeness`:** Naive $p=4$ warm-start holds only when $A_{\text{next}}$ shares the exact same eigenbasis as $A_{\text{prev}}$ ($[X_{\text{prev}}, A_{\text{next}}] = 0$).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `AdaFreq-SOAP` with FP8/INT8 quantized rotated preconditioner states ($C_L, C_R$) to test whether drift detection remains unbiased under blockwise quantization noise.
- [ ] Extend `AdaFreq-SOAP` to multi-GPU distributed DP sharding (overlapping asynchronous `eigh` on idle DP ranks with forward/backward compute).
- [ ] Benchmark `AdaFreq-SOAP` vs Muon (`muon-vs-adamw-opt`) on 100M+ parameter Transformer language modeling.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 3 / 4.5 / 5.4:** `[Empirical Note — Promising]` Drift-triggered `AdaFreq-SOAP` (`second-order-kfac-shampoo/`) tracks exact $O(d^2)$ off-diagonal subspace energy in the already-rotated eigenbasis (`<1e-14` parity, zero extra GEMMs), achieving `6.51x` lower GPU cost than $T=1$ and `6.09x` lower loss than stale $T=250$ across $\kappa=10^5$ curvature phase shifts while cutting MLP `eigh` refreshes `5x` vs SOAP $T=10$. For K-FAC ($A^{-1}$), commutation-free `WS-NS-Inv` cuts Newton-Schulz iterations `2.33x`–`2.77x` with exact 6-digit parity to `eigh`.
- **Section 4.5 / 5.4:** `[Empirical Note — Not Promising / Falsified]` BF16 Coupled Newton-Schulz $p=4$ breaks at $\kappa \ge 10^4$ (`rel_err = 8.01`); unblocked Shampoo/SOAP OOMs 80 GiB H100 at $d \ge 4096$ (`216 GB` at $d=4096$, `864 GB` at $d=8192$; block-1024 cuts memory `18.67x` and `eigh` FLOPs `490.67x`); and naive warm-starting of Coupled Newton $p=4$ fails under non-commuting EMA updates (`17.7%` error at $\kappa=10^5$).
