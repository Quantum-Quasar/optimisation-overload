# Ledger: Kahan/Neumaier Compensated BF16 Reduction for 128K-Hidden-Dim RMSNorm/LayerNorm
- **Directory:** `kahan-compensated-bf16-layernorm/`
- **Audit Section(s):** `Wave 62 — Kahan/Neumaier Compensated BF16 Reduction for 128K-Hidden-Dim RMSNorm/LayerNorm`
- **Verification Contract:** `python3 kahan-compensated-bf16-layernorm/verify.py` (`PASS`), `/usr/bin/lean kahan-compensated-bf16-layernorm/proofs.lean` (`PASS`), `pytest -q kahan-compensated-bf16-layernorm/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 62 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Neumaier-BF16-WarpReduce-RMSNorm`** | `[PROMISING]` | `< 2e-2` variance rel error across `d=64K–128K`, `0` negative variances. | Exact IEEE BF16 sim | 256-lane Neumaier `(s, c)` pair captures lost BF16 mantissa bits |
| **`Hierarchical-BlockNeumaier-Welford-BF16`** | `[PROMISING]` | `< 1e-2` variance rel error and `< 5e-3` RMS rel error (`> 30x` better than D1, `> 2x` better than D3) across `d=64K–128K`. | Exact IEEE BF16 sim | 512-lane hierarchical Neumaier + $O(\log L)$ pair-merge tree + centered variance |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact Neumaier recovery, pair-merge exactness, and `256`-term BF16 stagnation boundary. | Exact (machine-checked) | Unconditional over exact `Int`/`Nat` arithmetic |
| **Dead End D1: `Naive-BF16-Sequential-Sum`** | `[NOT PROMISING]` | `> 30%` variance drift (`> 30x` worse than Alg 2) at `d=64K–128K`. | Exact IEEE BF16 sim | Hits BF16 `2^8 = 256` absorption cliff (`256.0 + 1.0 == 256.0`) |
| **Dead End D2: `Naive-OnePass-BF16-E2MinusEsq`** | `[NOT PROMISING]` | `> 80%` variance error and negative/zero variance on shifted hidden states (`mu=16..32`). | Exact IEEE BF16 sim | Catastrophic cancellation in $\mathbb{E}[x^2] - (\mathbb{E}[x])^2$ |
| **Dead End D3: `Classic-Kahan-NoNeumaier-Cancellation`** | `[NOT PROMISING]` | `100%` loss on signed cancellation spikes (`[1,+4096,1,-4096] -> 0.0` vs exact `2.0`). | Exact IEEE BF16 sim | Missing $|s| \ge |x|$ swap drops low-order bits of $s$ on spikes |

## Reusable Verified Primitives (For Other Problems)
- **`to_bf16`, `neumaier_step_bf16`, `neumaier_pair_merge_tree_bf16`** (`kahan-compensated-bf16-layernorm/simulator.py`): Vectorized exact IEEE-754 BF16 round-to-nearest-even simulator and $O(\log L)$ Neumaier pair-merge tree.
- **Lean 4.36.0 Compensated Reduction Theorems (`kahan-compensated-bf16-layernorm/proofs.lean`)**: `neumaier_branch1_exact_recovery`, `neumaier_branch2_exact_recovery`, `neumaier_pair_merge_exact`, `centered_sq_nonneg`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D1 — Accumulate RMSNorm/LayerNorm sums directly in BF16 across wide hidden dimensions.
  - **`breaks_at`:** `d > 256` per lane hits BF16's 7-bit mantissa ULP absorption (`256.0 + 1.0 == 256.0`), causing `> 30%` variance drift at `d = 64K–128K`.
  - **`salvage`:** BF16 arithmetic itself is reusable once paired with a second BF16 compensation register `(s, c)`.
  - **`closeness`:** Works only for tiny reductions (`d <= 128`); use `Hierarchical-BlockNeumaier-Welford-BF16` for wide models.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 (`Naive-OnePass-BF16-E2MinusEsq`) and D3 (`Classic-Kahan-NoNeumaier-Cancellation`) — Single-pass $\mathbb{E}[x^2] - \mathbb{E}[x]^2$ or classic Kahan without Neumaier swap.
  - **`breaks_at`:** Shifted activations (`mu >= 16, sigma = 1`) cause `> 80%` variance error and negative variance in D2; mid-stream spikes (`>= 256`) degrade D3 by `> 2x` vs Alg 2.
  - **`salvage`:** Two-pass centered variance + Neumaier's `|s| >= |x|` branch completely eliminates both failure modes.
  - **`closeness`:** D2 requires zero-mean activations (`|mu| < 0.1 * sigma`); D3 requires bounded uniform-magnitude streams without spikes.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `Hierarchical-BlockNeumaier-Welford-BF16` warp-shuffle pair-merge (`__shfl_xor_sync`) into Blackwell RMSNorm + residual-add epilogues.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 62 (Compensated BF16 LayerNorm/RMSNorm):** `[Empirical Note — Promising]` `Neumaier-BF16-WarpReduce-RMSNorm` and `Hierarchical-BlockNeumaier-Welford-BF16` eliminate 128K-hidden-dim BF16 stagnation and variance drift (`< 1e-2` var error, `< 5e-3` RMS error, `0` negative variances), backed by 10 Lean 4.36.0 proofs (`kahan-compensated-bf16-layernorm/`).
- **Wave 62:** `[Empirical Note — Not Promising / Falsified]` Naive BF16 reduction (`> 30%` drift), one-pass $\mathbb{E}[x^2] - \mathbb{E}[x]^2$ (`> 80%` drift / negative variance), and classic Kahan without Neumaier swap (`> 2x` higher drift) are falsified (`kahan-compensated-bf16-layernorm/`).
