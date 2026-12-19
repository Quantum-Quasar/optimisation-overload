# Ledger: GRPO Group-Relative Advantage Normalization & Dr.GRPO Length-Bias Elimination
- **Directory:** `grpo-advantage-norm-length-bias/`
- **Audit Section(s):** `Wave 78 — Post-Training, RLHF & Test-Time Compute`
- **Verification Contract:** `python3 grpo-advantage-norm-length-bias/verify.py` (`PASS`), `/usr/bin/lean grpo-advantage-norm-length-bias/proofs.lean` (`PASS`), `pytest -q grpo-advantage-norm-length-bias/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 78 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`DrGRPO-Constant-Norm`** | `[PROMISING]` | Eliminates wrong-trace length inflation (`~1.00x` vs `>1.20x` in Vanilla GRPO) and beats D2/D3 by `> +4pp` to `+6pp` with `< 1e-13` FP64 unbiasedness parity. | Exact (`< 1e-13` gradient parity) | Unbiased for any fixed `L_max`; processes all zero-variance groups |
| **`Token-Level-DrGRPO-ZeroVarSkip`** | `[PROMISING]` | Beats D1 (`> +1.5pp`), D2 (`> +5pp`), and D3 (`> +6pp`, `> +10pp` on hard strata) while cutting backward-pass token FLOPs by `> 20%` with zero length bias. | Exact zero-variance skip (`0` gradient error) | Highest FLOPs savings on bimodal/heterogeneous difficulty batches |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `1/|o_i|` length bias, Bernoulli variance max at `p=0.5`, `>2.7x` extreme-stratum inflation, and exact zero-variance token savings. | Exact (machine-checked) | Unconditional over exact natural/integer arithmetic |
| **Dead End D1: `Vanilla-GRPO-StdLenNorm`** | `[NOT PROMISING]` | Induces `> 1.20x` wrong-trace length inflation (rambling) and elevated cross-difficulty gradient variance spikes due to `1/|o_i|` and `1/std_G`. | Exact baseline | Fails whenever correct and wrong trace lengths vary across mixed difficulty strata |
| **Dead End D2: `Unnormalized-Raw-Reward-PG`** | `[NOT PROMISING]` | Trails Alg 1/Alg 2 by `> 4–5pp` due to uncentered reward gradient variance and noisy positive token drift. | Exact | Removing group baseline breaks variance reduction |
| **Dead End D3: `Hard-Length-Penalty-GRPO`** | `[NOT PROMISING]` | Collapses hard-stratum accuracy by `> 10pp` vs Alg 2 by prematurely truncating valid long CoT traces. | Exact | Linear length penalty inverts reward on hard problems requiring `L >= 1000` |

## Reusable Verified Primitives (For Other Problems)
- **`compute_exact_drgrpo_parity` & `simulate_method`** (`grpo-advantage-norm-length-bias/simulator.py`): Unbiased constant-denominator / token-level Dr.GRPO normalizer and exact zero-variance group skipper.
- **Lean 4.36.0 GRPO Bias Theorems (`grpo-advantage-norm-length-bias/proofs.lean`)**: 10 zero-dependency theorems (`grpo_wrong_trace_length_bias`, `bernoulli_var_max_at_half`, `zero_var_skip_strictly_saves_tokens`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Standard GRPO with per-response `1/|o_i|` length normalization and `1/std_G` group std division.
  - **`breaks_at`:** Any variable-length RLVR batch with mixed difficulty (`p in {0.10, 0.50, 0.90}`): `1/|o_i|` under-penalizes long wrong responses (`> 1.20x` length inflation) while `1/std_G` amplifies extreme-stratum variance by `> 2.7x`.
  - **`salvage`:** Group-mean baseline subtraction `r_i - mean(r_G)` remains valid and critic-free.
  - **`closeness`:** Drop `1/|o_i|` and `1/std_G` in favor of `Token-Level-DrGRPO-ZeroVarSkip`.
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D2 — Raw reward policy gradient without group baseline subtraction.
  - **`breaks_at`:** Uncentered rewards introduce high gradient variance (`> 4–5pp` accuracy loss) and positive drift on all tokens.
  - **`salvage`:** Constant `1/L_max` scaling avoids length asymmetry.
  - **`closeness`:** Re-enable group-mean baseline subtraction (`DrGRPO-Constant-Norm`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D3 — Subtract fixed linear length penalty `-lambda * |o_i| / L_max` (`lambda = 0.85`) from reward before std-norm.
  - **`breaks_at`:** Hard reasoning strata requiring `L >= 1000` tokens: net reward of valid long solutions turns negative (`85 * 1500 > 100 * 1000`), collapsing hard-stratum accuracy by `> 10pp`.
  - **`salvage`:** Length control is needed only on wrong/redundant traces, not hard correct reasoning.
  - **`closeness`:** Eliminate the root `1/|o_i|` length bias directly via Dr.GRPO instead of penalizing length.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Token-Level-DrGRPO-ZeroVarSkip` with `Merged-Cache-DualPass-KL` (`rlhf-actor-ref-weight-sharing/`) to cut both backward-pass tokens and reference-model VRAM/FLOPs simultaneously.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 78 (GRPO Length-Bias Elimination):** `[Empirical Note — Promising]` `DrGRPO-Constant-Norm` and `Token-Level-DrGRPO-ZeroVarSkip` eliminate wrong-trace length inflation (`< 1e-13` unbiasedness parity), save `> 20%` backward token FLOPs via zero-variance skipping, and pass `10` Lean 4.36.0 proofs (`grpo-advantage-norm-length-bias/`).
- **Wave 78:** `[Empirical Note — Not Promising / Falsified]` Vanilla GRPO `1/|o_i|` + `1/std_G` normalization, unnormalized raw-reward PG, and fixed hard length penalties are falsified (`grpo-advantage-norm-length-bias/`).
