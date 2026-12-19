# Ledger: Reference-Model-Free SimPO/ORPO Preference Optimization (-50% Weight HBM)
- **Directory:** `dpo-simpo-reference-free-mem/`
- **Audit Section(s):** `Wave 68 — Reference-Model-Free SimPO/ORPO Preference Optimization (-50% Weight HBM)`
- **Verification Contract:** `python3 dpo-simpo-reference-free-mem/verify.py` (`PASS`), `/usr/bin/lean dpo-simpo-reference-free-mem/proofs.lean` (`PASS`), `pytest -q dpo-simpo-reference-free-mem/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 68 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`SimPO-RefFree-LengthNorm`** | `[PROMISING]` | Exact `50.0%` model-weight HBM cut (`17.5 GB` vs `35.0 GB` on 70B TP8), `1.33x` faster step time vs D1, and bounded gradient norm (`<= 4.0`) with `< 1e-8` grad parity. | Exact (`< 1e-8` grad parity) | Requires tuning target margin `gamma > 0` to match reward scale |
| **`ORPO-SimPO-ClippedMargin-Hybrid`** | `[PROMISING]` | Exact `50.0%` model-weight HBM cut + `> 1.30x` step speedup while preventing chosen log-prob collapse (`> +1.0` nat higher chosen avg log-prob than D3). | Exact (`< 1e-8` grad parity) | Best for length-skewed or noisy preference datasets |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact `50%` weight HBM cut, `25%` step-FLOP cut, unnormalized blowup, and margin separation. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Standard-DPO-DualModel`** | `[NOT PROMISING]` | `2.0x` static model-weight HBM (`0%` savings) and `1.33x` slower step time due to frozen reference forward pass. | Exact baseline | Redundant reference model doubles static HBM pressure |
| **Dead End D2: `Unnormalized-RefFree-DPO`** | `[NOT PROMISING]` | Per-token gradient norm explodes by `> 50x` vs SimPO under `3x–4x` length-skewed preference pairs. | Exact | Unnormalized log-prob sum scales linearly with sequence length `|y|` |
| **Dead End D3: `ZeroMargin-RefFree-LogProb`** | `[NOT PROMISING]` | Suffers `> 1.0` nat chosen log-probability collapse relative to Alg 2. | Exact | Zero margin (`gamma = 0`) + no SFT anchor lets both log-probs drift downward |

## Reusable Verified Primitives (For Other Problems)
- **`simpo_loss_and_grad` & `hybrid_orpo_simpo_loss_and_grad`** (`dpo-simpo-reference-free-mem/simulator.py`): Length-normalized SimPO and SFT-anchored ORPO-SimPO loss/gradient operators with exact finite-difference parity.
- **Lean 4.36.0 Preference Memory Theorems (`dpo-simpo-reference-free-mem/proofs.lean`)**: 10 zero-dependency theorems (`ref_free_cuts_weight_hbm_50pct`, `ref_free_cuts_step_flops_by_25pct`, `unnormalized_grad_exceeds_normalized`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Keep full frozen reference policy `pi_ref` resident in HBM alongside trainable policy `pi_theta` for Standard DPO.
  - **`breaks_at`:** Doubles static model-weight HBM (`35.0 GB` vs `17.5 GB` per GPU on 70B TP8) and adds `33%` step latency from reference forward passes.
  - **`salvage`:** Pairwise logistic preference loss remains strong without a reference model once length-normalized.
  - **`closeness`:** Drop `pi_ref` and use length-normalized average log-prob rewards (`SimPO-RefFree-LengthNorm`).
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Drop `pi_ref` while keeping raw unnormalized sum of token log-probabilities.
  - **`breaks_at`:** Under `3x–4x` length skew (`|y_w| ~ 65`, `|y_l| ~ 260`), raw margin flips sign and per-token gradient norm explodes by `> 50x`.
  - **`salvage`:** Reference-free `50%` HBM savings are preserved.
  - **`closeness`:** Divide log-probabilities by sequence length `1/|y|` (`SimPO-RefFree-LengthNorm`).
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D3 — Use length-normalized reference-free loss with zero margin (`gamma = 0`) and no SFT anchor.
  - **`breaks_at`:** Without `gamma > 0` or an SFT NLL term, chosen average log-probability collapses by `> 1.0` nat over 80 steps.
  - **`salvage`:** Length normalization prevents sequence-length explosion.
  - **`closeness`:** Enforce `gamma > 0` and add an SFT NLL anchor (`ORPO-SimPO-ClippedMargin-Hybrid`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `ORPO-SimPO-ClippedMargin-Hybrid` with FP8 optimizer states to run 70B preference optimization on a single 8x H100-80GB node with `> 40%` free HBM headroom.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 68 (Reference-Free SimPO/ORPO):** `[Empirical Note — Promising]` `SimPO-RefFree-LengthNorm` and `ORPO-SimPO-ClippedMargin-Hybrid` cut static model-weight HBM by exact `50.0%`, accelerate steps by `1.33x` vs DPO, and prevent length blowup and chosen log-prob collapse with `< 1e-8` grad parity and `10` Lean 4.36.0 proofs (`dpo-simpo-reference-free-mem/`).
- **Wave 68:** `[Empirical Note — Not Promising / Falsified]` Dual-model DPO (`2x` model weights), unnormalized reference-free DPO (`> 50x` grad blowup), and zero-margin unanchored reference-free loss (chosen log-prob collapse) are falsified (`dpo-simpo-reference-free-mem/`).
