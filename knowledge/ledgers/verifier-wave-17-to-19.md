# Ledger: Independent Verification Suite (Waves 17–19)
- **Directory:** `verifier-wave-17-to-19/`
- **Audit Section(s):** `Wave 20 / Cross-Cutting Independent Verification (Waves 17–19)`
- **Verification Contract:** `python3 verifier-wave-17-to-19/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Independent Verification Sweep (`audit_w17_19.py`)** | `[PROMISING]` | **15/15 PASS (100.0%)** in `<7s`: 15/15 canonical v1 `claim.json`, 15/15 required files & `SCHEMA.md` ledgers, **0** stray ELF binaries, **15/15** Lean 4.37.1 PASS (**138** theorems: 43 W17 + 53 W18 + 42 W19; 0 `sorry`, 0 `import Mathlib`, 0 custom `axiom`s) | Exact live compiler + schema + byte-level ELF verification | Parallelized via 8-worker thread pool; stays strictly under `<20s` CPU budget across all 15 labs. |
| **Deterministic Claim & Graveyard Rollup (`wave_17_19_audit.json`)** | `[PROMISING]` | **95 claims** (`36 PROMISING`, `4 MIXED`, `55 NOT_PROMISING` = 57.9% falsification share), **57** structured graveyard entries (`20 + 19 + 18`), and **239** cumulative Waves 15–19 Lean 4 theorems (`101 + 138`) | Exact integer tally verified in Lean 4 (`wave_17_19_audit_certificate`) | Deterministic canonical ordering across Waves 17–19. |
| **Pure Lean 4 Meta-Verification (`proofs.lean`)** | `[PROMISING]` | **11** pure Lean 4.37.1 `Init` theorems (8 main + 3 helper; 0 `sorry`, 0 `Mathlib`, 0 custom `axiom`s) proving audit soundness, cumulative theorem monotonicity, zero-ELF invariance, claim conservation, and guardrail-checked composition safety | Machine-checked Lean 4.37.1 core (`Init`) | Zero external dependencies; compiles in `<1s`. |
| **Guarded Composition Stacks 18–20** | `[PROMISING]` | Grounded 3 multiplicative serving & post-training stacks (`SharedEvict-SpecKV × TenantGuard-RadixKV × OptBucket-CUDAGraph`, `OptBucket-CUDAGraph × HybridPreempt-SLO × SensSkip-KVSync/BlockDiff-EntRemask`, `INT4Ref-LogProbCache × VarMax-OnlineCurr`) | Grounded in live verified `claim.json` contracts | Requires explicit enforcement of Collision Guardrails C23–C26. |
| **Unguarded Cross-Lab Stacking Across C23–C26** | `[NOT PROMISING]` | Violates shared HBM, KV budget, TVD/coherence, and KL/retention guardrails (e.g., C23 `J<=0.293` / 32.3% frag; C24 16 GB OOM at `N=64`; C25 TVD>0.10 at step 2 / 54.9% coherence error; C26 5.2x MAE / -8.9 pp forgetting) | Formalized in `guardrail_checked_composition_safety` | Individually sound labs collide on shared hardware/statistical budgets without explicit C23–C26 guardrails. |
| **Naive Filename-Unstripped `file \| grep -i ELF` Scanning** | `[NOT PROMISING]` | **100% false-positive rate** on every source file inside `self-speculative-layer-skipping/` due to substring `"elf"` in `"self-"` | Exact counterexample in Wave 19 | Must strip `<filename>:` prefix (or use `file -b`) + check `\x7fELF` magic bytes. |

## Reusable Verified Primitives (For Other Problems)
- **`strip_lean_comments` & `audit_lean_file` (`verifier-wave-17-to-19/audit_w17_19.py`)**: Nested `/- ... -/` and `--` comment-stripping Lean 4 static auditor + compiler wrapper guaranteeing zero false positives from doc-comments mentioning `sorry` or `Mathlib`.
- **`scan_stray_elf_binaries` (`verifier-wave-17-to-19/audit_w17_19.py`)**: Filename-stripped `file` description parser cross-checked against `\x7fELF` magic bytes, immune to `"self-*"` path false positives.
- **`cumulative_lean_theorem_monotonicity` & `guardrail_checked_composition_safety` (`verifier-wave-17-to-19/proofs.lean`)**: Reusable pure Lean 4 `Init` meta-theorems for downstream Wave 20+ verifiers and composition conflict solvers.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Unguarded co-scheduling of Wave 17–19 primitives across shared HBM, KV-cache, attention-mask, and KL/curriculum budgets (Collision Guardrails C23–C26).
  - **`breaks_at`:** Exact verified thresholds: **C23** (`P=256` hits `32.3%` fragmentation; `noisy_fraction >= 0.30` drops survival `<90%`; unpinned eviction drops `J <= 0.293`), **C24** (`N >= 17` CUDA Graphs exceeds `4096 MB` cap, `N=64` allocates `16 GB` OOM starving `HybridPreempt-SLO`'s 1536-block KV pool), **C25** (omitting KV backfill breaks `TVD > 0.10` at step 2; unguarded parallel unmasking causes `54.9%` coherence violation; unbudgeted remasking hits `3080` steps = `46.67x` blowup; static skip breaks at `B* = 78`), **C26** (INT2 ref spikes log-prob MAE `5.2x` to `1.0070 nats`; unanchored `beta >= 0.50` drives KL drift `3.25..6.65`; `anchor_frac = 0.0` drops Tier-0 retention `-8.9 pp`).
  - **`salvage`:** Every constituent primitive remains `[PROMISING]` and composes multiplicatively once C23–C26 guardrails (`P*=32` + radix pinning, `K <= 16` + `B_cross=38`, middle-layer skip + fused KV backfill + `B_blk=64` + remask cap, W4A16 `g=128` + KL clip + `anchor_frac >= 0.14`) are enforced.
  - **`closeness`:** Guardrail-checked Stacks 18–20 immediately restore safety (`guardrail_checked_composition_safety`).

- **`kind`:** `false_step`
  - **`strategy`:** Naive repository-wide ELF hygiene check running `file <path> | grep -iE "ELF|shared object"` without stripping the leading filename prefix.
  - **`breaks_at`:** Any directory or file containing the substring `"elf"` — concretely triggered at 100% false-positive rate on Wave 19 lab `self-speculative-layer-skipping/`.
  - **`salvage`:** Splitting `file` output on `:` (or using `file -b`) and inspecting only the file-type description plus checking the 4-byte `\x7fELF` header eliminates all filename false positives while preserving 100% true-positive binary detection.
  - **`closeness`:** Directly fixed in `verifier-wave-17-to-19/audit_w17_19.py::scan_stray_elf_binaries`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Run end-to-end joint simulation of Stack 18 (`SharedEvict-SpecKV × TenantGuard-RadixKV × OptBucket-CUDAGraph`) verifying multiplicative speedup with C23 + C24 active.
- [ ] Merge Wave 17–19 verified rollups (15 labs, 95 claims, 138 Lean 4 theorems, 57 graveyard entries, Stacks 18–20, Guardrails C23–C26) into coordinator registries (`BOARD.md`, `INDEX.md`, `COMPOSITION.md`) during the coordinator merge pass.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Cross-Cutting Verification (Waves 17–19):** `[Empirical Note — Promising]` Independent verifier `verifier-wave-17-to-19/` audited all 15 Wave 17–19 labs in `<7s` with **15/15 PASS**, **95** canonical v1 claims (`36 PROMISING, 4 MIXED, 55 NOT_PROMISING`), **138** live-compiled pure Lean 4.37.1 theorems (`239` cumulative across Waves 15–19, 0 `sorry`, 0 `Mathlib`, 0 custom `axiom`s), **57** structured graveyard entries, and **0** stray ELF binaries, while formalizing Composition Stacks 18–20 and Collision Guardrails C23–C26.
