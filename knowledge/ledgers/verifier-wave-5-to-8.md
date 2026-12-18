# Ledger: Independent Verification Sweep — Waves 4–8 (Labs #14–38)
- **Directory:** `verifier-wave-5-to-8/`
- **Audit Section(s):** Cross-Cutting (Waves 4–8, Labs #14–38)
- **Verification Contract:** `python3 verifier-wave-5-to-8/verify.py` (`PASS`) | Full sweep: `python3 verifier-wave-5-to-8/run_verifier.py` (`25/25 PASS`, `112.48s`)
- **Last Updated:** Loop 5 / Wave 9 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Isolated 25-Lab Subprocess Sweep** | `[PROMISING]` | **`25/25 PASS` (`100.0%`)**, `0 FAIL`, `0 TIMEOUT` in `112.48s` (max single lab `14.53s` vs `90s` cap; `cross-problem-verifier` audited non-recursively) | Yes (exit code 0 + zero `[FAIL]` markers) | CPU/KVM Python 3.11 + pytest; GPU/RTL kernels validated via algebraic/numerical reference parity |
| **Repo Hygiene & Contract Audit** | `[PROMISING]` | **`25/25`** `README.md`, **`25/25`** `claim.json` (`16/25` strict canonical v1, `25/25` semantically complete), **`25/25`** ledgers, **`22/25`** `verify.py`, **`0`** stray ELF binaries | Yes | 9 labs use `problem_slug` / `reproduce_verify_command` / `reproduction_commands` / `verified_metrics` schema variants; 2 Wave-4 labs use pytest test files instead of `verify.py` |
| **Cross-Wave Composition Stacks (Stacks 4–9)** | `[PROMISING]` | 6 verified multiplicative stacks spanning MLA+PD+CP-Ring+DVFS, NVFP4/MXFP8+ActCkpt-DP+Async-P2P+MoE+DiLoCo, BLT+GKD+RegMix, SpecTree+TTC+COCONUT+SSM, Diffusion+Speech+VLM+RaBitQ, and T-MAC+Monarch+Wafer-SRAM+Sketching | Yes (live `claim.json` assertions in `verify.py`) | Each stack requires respecting its paired collision guardrails (`C6–C13`) |
| **Destructive Collision Guardrails (`C6–C13`)** | `[PROMISING]` | 8 quantitative failure boundaries audited against live `claim.json` contracts (L1d/TC batch wall `B*=2–3`, `13.0×` TeaCache-on-4step FID blowup, `54.0×` flattened-audio KV blowup, `30.6%–35.4%` grad underflow, `8.44×` Base64 BLT collapse, `49.4×` unabsorbed MLA, `-60.43 pp` s1 easy-tier drop, `72%` CountSketch needle failure) | Yes | Prevents destructive cross-lab stacking across hardware/algorithmic budgets |

## Reusable Verified Primitives (For Other Problems)
- **`verifier-wave-5-to-8/run_verifier.py`**: Schema-aware multi-dialect `claim.json` validator, recursive `\x7fELF` stray-binary scanner, and isolated subprocess runner with per-lab timeout budgeting and non-recursive verifier handling.
- **`verifier-wave-5-to-8/verify.py`**: Sub-second quantitative invariant checker asserting all 25-lab sweep gates plus every cross-wave composition and collision inequality (`Stacks 4–9`, `C6–C13`) directly from live `claim.json` files.
- **`verifier-wave-5-to-8/COMPOSITION_ADDENDUM.md`**: Ready-to-merge addendum extending `knowledge/COMPOSITION.md` from Wave 3 (`Stacks 1–3`, `C1–C5`) through Wave 8 (`Stacks 4–9`, `C6–C13`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `gap`
  - **`strategy`:** Assuming every lab's `claim.json` uses the exact 5 canonical keys (`schema_version`, `lab`, `verification_command`, `exactness_contract`, `verified_claims`) and a `verify.py` entrypoint.
  - **`breaks_at`:** 9/25 labs in Waves 4–8 deviate from strict canonical v1 keys (`diloco-demo-comms`, `dvfs-energy-pareto`, `rabitq-seismic-retrieval`, `vlm-token-pruning-lab`, `moe-ep-alltoall-overlap`, `async-checkpoint-recovery`, `context-parallel-ring-attn`, `speech-codec-streaming-lab`, `wafer-sram-dataflow-sim`), and 2 non-verifier Wave-4 labs (`rabitq-seismic-retrieval`, `vlm-token-pruning-lab`) omit `verify.py` in favor of pytest suites.
  - **`salvage`:** All 25/25 `claim.json` files are valid, semantically complete JSON contracts with runnable verification commands, and `run_verifier.py` normalizes all 3 dialects cleanly while flagging canonical schema drift explicitly.
  - **`closeness`:** Coordinator normalization pass can add the missing canonical aliases (`schema_version`, `lab`, `verification_command`, `exactness_contract`, `verified_claims`) to those 9 `claim.json` files without altering any verified metrics.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Coordinator merge of `verifier-wave-5-to-8/COMPOSITION_ADDENDUM.md` into `knowledge/COMPOSITION.md` (appending Stacks 4–9 and Collisions C6–C13).
- [ ] Optional coordinator normalization of the 9 non-canonical `claim.json` files to strict canonical v1 schema.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Cross-Cutting Verification (Waves 4–8):** `[Empirical Note — Promising]` Independent verification sweep (`verifier-wave-5-to-8`) confirmed `25/25 PASS` (`100.0%`, `112.48s` total, `0` timeouts, `0` stray ELF binaries) across Labs #14–38, extending the verified cross-problem composition map to 9 synergistic stacks and 13 quantitative collision guardrails (`C1–C13`).
