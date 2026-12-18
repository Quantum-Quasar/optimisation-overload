# Ledger: Cross-Lab Graveyard Meta-Analysis v2 & 15-Law Graveyard-Guard v2 (Waves 1–23)
- **Directory:** `graveyard-meta-analysis-v2/`
- **Audit Section(s):** Cross-Cutting Synthesis (Waves 1–24)
- **Verification Contract:** `python3 graveyard-meta-analysis-v2/verify.py` (`PASS`)
- **Last Updated:** Wave 24 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| Programmatic 108-Lab Dual-Source Extractor (`analyze_graveyard_v2.py`) | `[PROMISING]` | `108/108` committed labs parsed (`100%`), `443` graveyard entries (`401` 5-field + `42` legacy), `412/785` (`52.5%`) ledger `[NOT PROMISING]` rows, `295` `claim.json` `NOT_PROMISING` records; exact 9-archetype sum `90+61+40+64+68+26+33+29+32 = 443` | Exact integer partition (`0` drops) | Deterministic CPU extraction across Waves 1–23 (`0` zero-entry labs) |
| 15 Universal `breaks_at` Laws & `Graveyard-Guard v2` (`score_graveyard_risk_v2`) | `[PROMISING]` | `100%` separation on 16-case benchmark: `10/10` historical dead ends flagged `HIGH/CRITICAL` (`25–100`) vs `6/6` frontier promising regimes scored `0` (`LOW_RISK_CLEAR`); `<1 ms` CPU/call | Exact threshold + monotone cap `[0, 100]` | Covers Compute, Memory, Interconnect, Thermal/Power (L11), TEE/Crypto (L12), Online Drift (L13), ZNS WAF (L14), Bit/Sub-Page Alignment (L15) |
| Pure Lean 4.36.0 Core Formalization (`proofs.lean`) | `[PROMISING]` | `20` machine-checked theorems & corollaries (`Init` only, `0 sorry`, `0` custom axioms, `0` warnings) covering Laws `L11`–`L15`, `Fin 9` partition completeness, 443-entry identity, and guard monotonicity | Machine-checked (`/usr/bin/lean` exit `0`) | Standalone core proofs with zero Mathlib or network dependencies |
| Legacy 7-Archetype / 10-Law `Graveyard-Guard v1` on Waves 15–23 Frontier Regimes | `[NOT PROMISING]` | Blind to `5/5` new 2027+ failure classes (`0` `LOW_RISK_CLEAR` on NVL72 `86.15°C` PROCHOT, `4 KB` TEE bounce-buffer, OOD/TTT/LoRA collapse, `16 KB` ZNS `WAF=13.6`, FP6 bit-straddle/zombie pages) | Exact counterexample | Conflates `61/443` (`13.8%`) thermal/TEE/online-drift failures into generic buckets |
| Naive `claim.json`-Only or Structured-Header-Only Ledger Extraction | `[NOT PROMISING]` | `claim.json`-only misses `148/443` (`33.4%`) dead ends; structured-header-only drops `10/108` Wave 1–3 labs and `42/443` (`9.5%`) foundational falsifications | Exact count gap | Fails on evolving multi-wave repositories with mixed v0/v1 schemas |

## Reusable Verified Primitives (For Other Problems)
- **`score_graveyard_risk_v2(...)`** (`graveyard-meta-analysis-v2/analyze_graveyard_v2.py`): `<1 ms` CPU pre-deployment dead-end risk gate checking all 15 Universal `breaks_at` Laws (`L1`–`L15`) with machine-checked monotonicity and `[0, 100]` cap soundness.
- **9-Archetype Universal Failure Taxonomy (`ARCHETYPES_V2`, `classify_archetype_v2`)** (`graveyard-meta-analysis-v2/analyze_graveyard_v2.py`): Exact `Fin 9` total partition classifier extending v1's `A1`–`A7` with `A8_THERMAL_POWER_SECURITY` and `A9_ONLINE_DRIFT_COLLAPSE`.
- **`graveyard_catalog_v2.json` & `GRAVEYARD_SYNTHESIS_V2.md`** (`graveyard-meta-analysis-v2/`): Coordinator-ready 108-lab failure corpus (`443` entries) and Wave 1–23 synthesis report.
- **Pure Lean 4.36.0 Failure-Law & Guard-Monotonicity Proofs** (`graveyard-meta-analysis-v2/proofs.lean`): 20 `Init`-only theorems (`thermal_prochot_straggler_slowdown`, `tee_bounce_buffer_granularity_wall`, `ttt_unclipped_step_divergence`, `lora_subspace_pigeonhole_saturation`, `condorcet_selfplay_inversion`, `zns_sub_zasl_padding_waf`, `non_pow2_bitwidth_forces_straddle`, `partition_completeness_9_archetypes`, `guard_score_monotone`, `guard_band_preservation`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `gap`
  - **`strategy`:** Reusing Wave 14 `Graveyard-Guard v1` (7 archetypes, 10 laws `L1`–`L10`) unchanged to screen 2027+ frontier optimizations from Waves 15–23.
  - **`breaks_at`:** Scores `0` (`LOW_RISK_CLEAR`) on all 5 new 2027+ catastrophic failure classes: NVL72 `86.15°C` PROCHOT + `12s` coolant delay (`2.50×` rack straggler / `33.13°C` oscillation), `4 KB` TEE bounce-buffer (`98.9×–161.7×` PCIe blowup), offline Split-CRC / unclipped TTT / LoRA saturation (`2.27×` risk / `NaN` / `13.8%` acc), `16 KB` ZNS writes (`WAF = 13.6`, `12.6×` open-zone collapse), and contiguous FP6 bit-packing / `62%` zombie pages (`2.44×` B200 slowdown).
  - **`salvage`:** All 10 original laws (`L1`–`L10`) remain valid and are preserved intact inside `score_graveyard_risk_v2`.
  - **`closeness`:** Resolved immediately by upgrading to `score_graveyard_risk_v2` (Laws `L11`–`L15`) and the 9-archetype taxonomy (`A8`, `A9`).
- **`kind`:** `false_step`
  - **`strategy`:** Extracting repository-wide graveyard statistics solely from `*/claim.json` or solely from canonical 5-field `## Structured Graveyard` headers.
  - **`breaks_at`:** Across 108 committed labs, `claim.json`-only extraction captures only `295/443` (`66.6%`) dead ends (missing `148` entries), while structured-header-only parsing silently drops `10/108` Wave 1–3 labs and `42/443` (`9.5%`) foundational falsifications.
  - **`salvage`:** Canonical 5-field structured parsing handles `98/108` (`90.7%`) labs cleanly when paired with legacy Wave 1–3 bullet fallback and `claim.json` cross-checking.
  - **`closeness`:** Dual-source parsing (`knowledge/ledgers/*.md` with legacy fallback + `*/claim.json`) achieves `108/108` (`100%`) coverage with `0` silent drops.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Integrate `GRAVEYARD_SYNTHESIS_V2.md` into `knowledge/GRAVEYARD_SYNTHESIS.md` during Wave 24 coordinator merge.
- [ ] Wire `score_graveyard_risk_v2` into automated pre-flight checks alongside `composition-conflict-solver` for Wave 25+ multi-layer stacks.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Cross-Cutting Synthesis (Waves 1–24):** `[Empirical Note — Promising]` Full 108-lab programmatic graveyard census (`443` dead ends, `412/785 = 52.5%` `[NOT PROMISING]` rows) expands the universal failure taxonomy to 9 archetypes (`+A8_THERMAL_POWER_SECURITY`, `+A9_ONLINE_DRIFT_COLLAPSE`) and 15 quantitative `breaks_at` laws (`+L11–L15`), with `Graveyard-Guard v2` achieving `100%` (`16/16`) separation in `<1 ms` CPU and 20 pure Lean 4.36.0 core theorems verified with `0 sorry`.
