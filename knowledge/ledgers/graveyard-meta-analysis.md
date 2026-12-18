# Ledger: Cross-Lab Graveyard Meta-Analysis & Universal `breaks_at` Laws
- **Directory:** `graveyard-meta-analysis/`
- **Audit Section(s):** Cross-Cutting Synthesis (Waves 1–14, All 58 Labs)
- **Verification Contract:** `python3 graveyard-meta-analysis/verify.py` (`PASS`)
- **Last Updated:** Loop 10 / Wave 14 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| Programmatic 58-Lab Dual-Source Extractor (`analyze_graveyard.py`) | `[PROMISING]` | `58/58` labs parsed (`100%`), `250` graveyard entries (`208` structured + `42` legacy), `223/468` (`47.6%`) ledger `[NOT PROMISING]` rows, `106` `claim.json` records; exact partition `64+43+14+34+43+23+29 = 250` | Exact integer count parity | Covers both canonical 5-field ledgers (`48` labs) and Wave 1–3 legacy bulleted ledgers (`10` labs) |
| 10 Universal `breaks_at` Laws + `Graveyard-Guard` Pre-Deployment Scorer | `[PROMISING]` | `100%` separation (`6/6` historical catastrophic dead ends flagged `HIGH/CRITICAL`, scores `25–100`; `4/4` verified promising regimes `0 / LOW_RISK_CLEAR`) in `<1 ms` CPU | Exact rule-threshold evaluation | Heuristic pre-screen; complements rather than replaces kernel/sim parity checks |
| Pure Lean 4.36.0 Universal Failure-Law Proofs (`proofs.lean`) | `[PROMISING]` | `7` universal failure theorems + `4` concrete corollaries verified (`0 sorry`, `0` custom axioms, zero `Mathlib`, `0` warnings) | Machine-checked exact | Proves structural/crossover/capacity/partition invariants in `Nat` arithmetic |
| Naive `claim.json`-Only Graveyard Extraction | `[NOT PROMISING]` | Captures only `106/250` (`42.4%`) of logged dead ends; misses `38/58` labs with legacy `verified_claims` or ledger-only graveyards | Lossy (`-57.6%` recall) | `claim.json` evolved from v0 (`verified_claims`) to v1 (`claims`) across waves |
| Structured-Header-Only Ledger Parser | `[NOT PROMISING]` | Silently drops `10/58` labs (`17.2%`) and `42/250` dead ends (`16.8%`), omitting Wave 1–3 MXFP4/RLVR/KV falsifications | Lossy (`-16.8%` recall) | Wave 1–3 ledgers use `## Dead Ends & Non-Promising Pathways` bullets instead of `kind:` blocks |

## Reusable Verified Primitives (For Other Problems)
- **`7-Archetype Universal Failure Taxonomy` (`graveyard-meta-analysis/analyze_graveyard.py`, `graveyard_catalog.json`)**: Deterministic, partition-complete classifier (`A1`–`A7`) covering `100%` of dead ends across all `58` labs (`A1_ROOFLINE_BW_LATENCY`: `25.60%`, `A2_NUMERICAL_PRECISION`: `17.20%`, `A5_COMM_SYNC_STALENESS`: `17.20%`, `A4_INFORMATION_LOSS`: `13.60%`, `A7_ALGORITHMIC_ASYMPTOTIC`: `11.60%`, `A6_DESTRUCTIVE_COMPOSITION`: `9.20%`, `A3_CAPACITY_CLIFF`: `5.60%`).
- **`Graveyard-Guard` (`score_graveyard_risk` in `graveyard-meta-analysis/analyze_graveyard.py`)**: `<1 ms` CPU pre-deployment risk scorer checking 10 universal quantitative `breaks_at` thresholds before launching GPU experiments.
- **`Machine-Checked Failure-Law Library` (`graveyard-meta-analysis/proofs.lean`)**: 7 reusable pure Lean 4.36.0 core theorems (`roofline_crossover_failure`, `amdahl_unaccelerated_stage_ceiling`, `capacity_cliff_binary_feasibility`, `stage_survival_strict_decay` / `two_stage_union_bound`, `unstructured_sparsity_crossover_failure`, `quantized_collective_crossover_failure`, `partition_completeness_7_archetypes`).
- **`Cross-Lab Graveyard Synthesis` (`graveyard-meta-analysis/GRAVEYARD_SYNTHESIS.md`)**: Coordinator-ready synthesis of all `250` dead ends and 10 Universal `breaks_at` Laws for direct copy to `knowledge/GRAVEYARD_SYNTHESIS.md`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `gap`
  - **`strategy`:** Extract repository-wide graveyard statistics solely from `*/claim.json` `claims` arrays where `verdict == "NOT_PROMISING"`.
  - **`breaks_at`:** Across the 58-lab repository, only `20/58` labs use the canonical `claims` array (`83` `NOT_PROMISING` entries) and even including legacy `verified_claims` + `dead_ends_falsified` yields only `106/250` (`42.4%`) of logged dead ends, missing `57.6%` of verified falsifications.
  - **`salvage`:** `claim.json` remains authoritative for automated `verify_command` execution and canonical v1 contract checks.
  - **`closeness`:** Only viable once all 38 legacy `claim.json` files are backfilled to canonical v1 with 1-to-1 graveyard parity.

- **`kind`:** `false_step`
  - **`strategy`:** Parse only `## Structured Graveyard / Failure Reports` sections with `- **`kind`:**` blocks when auditing `knowledge/ledgers/*.md`.
  - **`breaks_at`:** Silently drops all `10` Wave 1–3 ledgers (`agentic-cache-speculation`, `dualpipe-zbv-scheduler`, `hybrid-wand-bounds`, `kv-eviction-quant-lab`, `mpk-megakernel-sched`, `muon-vs-adamw-opt`, `mxfp4-hadamard-training`, `rlvr-rollout-scheduling`, `trellis-rate-distortion`, `video-sparse-attn-lab`), losing `42/250` (`16.8%`) dead ends including all MXFP4 Hadamard and RLVR Wave 3 falsifications.
  - **`salvage`:** The 5-field `kind/strategy/breaks_at/salvage/closeness` parser cleanly extracts `208` entries across all `48` Wave 4–13 ledgers.
  - **`closeness`:** Pairing the 5-field parser with a Wave 1–3 `## Dead Ends & Non-Promising Pathways` bullet fallback achieves `58/58` (`100%`) coverage.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Coordinator copy of `graveyard-meta-analysis/GRAVEYARD_SYNTHESIS.md` $\to$ `knowledge/GRAVEYARD_SYNTHESIS.md` and final index merge into `knowledge/INDEX.md` and `docs/AI Compute Optimization Audit.md`.
- [ ] Integrate `Graveyard-Guard` (`score_graveyard_risk`) into CI/PR pre-flight hooks for future Wave 15+ lab proposals.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Cross-Cutting Synthesis (Graveyard Meta-Analysis):** `[Empirical Note — Synthesis]` Across all 58 labs (Waves 1–13), `47.6%` (`223/468`) of tested optimization pathways were falsified as `[NOT PROMISING]`, yielding `250` logged dead ends that partition completely into 7 Universal Failure Archetypes led by Roofline/Bandwidth-Latency Inversion (`25.60%`), Numerical Precision Collapse (`17.20%`), and Communication/Staleness Walls (`17.20%`). See `graveyard-meta-analysis/GRAVEYARD_SYNTHESIS.md` and `graveyard-meta-analysis/proofs.lean` (`7` Lean 4.36.0 theorems, `0 sorry`).
