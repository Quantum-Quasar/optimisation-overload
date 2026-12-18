# Cross-Lab Graveyard Meta-Analysis (`graveyard-meta-analysis`)

**Wave 14 (Loop 10/10 — Final Cross-Cutting Synthesis)** for `optimisation-overload` (`2026-12-18`).

This lab programmatically parses **all 58 source labs** (`knowledge/ledgers/*.md` and `*/claim.json`), classifies every `[NOT PROMISING]` / graveyard dead end into **7 Universal Failure Archetypes** and **6 Hardware/System Tiers**, distills the **10 Universal Quantitative `breaks_at` Laws**, proves **7 Universal Failure-Law Theorems** in pure Lean 4.36.0 core (`0 sorry`, `0 custom axioms`), and provides **`Graveyard-Guard`**—a fast CPU pre-deployment dead-end risk scorer.

---

## Headline Quantitative Results

| Metric | Verified Result |
| :--- | :--- |
| Source labs parsed (`knowledge/ledgers/*.md` + `*/claim.json`) | **58 / 58 (100% coverage)** |
| Total graveyard / dead-end entries extracted | **250** (`208` structured 5-field + `42` Wave 1–3 legacy bullets) |
| Total ledger Pathway Verdict rows | **468** (`205` `[PROMISING]`, `40` `[MIXED]`, **`223` `[NOT PROMISING]` = `47.6%`**) |
| Total `claim.json` `NOT_PROMISING` records | **106** |
| Dominant failure archetype | **`A1_ROOFLINE_BW_LATENCY`**: `64 / 250` (`25.60%`) across `33` labs |
| Tied #2 archetypes | **`A2_NUMERICAL_PRECISION`** (`43`, `17.20%`, `27` labs) & **`A5_COMM_SYNC_STALENESS`** (`43`, `17.20%`, `19` labs) |
| Loop-2 falsification amplification | Wave 4/5 Loop-2 deep dives average **`6.00–7.50` dead ends/lab** vs. `4.00–4.40` in Loop 1 |
| Lean 4 formal verification (`proofs.lean`) | **7 universal theorems + 4 corollaries**, `0 sorry`, `0` custom axioms, `0` warnings |
| `Graveyard-Guard` risk scorer validation | **100% separation** (`6/6` canonical dead ends flagged `HIGH/CRITICAL`; `4/4` verified promising regimes `0 / LOW_RISK_CLEAR`) |

---

## Repository Files

| File | Description |
| :--- | :--- |
| `analyze_graveyard.py` | Programmatic extractor over all 58 ledgers + `claim.json` files + `Graveyard-Guard` (`score_graveyard_risk`) |
| `graveyard_catalog.json` | Machine-readable catalog of all `250` dead ends with per-wave, per-archetype, per-kind, and per-hardware-tier counts |
| `GRAVEYARD_SYNTHESIS.md` | Publication-grade synthesis report (ready for coordinator copy to `knowledge/GRAVEYARD_SYNTHESIS.md`) |
| `PROOFS.md` | Formal derivations of the 7 Universal Failure Theorems and `Graveyard-Guard` invariants |
| `proofs.lean` | Machine-checked pure Lean 4.36.0 core proofs (`0 sorry`, `0` custom axioms, zero `Mathlib`) |
| `claim.json` | Canonical v1 verification contract |
| `verify.py` | Deterministic `<15s` end-to-end verification entrypoint |
| `tests/test_graveyard.py` | Unit, parity, partition-completeness, risk-scorer, and Lean hygiene tests |

---

## Exact Reproduction Commands

```bash
# 1. Re-extract all 58 labs and regenerate graveyard_catalog.json
python3 graveyard-meta-analysis/analyze_graveyard.py

# 2. Run full deterministic verification (<15s, includes Lean 4 check)
python3 graveyard-meta-analysis/verify.py

# 3. Run unit & parity test suite
pytest graveyard-meta-analysis/tests

# 4. Independently type-check Lean 4 proofs
/usr/bin/lean graveyard-meta-analysis/proofs.lean
```
