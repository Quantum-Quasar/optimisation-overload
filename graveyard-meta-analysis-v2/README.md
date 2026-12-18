# `graveyard-meta-analysis-v2` — 108-Lab Graveyard Meta-Analysis & Graveyard-Guard v2 (Waves 1–23)

**Wave 24 (7-Loop Extension 7/7)** extending `graveyard-meta-analysis/` from 58 labs (Waves 1–13) to all **108 committed labs (Waves 1–23)** in `optimisation-overload`.

## Headline Quantitative Results

- **108/108 Committed Labs Parsed (`0` drops):** Extracted **443** graveyard dead ends (`401` structured 5-field + `42` Wave 1–3 legacy bullets), **412/785 (`52.5%`)** ledger `[NOT PROMISING]` pathway verdict rows, and **295** `claim.json` `NOT_PROMISING` records.
- **9 Universal Failure Archetypes (`A1`–`A9`, Exact Integer Partition):**
  `90 + 61 + 40 + 64 + 68 + 26 + 33 + 29 + 32 = 443` (adding **`A8_THERMAL_POWER_SECURITY`** with `29` entries and **`A9_ONLINE_DRIFT_COLLAPSE`** with `32` entries, together `13.77%` of all logged failures).
- **15 Universal Quantitative `breaks_at` Laws (`L1`–`L15`):** Retains Laws `L1`–`L10` and distills **5 new 2027+ laws**:
  - **L11:** Thermal / Power Transient & Liquid-Manifold Delay Wall ($T_j \ge 85^\circ\text{C}$ PROCHOT $\to$ `2.50×` NVL72 straggler; $\tau_{\text{delay}} \ge 8\text{ s} \to$ `28–33°C` oscillation)
  - **L12:** Privacy / Crypto TEE Bounce-Buffer Granularity Wall ($B < 444\text{ KB}$ H100 / `782 KB` B200 $\to$ `99×–162×` PCIe blowup)
  - **L13:** Online OOD Drift / Continual Merging / Self-Play Collapse (offline Split-CRC `2.27×` risk; LoRA $K r + r_0 > d$; Condorcet $p < 0.5$; TTT $\eta \|k\|^2 > 2$)
  - **L14:** Storage / ZNS Write-Amplification & Open-Zone Wall ($s_{\text{write}} < 256\text{ KB} \to 16\times$ padding WAF; $N_{\text{streams}} > 14 \to 12.6\times$ throughput collapse)
  - **L15:** Non-Power-of-Two Bit-Packing & Sub-Page Alignment Wall ($32 \bmod b \ne 0 \to 2.44\times$ B200 FP6 slowdown; fixed pages $\to 49\%\text{--}70\%$ zombie-page waste)
- **`Graveyard-Guard v2` (`score_graveyard_risk_v2`):** Evaluates all 15 laws in `<1 ms` CPU with **100% separation (`16/16`)** — `10/10` historical catastrophic dead ends across Waves 1–23 flagged `HIGH/CRITICAL` (`25–100`) vs `6/6` verified frontier regimes scored `0` (`LOW_RISK_CLEAR`).
- **Lean 4.36.0 Core Proofs (`proofs.lean`):** **20** machine-checked theorems & corollaries in pure `Init` (zero `Mathlib`, `0 sorry`, `0` custom axioms) covering Laws `L11`–`L15`, `Fin 9` partition completeness, the 108-lab 443-entry identity, and `Graveyard-Guard v2` monotonicity and band preservation.

## Files

| File | Purpose |
| :--- | :--- |
| `analyze_graveyard_v2.py` | Programmatic 108-lab extractor, 9-archetype classifier, and 15-law `score_graveyard_risk_v2` |
| `graveyard_catalog_v2.json` | Machine-readable JSON catalog of all 108 labs and 443 dead ends |
| `GRAVEYARD_SYNTHESIS_V2.md` | Coordinator-ready synthesis report (census, 9 archetypes, 15 laws, Wave 1–23 evolution) |
| `PROOFS.md` | Formal mathematical derivations and Lean 4 theorem map |
| `proofs.lean` | Pure Lean 4.36.0 core proofs (`Init` only, `0 sorry`, `0` custom axioms) |
| `claim.json` | Canonical v1 verification contract |
| `verify.py` | Deterministic verification entrypoint (no fragile wall-clock assertions) |
| `tests/test_graveyard_v2.py` | Unit, parity, separation, monotonicity, and Lean 4 regression suite |

## Reproduction Commands

```bash
python3 graveyard-meta-analysis-v2/analyze_graveyard_v2.py
/usr/bin/lean graveyard-meta-analysis-v2/proofs.lean
python3 graveyard-meta-analysis-v2/verify.py
pytest -q graveyard-meta-analysis-v2/tests/test_graveyard_v2.py
```
