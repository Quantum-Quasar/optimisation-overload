# Frontier Composition Solver v2 (`StackCSP-MINLP-v2`)

> **Wave:** Wave 24 (7-Loop Extension 7/7 — Composition Solver v2)  
> **Date:** 2026-12-18  
> **Scope:** Extends `composition-conflict-solver/` (`StackCSP-Pareto`, Stacks 1–14, C1–C18, 5 tiers) to **Stacks 15–22**, **Collision Guardrails C19–C28** (28 total), **6 2027+ hardware tiers**, and **Continuous-Discrete MINLP Co-Optimization** jointly tuning continuous `(dvfs_freq, staleness_tau, batch_ratio)` alongside discrete technique selection.

## 1. Problem Statement & Architecture

Composing 2027+ frontier optimizations across Waves 15–23 introduces both **discrete hardware/algorithmic cliffs** (Blackwell `512`-col TMEM overflow `C19`, SOAP+T24 oscillation `C20`, CXL 3.1 prefetch saturation `C21`, HBM4-PIM large-batch regression `C22`, 4 KB TEE/IBGDA doorbell storms `C23`, ZNS mixed-lifetime `WAF>2.5` `C24`, NVL72 `120 kW` PROCHOT cascades `C25`, full-bidirectional diffusion KV blowup `C26`, uncalibrated DPO/self-play collapse `C27`, and $O(N^3)$ Pairformer/1M-CP/Byzantine WAN divergence `C28`) and **coupled continuous control knobs** (`dvfs_freq` $f \in [0.65, 1.00]$, `staleness_tau` $\tau \in [0.0, 8.0]$, `batch_ratio` $r \in [0.10, 1.00]$).

`StackCSP-MINLP-v2` solves this Mixed-Integer Nonlinear Multi-Objective Program via:
1. **Outer Branch-and-Bound** with monotone `C1–C28` hypergraph cuts, suffix resource lower bounds, and exact joint discrete-continuous optimistic Pareto dominance pruning.
2. **Inner Coordinate-Descent Solver** (2-pass cyclic coordinate ascent + 24-step golden-section 1D search) optimizing $(f, \tau, r)$ under hard rack power caps across canonical Pareto scalarizations (`max_tput`, `balanced`, `min_energy`).

## 2. Headline Quantitative Results (6 Hardware Tiers)

| Hardware Tier | Discrete Space $\to$ B&B Nodes | Exact vs. Brute Force | Pareto Pts (`0` Viol) | Top Amdahl Speedup | MINLP vs. Discrete-Fixed (`+Tput` / `-Cost` / `-J/tok`) | Greedy Top-1 Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **T1: Edge / Robotics** | `1,728 -> 66` (`26.18×`) | `100%` Exact | `13` | `7.64×` | `+4.31%` / `-5.62%` / `-44.01%` | **FAIL** (`C2/C5/C8/C18/C26`) |
| **T2: 1× B200 (512 TMEM)** | `3,600 -> 291` (`12.37×`) | `100%` Exact | `10` | `6.54×` | `+9.01%` / `-12.05%` / `-47.77%` | **FAIL** (`C1/C2/C12/C17/C18/C19/C26`) |
| **T3: 8× B200 / HBM4-PIM** | `2,700 -> 72` (`37.50×`) | `100%` Exact | `6` | `7.94×` | `+9.24%` / `-11.87%` / `-48.73%` | **FAIL** (`C6/C12/C18/C21/C22/C26/C27`) |
| **T4: NVL72 120kW Liquid** | `324 -> 18` (`18.00×`) | `100%` Exact | `4` | `6.62×` | `+7.85%` / `-9.49%` / `-46.78%` | **FAIL** (`C1/C19/C23/C24/C25/C28`) |
| **T5: 16K× B200 / OCS** | `1,296 -> 53` (`24.45×`) | `100%` Exact | `2` | `4.18×` | `+33.30%` / `-30.25%` / `-52.09%` | **FAIL** (`C9/C14/C15/C20/C24/C25/C27`) |
| **T6: Geo-WAN Byzantine** | `1,728 -> 99` (`17.45×`) | `100%` Exact | `6` | `7.17×` | `+2.75%` / `-4.32%` / `-41.14%` | **FAIL** (`C9/C10/C14/C20/C24/C28`) |
| **Aggregate (6 Tiers)** | **`11,376 -> 599` (`18.99×`)** | **`6/6` Exact** | **`41` pts (`0` viol)** | **`4.18×–7.94×`** | **Strict dominance on `6/6` tiers** | **Fails `6/6` tiers** |

## 3. Files & Artifacts

- `COMPOSITION_V2_ADDENDUM.md`: Formal specification of **Stacks 15–22** and **Collision Guardrails C19–C28** grounded in Waves 15–23.
- `solver_v2.py`: `StackCSP-MINLP-v2` engine, 28-guardrail hypergraph (`C1–C28`), continuous coordinate-descent inner solver, brute-force oracle, and baselines.
- `benchmarks_v2.py`: Full 6-tier benchmark and exactness auditor generating `pareto_solutions_v2.json`.
- `PROOFS.md` & `proofs.lean`: Formal mathematical proofs and **10 machine-checked pure Lean 4.36.0 core theorems** (`Init` only, `0 Mathlib`, `0 sorry`, `0 custom axioms`).
- `verify.py`: Deterministic verification entrypoint (zero fragile wall-clock assertions).
- `tests/test_solver_v2.py`: Comprehensive `pytest` suite.
- `claim.json`: Canonical v1 verification contract.

## 4. Reproduction Commands

```bash
/usr/bin/lean frontier-composition-solver-v2/proofs.lean
python3 frontier-composition-solver-v2/verify.py
pytest -q frontier-composition-solver-v2/tests/test_solver_v2.py
```
