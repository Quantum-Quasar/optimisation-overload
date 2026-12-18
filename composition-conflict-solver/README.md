# Formal Composition Conflict Solver (`StackCSP-Pareto`)

> **Wave 14 (Loop 10/10 — Final Cross-Cutting Synthesis)**  
> **Scope:** Formal constraint-satisfaction & 3-objective Pareto solver over the 58 verified labs, 14 Verified Stacks, and all **18 Collision Guardrails (`C1–C18`)** in `knowledge/COMPOSITION.md` across **5 concrete hardware tiers**, accompanied by machine-checked **Lean 4.36.0** proofs (`proofs.lean`, `0 sorry`, `0 custom axioms`).

---

## 1. Problem Statement & Motivation

Independent optimization papers and per-layer benchmarks routinely assume gains multiply cleanly. Across 58 labs in `optimisation-overload`, `knowledge/COMPOSITION.md` documents **18 destructive collision guardrails (`C1–C18`)** where stacking individually winning techniques causes register/SMEM spills (`C1`, `C17`), $\pm 12\sigma$ quantization collapse (`C2`, `C14`), KV reuse inversion (`C3`), HBM OOM (`C4`), batch/speculation crossovers (`C5`, `C6`, `C12`), duplex/diffusion regressions (`C7`, `C8`), gradient underflow & ETTR collapse (`C9`, `C15`), tokenizer/distillation tail collapse (`C10`), PD/CP stranding (`C11`), multi-needle/latent collapse (`C13`), LoRA/NVMe tail blowup (`C16`), and cascading agentic errors (`C18`).

**`StackCSP-Pareto`** formulates stack composition as an exact **hardware-resource hypergraph CSP + 3-objective Pareto optimization** problem:
- **Objectives:** Maximize effective throughput/goodput (`tok/s`), minimize cost (`$/1M tok`), minimize energy (`J/tok`).
- **Bottleneck Model:** Sub-additive Amdahl stage composition $\text{Speedup}(S) = 1 / \sum_j (w_j / s_j(S))$, avoiding the `184×–2,384×` overprediction of naive speedup multiplication.
- **Constraints:** `0` violations across all 18 guardrails `C1–C18`, plus hard caps on HBM, registers/thread, SMEM, rack power, accuracy/recall floor, and SLO/ETTR floor.

---

## 2. Headline Quantitative Results (All 5 Hardware Tiers)

| Hardware Tier | Search Space -> Visited (`Pruning`) | Pareto Frontier (`0` Viols) | Max-Tput Pareto Stack (`tok/s` / `$/1M` / `J/tok`) | Min-Energy Pareto Stack (`J/tok`) | Sub-Additive Amdahl (vs. Naive Product) | Greedy Top-1 Violations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1: Edge / Workstation CPU** (`Sapphire Rapids / ARM`) | `1,440 -> 45` (`32.0×`, `0.51 ms`) | `2` (`Exact=True`) | `109.5 tok/s` / `\$2.157` / `1.518 J/tok` | `1.421 J/tok` (`WS Sub-Arrays`) | `5.92×` (naive `2,892×`) | `C2, C5, C7, C8, C13` (`slo=0.05`) |
| **Tier 2: Single-GPU Server** (`1× H100-SXM5 80GB`) | `43,200 -> 573` (`75.4×`, `4.91 ms`) | `3` (`Exact=True`) | `521.4 tok/s` / `\$0.671` / `0.765 J/tok` | `0.527 J/tok` (`SLO-DVFS + MXFP4`) | `5.49×` (naive `6,904×`) | `C1, C2, C12, C13, C18` (`acc=0.22`) |
| **Tier 3: Single-Node Rack** (`8× B200-SXM`, `6.0 kW`) | `32,400 -> 135` (`240.0×`, `1.20 ms`) | `3` (`Exact=True`) | `4,297.7 tok/s` / `\$1.117` / `1.073 J/tok` | `0.715 J/tok` (`MLA + SLO-DVFS`) | `5.24×` (naive `12,495×`) | `C6, C11, C12, C17, C18, PWR` (`slo=0.025`) |
| **Tier 4: Large-Scale Cluster** (`16K× B200-SXM`) | `3,456 -> 44` (`78.6×`, `0.37 ms`) | `3` (`Exact=True`) | `1.513M tok/s` / `\$18.135` / `7.614 J/tok` | `6.794 J/tok` (`MXFP4-Had32 + MLA`) | `3.40×` (naive `626×`) | `C9, C11, C14, C15` (`ETTR=0.022`) |
| **Tier 5: Geo-Distributed WAN** (`4× 256 H100, 10G WAN`) | `2,592 -> 67` (`38.7×`, `0.53 ms`) | `2` (`Exact=True`) | `118.7K tok/s` / `\$8.427` / `4.412 J/tok` | `4.277 J/tok` (`MXFP4-Had32`) | `5.82×` (naive `1,193×`) | `C9, C10, C14, C15` (`ETTR=0.022`) |

**Sub-Tier & WAN Bandwidth Sweeps (`pareto_solutions.json`):**
- **Tier 3b (`8× H100-SXM5`, `4.4 kW` cap, `168` reg cliff):** `3` Pareto solutions, peak `2,148.8 tok/s`, `\$1.303/1M`, `1.591 J/tok`, `0` violations.
- **Tier 4b (`128× B200-SXM`):** `3` Pareto solutions, peak `11,822.3 tok/s`, `\$18.135/1M`, `7.612 J/tok`, `0` violations.
- **Tier 5 WAN Sweep (`4× 256 H100`):** `1G WAN` $\to$ `9.60×` Amdahl (`75.6K tok/s`); `10G WAN` $\to$ `5.82×` (`118.7K tok/s`); `100G WAN` $\to$ `3.37×` (`199.8K tok/s`).

**Aggregate Pruning & Greedy Separation:**
- **Exactness:** `StackCSP-Pareto` matches the exhaustive brute-force oracle bit-for-bit on **5/5 tiers** (`0` missed Pareto points), pruning **`83,088 -> 864` nodes (`96.17×` reduction, `33×–343×` wall-clock speedup)**.
- **Greedy-Feasible Separation:** Even collision-aware greedy-feasible is strictly Pareto-dominated under tight Hopper register budgets (`168` regs), locking into `156+8=164` regs (`120.0 tok/s`, `\$8.10/1M`, `5.33 J/tok`) vs. `StackCSP-Pareto`'s `116+48=164` regs (`192.8 tok/s`, `\$5.04/1M`, `3.32 J/tok` — **`1.607×`** better on all 3 objectives simultaneously).

---

## 3. Repository Files & Reproduction

| File | Purpose |
| :--- | :--- |
| `solver.py` | Core `StackCSP-Pareto` solver, 58-lab technique catalog, formal `C1–C18` guardrails, Amdahl evaluator, brute-force oracle, and greedy baselines. |
| `benchmarks.py` | 5-tier + sub-tier benchmark runner, `C1–C18` guardrail audit, greedy separation demo, and `pareto_solutions.json` generator. |
| `PROOFS.md` | Formal hypergraph CSP formulation, `StackCSP-Pareto` algorithm, soundness/completeness proofs, and greedy separation bounds. |
| `proofs.lean` | 7 core theorems (10 declarations) machine-checked in pure Lean 4.36.0 core (`0 sorry`, `0 custom axioms`). |
| `pareto_solutions.json` | Machine-readable exact Pareto frontiers and guardrail audit across all 5 tiers and sub-tiers. |
| `claim.json` | Canonical v1 verification contract. |
| `verify.py` | Self-contained deterministic verifier (`<15s`, checks all claims + Lean 4 proofs). |
| `tests/test_solver.py` | Pytest suite covering completeness, soundness, all 18 guardrails, dominance order, and greedy separation. |

### Reproduction Commands
```bash
python3 composition-conflict-solver/verify.py
pytest composition-conflict-solver/tests
/usr/bin/lean composition-conflict-solver/proofs.lean
```
